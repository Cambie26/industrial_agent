"""
Retrieval evaluation: recall@k over the labelled questions, and the ablations.

Questions live in `eval/queries.jsonl`, one JSON object per line:
  id, question, source_chapter, source_section, source_page,
  needs_data (also needs the sensor tools), answerable (False = should refuse).

A hit counts when a retrieved chunk is in the labelled chapter and its page
range covers the labelled page. Pages rather than sections, because the
naive baseline's chunks have no sections; this way every variant is scored
the same way.

Each variant gets one row: recall@k over the answerable questions, and, for
variants that rerank, how the refusal rule (`search.confidence_band` on the
best hit) does - the share of unanswerable questions it refuses, and the
share of answerable ones it wrongly refuses. Those two numbers are what
REFUSE_BELOW is tuned against.

Run from the repo root in Colab: `!cd repo && python eval/run_eval.py`.
Paths are relative to the repo, not the working directory, so the eval
notebook can call `run_ablations` from `/content` too.

Before touching this, know that:
  - The `naive_parse` variant re-parses the PDFs in `data/raw/` with
    `parse_pdf(table_aware=False)` and `window_chunks`, and embeds them into
    `data/index_naive/` on every run (about a minute on CPU), so it can never
    go stale against the real index.
  - An answerable question without a source page fails the run loudly;
    label it with the search page rather than leaving it out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from industrial_agent.retrieval.chunk import window_chunks
from industrial_agent.retrieval.index import Index, build_index, load_index
from industrial_agent.retrieval.parse import chapter_pdfs, parse_pdf
from industrial_agent.retrieval.search import SearchHit, confidence_band, search

REPO_ROOT = Path(__file__).resolve().parent.parent
QUERIES_PATH = Path(__file__).parent / "queries.jsonl"
INDEX_DIR = REPO_ROOT / "data" / "index"
NAIVE_INDEX_DIR = REPO_ROOT / "data" / "index_naive"
RAW_DIR = REPO_ROOT / "data" / "raw"
K_VALUES = (1, 3, 5, 10)

# The full pipeline, and each variant as the one switch it turns off.
FULL_PIPELINE = {"table_aware": True, "hybrid": True, "rerank": True,
                 "turbine_only": True}
ABLATIONS: dict[str, dict[str, bool]] = {
    "full": {},
    "naive_parse": {"table_aware": False},
    "dense_only": {"hybrid": False},
    "no_rerank": {"rerank": False},
    "no_filter": {"turbine_only": False},
}


def load_queries(path: Path | str = QUERIES_PATH) -> list[dict[str, Any]]:
    """Read the labelled questions. Skips blank lines; raises on a malformed one."""
    queries = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            queries.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{path} line {line_number} is not valid JSON: {error}"
            ) from error
    if not queries:
        raise ValueError(f"No questions in {path}.")
    return queries


def covers(hit: SearchHit, chapter: int, page: int) -> bool:
    """True if the hit's chunk is in `chapter` and its pages include `page`."""
    return (hit.chunk.chapter == chapter
            and hit.chunk.page <= page <= hit.chunk.page_end)


def recall_at_k(hits: list[SearchHit], chapter: int, page: int, k: int) -> float:
    """1.0 if any of the top k hits covers the labelled page, else 0.0.

    Args:
        hits: search results, best first.
        chapter: the labelled chapter.
        page: the labelled page within it.
        k: how many of the top hits to look at.

    Returns:
        1.0 or 0.0; average over questions for recall@k.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")
    return 1.0 if any(covers(hit, chapter, page) for hit in hits[:k]) else 0.0


def check_labels(queries: list[dict[str, Any]]) -> None:
    """Raise if an answerable question has no source chapter and page."""
    unlabelled = [query["id"] for query in queries if query["answerable"]
                  and (query["source_chapter"] is None or query["source_page"] is None)]
    if unlabelled:
        raise ValueError(
            f"Answerable questions without a source page: {', '.join(unlabelled)}. "
            f"Label them with the search page, or mark them unanswerable."
        )


def build_naive_index(
    raw_dir: Path | str = RAW_DIR, index_dir: Path | str = NAIVE_INDEX_DIR
) -> Index:
    """Parse the PDFs naively, cut fixed windows, and embed them: the baseline."""
    chunks = []
    for pdf_path in chapter_pdfs(raw_dir):
        chunks.extend(window_chunks(parse_pdf(pdf_path, table_aware=False)))
    return build_index(chunks, index_dir)


def score_variant(
    name: str, queries: list[dict[str, Any]], index: Index
) -> dict[str, Any]:
    """Recall@k and refusal rates for one variant over every question.

    Args:
        name: a key of ABLATIONS.
        queries: the labelled questions.
        index: the index this variant searches.

    Returns:
        One row: variant, question counts, recall@k per K_VALUES, and the
        refusal rates (None when the variant doesn't rerank, or has no
        questions of that kind).
    """
    settings = {**FULL_PIPELINE, **ABLATIONS[name]}
    answerable = [query for query in queries if query["answerable"]]
    unanswerable = [query for query in queries if not query["answerable"]]
    recalls = {k: 0.0 for k in K_VALUES}
    refused_answerable = refused_unanswerable = 0

    # Search every question once, at the largest k, and score each cut-off.
    for query in queries:
        hits = search(query["question"], top_k=max(K_VALUES),
                      hybrid=settings["hybrid"], rerank=settings["rerank"],
                      turbine_only=settings["turbine_only"], index=index)
        refused = confidence_band(hits[0]) == "refuse"
        if not query["answerable"]:
            refused_unanswerable += refused
            continue
        refused_answerable += refused
        for k in K_VALUES:
            recalls[k] += recall_at_k(hits, query["source_chapter"],
                                      query["source_page"], k)

    def share(count: int, total: int) -> float | None:
        # A refusal rate only means something with reranker scores to judge.
        if not settings["rerank"] or total == 0:
            return None
        return round(count / total, 3)

    row: dict[str, Any] = {"variant": name, "answerable": len(answerable),
                           "unanswerable": len(unanswerable)}
    for k in K_VALUES:
        row[f"recall@{k}"] = (round(recalls[k] / len(answerable), 3)
                              if answerable else None)
    row["refuses_unanswerable"] = share(refused_unanswerable, len(unanswerable))
    row["refuses_answerable"] = share(refused_answerable, len(answerable))
    return row


def run_ablations(
    queries: list[dict[str, Any]],
    index: Index | None = None,
    naive_index: Index | None = None,
) -> list[dict[str, Any]]:
    """Score every variant in ABLATIONS, one row each.

    Args:
        queries: the labelled questions; every answerable one needs a page.
        index: the real index, or None to load it from `data/index/`.
        naive_index: the baseline index, or None to build it from `data/raw/`.

    Returns:
        One row per variant, in ABLATIONS order, as `score_variant` makes them.
    """
    check_labels(queries)
    index = index or load_index(INDEX_DIR)
    naive_index = naive_index or build_naive_index()
    return [score_variant(name, queries,
                          index if {**FULL_PIPELINE, **overrides}["table_aware"]
                          else naive_index)
            for name, overrides in ABLATIONS.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    arguments = parser.parse_args()

    # One line per variant: question counts, recall at each k, refusal rates.
    for row in run_ablations(load_queries(arguments.queries)):
        print("  ".join(f"{column}={value}" for column, value in row.items()))


if __name__ == "__main__":
    main()
