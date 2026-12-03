"""Fixtures sliced from FD001: 2 run-to-failure engines, 3 in service.

The failed engines keep their full histories - the failure calibration is
meaningless without the final cycles.
"""

from pathlib import Path

import pytest

from industrial_agent.data import read_cmapss
from industrial_agent.health import build_baseline
from industrial_agent.tools import FleetTools

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def failed():
    return read_cmapss(FIXTURES / "failed_sample.txt")


@pytest.fixture(scope="session")
def fleet():
    return read_cmapss(FIXTURES / "fleet_sample.txt")


@pytest.fixture(scope="session")
def baseline(failed):
    return build_baseline(failed)


@pytest.fixture()
def tools(fleet, baseline):
    return FleetTools(fleet, baseline)


def handbook_hit(score: float, page: int, section: str, body: str):
    """A reranked Chapter 10 search hit on one page."""
    from industrial_agent.retrieval.chunk import Chunk
    from industrial_agent.retrieval.search import SearchHit

    chunk = Chunk(chunk_id=f"ch10-p{page:03d}", text=f"{section}\n\n{body}",
                  source="ch10.pdf", chapter=10, section=section, subsection="",
                  page=page, page_end=page, kind="text", engine_type="turbine")
    return SearchHit(chunk, score, "rerank")


# What the fake handbook search returns, by a word in the query.
FAKE_HANDBOOK_RESULTS = {
    "compressor": [
        handbook_hit(0.71, 59, "Compressor Inspection", "Inspect blades for nicks."),
        handbook_hit(0.33, 5, "Compressor Washing", "Wash at set intervals."),
        handbook_hit(0.05, 12, "Piston Rings", "Unrelated passage."),
    ],
    "vibration": [
        handbook_hit(0.30, 61, "Vibration Checks", "Vibration is mentioned here."),
    ],
}
NOTHING_FOUND = [handbook_hit(0.04, 30, "Logbooks", "Unrelated passage.")]


@pytest.fixture()
def handbook_tools(monkeypatch, fleet, baseline):
    """Fleet tools with the handbook tool switched on, over a fake search that
    needs no index or models. The handbook object is only a stand-in."""
    import industrial_agent.tools as tools_module

    def fake_search(query, top_k=5, index=None):
        for word, hits in FAKE_HANDBOOK_RESULTS.items():
            if word in query.lower():
                return hits[:top_k]
        return NOTHING_FOUND[:top_k]

    monkeypatch.setattr(tools_module, "search", fake_search)
    return FleetTools(fleet, baseline, handbook=object())
