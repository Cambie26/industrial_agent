"""
Tools exposed to the agent.

Three fleet tools, one per question an engineer actually asks, and one
handbook tool:
  rank_fleet              - where should I look first?
  get_current_readings    - what is this engine doing right now?
  assess_health           - how worn is it, on a scale that means something?
  search_maintenance_docs - what does the FAA handbook say to do about it?

Design principle: tools return interpreted results, not raw rows. A model
reasons better over "sensor_11 is 3.2 sd above healthy" than over 20 floats,
and context stays small.

Before touching this, know that:
  - The handbook tool only exists when `FleetTools` is given a loaded index.
    Without one it is neither in `registry` nor in `schemas`, so the model is
    never offered a tool that can't run.
  - The handbook tool enforces the refusal rule itself: when the best match
    scores under REFUSE_BELOW it returns no passages at all, only a statement
    that the handbook doesn't cover the question. The system prompt says the
    same, but the model can't cite what it never sees.
  - `web.py` reads the citation headings back out of the handbook tool's text
    with HIT_HEADING_PATTERN, so change `hit_heading` and the pattern together.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from .data import download, load_failed, load_fleet
from .health import (
    Baseline,
    build_baseline,
    deviations,
    recent_means,
    verdict,
    wear_index,
)
from .retrieval.index import Index, load_index
from .retrieval.search import SearchHit, confidence_band, search

MAX_RANK = 25
WORST_SENSORS = 4

DOCS_TOOL = "search_maintenance_docs"
DEFAULT_DOCS_HITS = 4
MAX_DOCS_HITS = 8

# What the handbook tool says above its passages, by confidence band.
CONFIDENT_HEADER = (
    "Handbook coverage: good (best match relevance {score:.2f}). Cite each "
    "statement you take from these passages with its citation."
)
CAUTIOUS_HEADER = (
    "Handbook coverage: thin (best match relevance {score:.2f}). These "
    "passages only touch on the question: say so, and use only what they state."
)
NOT_COVERED = (
    "The handbook has nothing relevant to this (best match relevance "
    "{score:.2f}). Say the handbook doesn't cover it; don't answer the "
    "handbook part from general knowledge."
)

# One handbook hit's heading line, e.g.
# "**[1] Ch. 10, p. 10-59** - *Turbine Engine Maintenance* (relevance 0.71)"
HIT_HEADING_PATTERN = re.compile(
    r"^\*\*\[\d+\] (?P<citation>Ch\. [^*]+)\*\* - \*(?P<heading>[^*]*)\*",
    re.MULTILINE,
)


class FleetTools:
    """The agent's view of the fleet.

    Takes its data by argument rather than reading globals, so tests can drive
    it from a small fixture and the package imports without the dataset.
    """

    def __init__(
        self, fleet: pd.DataFrame, baseline: Baseline, handbook: Index | None = None
    ) -> None:
        self.fleet = fleet
        self.baseline = baseline
        self.handbook = handbook

    # -- helpers ----------------------------------------------------------
    def history(self, unit: int) -> pd.DataFrame:
        """Every cycle recorded for one engine. Empty if the unit is unknown."""
        return self.fleet[self.fleet.unit == unit]

    def unknown_unit_message(self, unit: int) -> str:
        """Message for a unit that isn't in the fleet, naming the valid range."""
        units = sorted(int(unit_id) for unit_id in self.fleet.unit.unique())
        return (f"No unit {unit} in the fleet. "
                f"Valid units are {units[0]}-{units[-1]}.")

    # -- tools ------------------------------------------------------------
    def rank_fleet(self, top_n: int = 10, worst_first: bool = True) -> str:
        """Rank every in-service engine by wear, to decide where to look.

        Returns a ranked summary as text, capped at MAX_RANK entries.
        """
        top_n = max(1, min(int(top_n), MAX_RANK))

        # Score every engine in the fleet, keeping its ID and service life.
        scored = []
        for unit in self.fleet.unit.unique():
            history = self.history(unit)
            scored.append((wear_index(history, self.baseline), int(unit),
                           int(history.cycle.max())))

        scored.sort(reverse=worst_first)
        urgent_count = sum(1 for wear_pct, _, _ in scored if wear_pct >= 70)

        end_of_range = "most worn" if worst_first else "healthiest"
        lines = [f"{len(scored)} engines in service. "
                 f"{urgent_count} at 70+ wear index (act now).",
                 f"\nThe {top_n} {end_of_range}:"]

        # One line per engine, from the requested end of the ranking.
        for wear_pct, unit, cycles in scored[:top_n]:
            lines.append(f"  unit {unit:>3}: wear {wear_pct:>3.0f}/100, "
                         f"{cycles} cycles in service")
        return "\n".join(lines)

    def get_current_readings(self, unit: int) -> str:
        """Latest sensor values for one in-service engine, with deviation from
        the healthy norm."""
        history = self.history(unit)
        if history.empty:
            return self.unknown_unit_message(unit)

        recent = recent_means(history, self.baseline)
        z_scores = deviations(history, self.baseline)

        lines = [
            f"Unit {unit}, {int(history.cycle.max())} cycles in service.",
            f"Mean of last {self.baseline.window} cycles, with deviation from "
            f"healthy norm:",
        ]

        # One line per sensor: current mean, healthy mean, and the gap in sd.
        for sensor in self.baseline.sensors:
            lines.append(f"  {sensor}: {recent[sensor]:.2f}  "
                         f"(healthy {self.baseline.healthy_mean[sensor]:.2f}, "
                         f"z={z_scores[sensor]:+.1f})")
        return "\n".join(lines)

    def assess_health(self, unit: int) -> str:
        """Overall wear of one in-service engine, calibrated against 100
        engines that ran to failure."""
        history = self.history(unit)
        if history.empty:
            return self.unknown_unit_message(unit)

        wear_pct = wear_index(history, self.baseline)
        recent = recent_means(history, self.baseline)
        z_scores = deviations(history, self.baseline)

        # Only the sensors furthest from healthy are worth reporting.
        worst_sensors = z_scores.abs().nlargest(WORST_SENSORS).index

        lines = [
            f"Unit {unit}: {verdict(wear_pct)}.",
            f"Wear index {wear_pct:.0f}/100.",
            f"In service {int(history.cycle.max())} cycles.",
            "",
            "Largest deviations from healthy:",
        ]
        for sensor in worst_sensors:
            lines.append(
                f"  {sensor}: {recent[sensor]:.2f} vs healthy "
                f"{self.baseline.healthy_mean[sensor]:.2f} "
                f"(z={z_scores[sensor]:+.1f})"
            )
        return "\n".join(lines)

    def search_maintenance_docs(
        self, query: str, top_k: int = DEFAULT_DOCS_HITS
    ) -> str:
        """Search the handbook and return the relevant passages with citations.

        Returns only a "not covered" statement, with no passages, when the best
        match is too weak to answer from.
        """
        if self.handbook is None:
            raise RuntimeError("No handbook index loaded; pass one to FleetTools.")
        top_k = max(1, min(int(top_k), MAX_DOCS_HITS))
        hits = search(query, top_k=top_k, index=self.handbook)

        # Judge coverage on the best hit, then keep only hits worth reading.
        best_band = confidence_band(hits[0])
        if best_band == "refuse":
            return NOT_COVERED.format(score=hits[0].score)
        relevant = [hit for hit in hits if confidence_band(hit) != "refuse"]

        header = CAUTIOUS_HEADER if best_band == "cautious" else CONFIDENT_HEADER
        sections = [header.format(score=hits[0].score)]
        for rank, hit in enumerate(relevant, start=1):
            # The chunk text starts with its heading path; keep only the body.
            body = hit.chunk.text.split("\n\n", 1)[-1]
            sections.append(f"{hit_heading(rank, hit)}\n{body}")
        return "\n\n".join(sections)

    @property
    def registry(self) -> dict[str, Callable[..., str]]:
        """Tool name -> bound method, as the agent loop dispatches them."""
        tools = {
            "rank_fleet": self.rank_fleet,
            "get_current_readings": self.get_current_readings,
            "assess_health": self.assess_health,
        }
        if self.handbook is not None:
            tools[DOCS_TOOL] = self.search_maintenance_docs
        return tools

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """JSON schemas for the tools in `registry`, as the API takes them."""
        if self.handbook is None:
            return TOOL_SCHEMAS
        return [*TOOL_SCHEMAS, DOCS_SCHEMA]


def hit_heading(rank: int, hit: SearchHit) -> str:
    """The bold citation line that opens one handbook hit."""
    heading = " > ".join(part for part in (hit.chunk.section, hit.chunk.subsection)
                         if part)
    return (f"**[{rank}] {hit.chunk.citation}** - *{heading}* "
            f"(relevance {hit.score:.2f})")


def load_tools(handbook_dir: Path | str | None = None) -> FleetTools:
    """Download the fleet data, calibrate, and load the handbook index if asked.

    `handbook_dir` is the folder `scripts/build_index.py` wrote to; None leaves
    the handbook tool out. Raises if the folder holds no index.
    """
    download()
    handbook = load_index(handbook_dir) if handbook_dir is not None else None
    return FleetTools(load_fleet(), build_baseline(load_failed()), handbook)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "rank_fleet",
        "description": (
            "Rank all 100 in-service engines by wear index (0 = as-new, "
            "100 = the level at which comparable engines failed). Use for "
            "fleet-wide questions: which engines are worst, what to inspect, "
            "how many are near failure. Returns a ranked list, not detail on "
            "any one engine."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "top_n": {"type": "integer",
                          "description": "How many to return. Default 10, max 25."},
                "worst_first": {"type": "boolean",
                                "description": "True for most worn (default), "
                                               "False for healthiest."},
            },
            "required": [],
        },
    },
    {
        "name": "get_current_readings",
        "description": (
            "Latest sensor values for one in-service engine, averaged over the "
            "last 10 cycles, each shown against the healthy fleet norm. Use "
            "when asked what an engine's readings are, or about a specific "
            "sensor."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "unit": {"type": "integer",
                         "description": "Engine unit ID, 1-100."}
            },
            "required": ["unit"],
        },
    },
    {
        "name": "assess_health",
        "description": (
            "Wear assessment for one in-service engine. Returns a wear index "
            "from 0 (as-new) to 100 (the level at which comparable engines "
            "failed), a plain-language verdict, and the sensors driving it. "
            "Use for questions about condition, degradation, whether an engine "
            "needs attention, or how worn it is."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "unit": {"type": "integer",
                         "description": "Engine unit ID, 1-100."}
            },
            "required": ["unit"],
        },
    },
]

DOCS_SCHEMA: dict[str, Any] = {
    "name": DOCS_TOOL,
    "description": (
        "Search the FAA Powerplant Handbook for maintenance guidance on turbine "
        "engines: inspections, procedures, intervals, troubleshooting, limits "
        "and terminology. Returns the best-matching passages, each headed by "
        "a citation (chapter and page) and a 0-1 relevance, or a statement "
        "that the handbook has nothing relevant. Query with a short "
        "maintenance topic or question, e.g. 'compressor blade inspection "
        "after foreign object damage'. It knows nothing about this fleet's "
        "sensor data."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string",
                      "description": "What to look up, in plain language."},
            "top_k": {"type": "integer",
                      "description": f"How many passages. Default "
                                     f"{DEFAULT_DOCS_HITS}, max {MAX_DOCS_HITS}."},
        },
        "required": ["query"],
    },
}
