"""Reads analysis summaries back, and renders markdown tables with corrected tests.

``Results`` gives any family's mean, or the paired difference of any two, from
``<root>/<layout>/<population>/summary.json`` (written by
``scripts/analyze_overcooked.py``). ``Table`` renders rows as markdown and marks the
differences that stay significant after a Holm correction within their column.

Usage:
    r = Results("adhoc_teamwork/results/overcooked")
    t = Table("Adaptive against uniform", ["Layout", "Difference"], text_columns=1)
    t.add("unident_s", r.difference("unident_s", "hsp-w1", "arm/adaptive_ensemble", "static_ensemble"))
    print(t.render())
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

from adhoc_teamwork.evaluation.aggregate import holm_adjust, paired_bootstrap_difference

SIGNIFICANCE_LEVEL = 0.05


class Results:
    """Every summary under one results directory, read on demand."""

    def __init__(self, root: str):
        self.root = root
        self._cache: Dict[tuple, Optional[dict]] = {}

    def summary(self, layout: str, population: str) -> Optional[dict]:
        """One population's summary.json, or None if it has none."""
        key = (layout, population)
        if key not in self._cache:
            path = os.path.join(self.root, layout, population, "summary.json")
            self._cache[key] = None
            if os.path.exists(path):
                with open(path) as f:
                    self._cache[key] = json.load(f)
        return self._cache[key]

    def partners(self, layout: str, population: str, group: str) -> Optional[List[str]]:
        """Names of one group's partners, or None if the population skips the group."""
        s = self.summary(layout, population)
        return s["partner_groups"].get(group) if s and "partner_groups" in s else None

    def partners_by_group(self, layout: str, population: str) -> Dict[str, List[str]]:
        """Every group the population is evaluated on."""
        s = self.summary(layout, population)
        return s.get("partner_groups", {}) if s else {}

    def scores(self, layout: str, population: str, family: str, group: str) -> Optional[Dict[str, float]]:
        """{partner: mean over seeds}, or None unless every partner of the group has one."""
        partners = self.partners(layout, population, group)
        means = (self.summary(layout, population) or {}).get("partner_means", {}).get(family)
        if partners is None or means is None or not all(p in means for p in partners):
            return None
        return {p: means[p] for p in partners}

    def mean(self, layout: str, population: str, family: str, group: str = "biased") -> Optional[float]:
        """A family's mean return on one group, or None if unfinished."""
        scores = self.scores(layout, population, family, group)
        return None if scores is None else sum(scores.values()) / len(scores)

    def best_baseline(self, layout: str, population: str, group: str, argmax: bool) -> Optional[str]:
        """The best baseline family that the group is held out from."""
        s = self.summary(layout, population)
        if not s or group not in s.get("best_baselines", {}):
            return None
        return s["best_baselines"][group]["best_baseline_argmax" if argmax else "best_baseline"]

    def difference(
        self, layout: str, population: str, a: str, b: str, group: str = "biased", population_b: str = None
    ) -> Optional[dict]:
        """a - b on one group; b may come from another population's file (same partners)."""
        sa = self.scores(layout, population, a, group)
        sb = self.scores(layout, population_b or population, b, group)
        if sa is None or sb is None or sorted(sa) != sorted(sb):
            return None
        return paired_bootstrap_difference(sa, sb, sorted(sa))


class Table:
    """A markdown table whose difference cells are Holm-adjusted within each column."""

    def __init__(self, title: str, header: Sequence[str], note: str = "", text_columns: int = 2):
        self.title, self.header, self.note, self.text_columns = title, list(header), note, text_columns
        self.rows: List[list] = []

    def add(self, *cells) -> None:
        """Append a row. A dict is a difference (see ``paired_bootstrap_difference``)."""
        self.rows.append(list(cells))

    def _significant(self) -> Dict[Tuple[int, int], bool]:
        """{(row, column) of each difference: whether it survives its column's correction}."""
        differences = {(i, j): c for i, row in enumerate(self.rows) for j, c in enumerate(row) if isinstance(c, dict)}
        significant = {}
        for column in {j for _, j in differences}:
            p_values = {key: c["p_value"] for key, c in differences.items() if key[1] == column}
            significant.update({key: p <= SIGNIFICANCE_LEVEL for key, p in holm_adjust(p_values).items()})
        return significant

    @staticmethod
    def _cell(value, significant: bool) -> str:
        """One cell's text; None is an unfinished run."""
        if isinstance(value, dict):
            interval = f"[{value['ci95_low']:+.1f}, {value['ci95_high']:+.1f}]"
            return f"{value['mean_difference']:+.1f} {interval}" + (" †" if significant else "")
        if isinstance(value, float):
            return f"{value:.1f}"
        return "-" if value is None else str(value)

    def render(self) -> str:
        """The table as markdown, with a footnote if it holds any difference."""
        significant = self._significant()
        lines = [f"### {self.title}", ""]
        if self.note:
            lines += [self.note, ""]
        alignment = ["---" if j < self.text_columns else "---:" for j in range(len(self.header))]
        lines += ["| " + " | ".join(self.header) + " |", "|" + "|".join(alignment) + "|"]
        for i, row in enumerate(self.rows):
            cells = [self._cell(value, significant.get((i, j), False)) for j, value in enumerate(row)]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        if significant:
            columns = len({j for _, j in significant})
            plural = "s" if columns > 1 else ""
            lines.append(
                f"† = significant at 0.05 after Holm correction within its column ({len(significant)} comparisons in {columns} column{plural})."
            )
        return "\n".join(lines) + "\n"
