"""Summary of a GA run after a step for an agent to judge

Attributes:
    StepReport: metrics of the run so far, plus flags for the accept/iterate decision
    build_report: StepReport from a live Xopt object
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from xopt import Xopt

from latgen.ga.analysis import GARun, hypervolume_history, pareto_table

# generations of history shown by to_text(). Whether the run has converged is left to the
# agent (see agent/.claude/rules/latgen-design.md); the report only gives the trend.
HISTORY_ROWS = 5


@dataclass
class StepReport:
    """State of a GA run after a step: measurements only, no accept / iterate verdict

    Attributes:
        generation: generations completed so far
        n_evaluated: candidates evaluated so far
        elapsed_s: wall time of this step (s)
        generations_left: generations the budget still allows
        feasible_fraction: fraction of the current population that meets every constraint
        best_spot_size: smallest feasible spot size seen so far (m), None if none are feasible
        best_centroid: smallest feasible centroid seen so far (m), None if none are feasible
        hypervolume: hypervolume of each generation (only comparable within this report)
        history: per generation: best feasible spot size in the population (m, NaN if
            none) and relative hypervolume change from the previous generation (NaN if
            undefined). Computed from one consistent hypervolume, so use it rather than
            comparing hypervolume values between reports
        pareto: non-dominated, feasible candidates of the current population
    """

    generation: int
    n_evaluated: int
    elapsed_s: float
    generations_left: int
    feasible_fraction: float
    best_spot_size: float | None
    best_centroid: float | None
    hypervolume: list[float]
    history: pd.DataFrame
    pareto: pd.DataFrame

    @property
    def no_feasible(self) -> bool:
        return self.best_spot_size is None

    @property
    def budget_exhausted(self) -> bool:
        return self.generations_left <= 0

    def to_text(self, max_rows: int = 5) -> str:
        """Plain-text summary, short enough to put into an LLM prompt"""

        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3e}"

        lines = [
            f"Generation {self.generation} ({self.n_evaluated} candidates evaluated, "
            f"step took {self.elapsed_s:.0f} s, {self.generations_left} generations left in budget)",
            f"Feasible fraction of population: {self.feasible_fraction:.0%}",
            f"Best feasible spot size: {fmt(self.best_spot_size)} m, "
            f"best feasible centroid: {fmt(self.best_centroid)} m",
            f"Flags: no_feasible={self.no_feasible}, budget_exhausted={self.budget_exhausted}",
            f"Progress (last {HISTORY_ROWS} generations):",
        ]
        if self.history.empty:
            lines.append("  (no feasible candidates yet)")
        else:
            recent = self.history.tail(HISTORY_ROWS).copy()
            recent["best_spot_size"] = recent["best_spot_size"].map(
                lambda v: "n/a" if pd.isna(v) else f"{v:.3e}"
            )
            recent["hypervolume_change"] = recent["hypervolume_change"].map(
                lambda v: "n/a" if pd.isna(v) else f"{v:+.1%}"
            )
            lines.append(recent.to_string(index=False))
        lines.append("Pareto front (best spot sizes first):")
        if self.pareto.empty:
            lines.append("  (no feasible candidates)")
        else:
            lines.append(self.pareto.head(max_rows).to_string(index=False, float_format="%.3e"))
        return "\n".join(lines)


def build_report(xopt: Xopt, generations_left: int, elapsed_s: float) -> StepReport:
    """StepReport of a live Xopt object (ie: LatgenXoptGeneticAlgorithm.xopt)"""
    run = GARun.from_xopt(xopt)

    population = run.generation()
    feasible_fraction = float(run.feasible(population).mean()) if len(population) else 0.0

    valid = run.valid_data
    best_spot = float(valid["spot_size"].min()) if not valid.empty else None
    best_centroid = float(valid["centroid"].min()) if not valid.empty else None

    if valid.empty:
        hypervolume: list[float] = []
        history = pd.DataFrame()
        pareto = pd.DataFrame()
    else:
        hv = hypervolume_history(run)
        hypervolume = hv.tolist()
        best_spot_by_gen = run.valid_populations.groupby("xopt_generation")["spot_size"].min()
        history = pd.DataFrame(
            {
                "generation": hv.index,
                "best_spot_size": best_spot_by_gen.reindex(hv.index).to_numpy(),
                # 0 -> NaN: no change is defined after a generation with no feasible candidates
                "hypervolume_change": (hv / hv.shift(1).replace(0.0, float("nan")) - 1).to_numpy(),
            }
        )
        pareto = pareto_table(run)

    return StepReport(
        generation=run.n_generations,
        n_evaluated=len(run.data),
        elapsed_s=elapsed_s,
        generations_left=generations_left,
        feasible_fraction=feasible_fraction,
        best_spot_size=best_spot,
        best_centroid=best_centroid,
        hypervolume=hypervolume,
        history=history,
        pareto=pareto,
    )
