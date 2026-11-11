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

# The run counts as stalled when the hypervolume grew less than STALL_TOLERANCE
# (relative) over the last STALL_WINDOW generations
STALL_WINDOW = 3
STALL_TOLERANCE = 0.01


@dataclass
class StepReport:
    """State of a GA run after a step

    Attributes:
        generation: generations completed so far
        n_evaluated: candidates evaluated so far
        elapsed_s: wall time of this step (s)
        generations_left: generations the budget still allows
        feasible_fraction: fraction of the current population that meets every constraint
        best_spot_size: smallest feasible spot size seen so far (m), None if none are feasible
        best_centroid: smallest feasible centroid seen so far (m), None if none are feasible
        hypervolume: hypervolume of each generation (only comparable within this report)
        hypervolume_gain: relative hypervolume gain over the last STALL_WINDOW generations,
            None while there are not enough generations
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
    hypervolume_gain: float | None
    pareto: pd.DataFrame

    @property
    def no_feasible(self) -> bool:
        return self.best_spot_size is None

    @property
    def stalled(self) -> bool:
        return self.hypervolume_gain is not None and self.hypervolume_gain < STALL_TOLERANCE

    @property
    def budget_exhausted(self) -> bool:
        return self.generations_left <= 0

    def to_text(self, max_rows: int = 5) -> str:
        """Plain-text summary, short enough to put into an LLM prompt"""

        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3e}"

        gain = "n/a" if self.hypervolume_gain is None else f"{self.hypervolume_gain:+.1%}"
        lines = [
            f"Generation {self.generation} ({self.n_evaluated} candidates evaluated, "
            f"step took {self.elapsed_s:.0f} s, {self.generations_left} generations left in budget)",
            f"Feasible fraction of population: {self.feasible_fraction:.0%}",
            f"Best feasible spot size: {fmt(self.best_spot_size)} m, "
            f"best feasible centroid: {fmt(self.best_centroid)} m",
            f"Hypervolume gain over last {STALL_WINDOW} generations: {gain}",
            f"Flags: stalled={self.stalled}, no_feasible={self.no_feasible}, "
            f"budget_exhausted={self.budget_exhausted}",
            "Pareto front (best spot sizes first):",
        ]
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
        pareto = pd.DataFrame()
    else:
        hypervolume = hypervolume_history(run).tolist()
        pareto = pareto_table(run)

    gain = None
    if len(hypervolume) > STALL_WINDOW:
        before, now = hypervolume[-1 - STALL_WINDOW], hypervolume[-1]
        gain = (now - before) / max(before, 1e-12)

    return StepReport(
        generation=run.n_generations,
        n_evaluated=len(run.data),
        elapsed_s=elapsed_s,
        generations_left=generations_left,
        feasible_fraction=feasible_fraction,
        best_spot_size=best_spot,
        best_centroid=best_centroid,
        hypervolume=hypervolume,
        hypervolume_gain=gain,
        pareto=pareto,
    )
