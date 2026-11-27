from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import cheetah
import numpy as np
import torch
from pymoo.core.problem import Problem
from pymoo.core.variable import Choice
from scipy.constants import c as SPEED_OF_LIGHT


from latgen.ga.moo.genes import Gene
from latgen.ga.moo.lattice import build_lattice
from latgen.optim.bounded import BoundedOptimization, max_beam_size as largest_beam_size
from latgen.optim.gradient import BEAM_OBSERVABLES
from latgen.ga.moo.consts import (
    MIN_DRIFT_LENGTH,
    OBJECTIVE_FLOOR,
    BEAM_SIZE_TOLERANCE,
    OBSERVABLES,
)

# keys of _beam_observables(): any subset can be the objectives
DEFAULT_OBJECTIVES = ("sigma_x", "sigma_y", "centroid")


def _genome_seed(genome: Sequence[Gene], base_seed: int | None, restart: int = 0) -> int | None:
    """ Deterministic seed for a genome's initial element values, so the same genome always starts
    from the same values. restart > 0 gives independent seeds for further starting points."""
    if base_seed is None:
        return None
    gene_idx = [list(Gene).index(gene) for gene in genome]
    spawn_key = (restart,) if restart else ()
    seq = np.random.SeedSequence([base_seed, *gene_idx], spawn_key=spawn_key)
    return int(seq.generate_state(1)[0])


def _beam_observables(beam: cheetah.Beam) -> dict[str, float]:
    obs = {name: abs(getattr(beam, name).item()) for name in BEAM_OBSERVABLES}
    obs["spot_size"] = float(np.hypot(obs["sigma_x"], obs["sigma_y"]))
    obs["centroid"] = float(np.hypot(obs["mu_x"], obs["mu_y"]))
    return obs


def _net_bend(lattice: cheetah.Segment) -> float:
    """Sum of the dipole bending angles (rad): want 0 for a linac."""
    return sum(ele.angle.item() for ele in lattice.elements if isinstance(ele, cheetah.Dipole))


def _rigidity(beam: cheetah.Beam) -> float:
    return beam.p0c.item() / SPEED_OF_LIGHT


@dataclass(frozen=True)
class LatticeEvaluator:
    """Fitness of one genome. LatticeProblem._evaluate calls it once per genome that isn't cached yet.
    
    Parameter Notes
    -------
    max_beam_size: float, optional
        limit (m) on the rms beam distance at every element exit
    max_net_bend: float, optional
        limit (rad) on |net_bend|, so the beamline stays straight. TODO: enforce within optim; currently only the GA enforces it
    restarts: int, default=8
        see /dev_notes/check_evaluator/results.md
    seed: int, optional
        base seed for initial element values (see _genome_seed) and for the GA (run_nsga2),
        so one seed reproduces a whole run.
    """
    beam: cheetah.Beam
    optimizer: BoundedOptimization # NOTE: add support for GradientOptimizer if needed, for now not needed
    max_lattice_length: float
    min_lattice_length: float = 0.0
    min_drift_length: float = MIN_DRIFT_LENGTH
    max_beam_size: float | None = None
    max_net_bend: float | None = None
    restarts: int = 8
    seed: int | None = 0

    @property
    def n_constraints(self) -> int:
        # the first constraint is always on: the evaluation did not fail
        return 1 + (self.max_beam_size is not None) + (self.max_net_bend is not None)

    def violations(self, result: dict) -> list[float]:
        """returns pymoo G for Problem._evaluate(). <= 0 is feasible. A failed evaluation (see
        __call__) violates every constraint, so it is never feasible and ranks last."""
        if result.get("error"):
            return [1.0] * self.n_constraints
        G = [0.0]
        if self.max_beam_size is not None:
            G.append(result["max_beam_size"] / (self.max_beam_size * (1 + BEAM_SIZE_TOLERANCE)) - 1.0)
        if self.max_net_bend is not None:
            G.append(abs(result["net_bend"]) / self.max_net_bend - 1.0)
        return G

    def __call__(self, genome: Sequence[Gene]) -> dict:
        """Exit beam values, constraint values and the optimized lattice of the best restart, and
        "error": None. If the evaluation raises, only {"error": message}, so one failing genome
        does not stop the run (like Xopt's xopt_error)."""
        try:
            return self._evaluate(genome) | {"error": None}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def _evaluate(self, genome: Sequence[Gene]) -> dict:
        best_key, best_lattice, best_constraints = None, None, None
        for restart in range(self.restarts):
            # build lattice
            lattice = build_lattice(
                genome, self.max_lattice_length, _rigidity(self.beam), self.min_drift_length,
                seed=_genome_seed(genome, self.seed, restart),
            )
            # run optimizer
            candidate, loss = self.optimizer.optimize(
                lattice, self.beam, self.max_lattice_length, self.min_lattice_length,
                max_beam_size=self.max_beam_size,
            )
            constraints = {"max_beam_size": largest_beam_size(candidate, self.beam), "net_bend": _net_bend(candidate)}
            violation = sum(max(v, 0.0) for v in self.violations(constraints)) # how much was violated?

            # feasible restarts first (lowest loss), then the least total violation
            key = (violation > 0.0, violation if violation > 0.0 else loss)
            if best_key is None or key < best_key:
                # keep the best restart
                best_key, best_lattice, best_constraints = key, candidate, constraints

        with torch.no_grad():
            observables = _beam_observables(best_lattice.track(self.beam))

        # return the exit-beam values and constraint values.
        return observables | best_constraints | {"lattice": best_lattice}


class LatticeProblem(Problem):
    """Genomes of n_genes categorical genes, scored by a LatticeEvaluator.

    Every result is cached by `evaluations`, so a genome that comes back in a later generation
    is not optimized again (implemented since pymoo only removes duplicates within the current 
    population and its offspring). Fitness is deterministic for a fixed seed, so the cached 
    evaluations are exact.

    Parameters
    --------
    n_genes: int
        genome_length equivalent to xopt config
    genes: Sequence[Gene]
        allowed_genes equivalent to xopt config
    evaluator: LatticeEvaluator
        configured object for evaluation, similar to LatgenGenomeConfig
    objectives: Sequence[str], default=DEFAULT_OBJECTIVES
        list of objectives to optimize, choose from moo.consts.OBSERVABLES
    """

    def __init__(
        self,
        n_genes: int,
        genes: Sequence[Gene],
        evaluator: LatticeEvaluator,
        objectives: Sequence[str] = DEFAULT_OBJECTIVES,
    ):
        if unknown := set(objectives) - set(OBSERVABLES):
            raise ValueError(f"Unknown objectives {unknown}, choose from {OBSERVABLES}.")
        self.genes = list(genes)
        self.evaluator = evaluator
        self.objectives = list(objectives)
        self.map_fn: Callable | None = map
        self.evaluations: dict[tuple[Gene, ...], dict] = {} # used as cache, couldn't use the name `cache` since Problem already uses it
        super().__init__(
            vars={f"gene_{i}": Choice(options=self.genes) for i in range(n_genes)},
            n_obj=len(self.objectives),
            n_ieq_constr=evaluator.n_constraints,
            exclude_from_serialization=["map_fn"],
        )

    def _evaluate(self, X, out, *args, **kwargs):
        genomes = [tuple(x) for x in X]

        # check if genome has already been evaluated
        new = [g for g in dict.fromkeys(genomes) if g not in self.evaluations]

        # evaluate
        self.evaluations.update(zip(new, self.map_fn(self.evaluator, new)))
        scored = [self.evaluations[g] for g in genomes]

        for genome in new:
            if error := self.evaluations[genome].get("error"):
                warnings.warn(f"evaluation of {'-'.join(g.name for g in genome)} failed: {error}")

        # record pymoo F, fitness values (a failed evaluation has none: inf, it is infeasible anyway)
        F = [[r.get(name, np.inf) for name in self.objectives] for r in scored]
        out["F"] = np.maximum(np.array(F), OBJECTIVE_FLOOR)

        # record pymoo G, constraints
        out["G"] = np.array([self.evaluator.violations(r) for r in scored])
