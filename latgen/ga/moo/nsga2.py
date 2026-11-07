"""build pymoo NSGA-II (or NSGA-III) algorithm for latgen

Operators
--------
 - Sampling: (custom) LatticeSampling, every gene drawn uniformly from the allowed genes
 - Repair: (custom) LatticeRepair, fits every genome into max_lattice_length by swapping elements for
   a short replacement gene. Runs before duplicate elimination and evaluation.
 - Crossover: (pymoo) TwoPointCrossover, swaps a contiguous chunk of genes between two parents
 - Mutation: (pymoo) ChoiceRandomMutation, redraws a gene from the allowed genes (can redraw the same one)
 - Selection: (pymoo default) binary TournamentSelection
 - Survival: (pymoo default) RankAndCrowding, the core of NSGA-II. Feasible individuals rank first.
   NSGA-III (algorithm="nsga3") keeps every operator above and only changes survival: the last front
   is thinned by reference directions instead of crowding distance (better spread for 3+ objectives).
 - Duplicates: genomes are compared gene by gene (pymoo's default compares numeric distances,
   which do not exist for Gene). Repeats across generations are caught/cached by LatticeProblem.evaluations.

(added) Checkpoints: pickled after every generation so a run can resume exactly where it stopped, similar to Xopt.
"""
from __future__ import annotations

import math
import os
import pickle
from typing import Callable

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3, comp_by_cv_then_random
from pymoo.core.callback import Callback
from pymoo.core.duplicate import ElementwiseDuplicateElimination
from pymoo.core.result import Result
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.rm import ChoiceRandomMutation
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.util.ref_dirs import get_reference_directions

from latgen.ga.moo.genes import Gene
from latgen.ga.moo.lattice import fits
from latgen.ga.moo.operators import LatticeRepair, LatticeSampling
from latgen.ga.moo.problem import LatticeProblem


def _same_genome(a, b) -> bool:
    return bool((a.X == b.X).all())


def _compare_by_cv_then_random(pop, P, random_state=None, **kwargs):
    """NSGA-III's default tournament (pymoo's comp_by_cv_then_random), as a plain function: pymoo's own
    is wrapped by a decorator that pickle can't save, which would break every NSGA-III checkpoint."""
    return comp_by_cv_then_random(pop, P, random_state=random_state, **kwargs)


def _reference_directions(n_obj: int, pop_size: int):
    """Das-Dennis reference directions for NSGA-III: the finest even spacing with at most pop_size
    directions (pop_size directions for 2 objectives)."""
    p = 1
    while math.comb(p + n_obj, n_obj - 1) <= pop_size: # number of directions with p + 1 partitions
        p += 1
    return get_reference_directions("das-dennis", n_obj, n_partitions=p)


class GenerationLog(Callback):
    """*ai scripted*: Log the population after every generation"""

    def __init__(self):
        super().__init__()
        self.data = {"X": [], "F": [], "CV": [], "n_front": [], "n_evaluated": []}

    def notify(self, algorithm: NSGA2):
        self.data["X"].append(algorithm.pop.get("X")) # genomes
        self.data["F"].append(algorithm.pop.get("F")) # objectives
        self.data["CV"].append(algorithm.pop.get("CV")[:, 0]) # constraint violation, 0 = feasible
        self.data["n_front"].append(len(algorithm.opt)) # size of feasible Pareto front
        self.data["n_evaluated"].append(len(algorithm.problem.evaluations)) # number of genomes evaluated so far


def setup_nsga2(
    problem: LatticeProblem,
    pop_size: int = 50,
    n_gen: int = 100,
    mutation_prob: float | None = None,
    replacement: Gene = Gene.C,
    seed: int | None = None,
    verbose: bool = True,
    algorithm: str = "nsga2",
) -> NSGA2 | NSGA3:
    """NSGA-II (or NSGA-III) for a fixed n_gen generations, seeded by `seed` (default problem.evaluator.seed).

    Parameters
    -------
    pop_size: int = 50
        Population size
    n_gen: int = 100
        Number of generations
    mutation_prob: float, default=1/n_genes
        probability that each gene changes in ChoiceRandomMutation; redraws with probability
        mutation_prob * k / (k - 1).
    replacement: Gene=Gene.C
        gene that LatticeRepair swaps in to shorten a genome that does not fit.
    seed: int, default=problem.evaluator.seed
        GA seed (sampling, selection, crossover, mutation). Apart from the evaluator's seed, so GA runs
        with different seeds can share the same fitness for every genome.
    verbose: bool=True
    algorithm: str = "nsga2"
        "nsga2" or "nsga3". Both use the same operators; NSGA-III adds Das-Dennis reference
        directions (see _reference_directions).
    """
    evaluator = problem.evaluator

    # validate replacement
    if replacement not in problem.genes:
        raise ValueError(f"replacement {replacement.name} is not one of the allowed genes.")
    if not fits([replacement] * problem.n_var, evaluator.max_lattice_length, evaluator.min_drift_length):
        raise ValueError(f"{problem.n_var} x {replacement.name} (the repair's replacement) does not fit "
                         f"in max_lattice_length = {evaluator.max_lattice_length} m.")

    # set up algorithm
    k = len(problem.genes)
    p = 1.0 / problem.n_var if mutation_prob is None else mutation_prob
    operators = dict(
        sampling=LatticeSampling(),
        repair=LatticeRepair(replacement),
        crossover=TwoPointCrossover(),
        mutation=ChoiceRandomMutation(prob_var=min(1.0, p * k / (k - 1)) if k > 1 else 0.0),
        eliminate_duplicates=ElementwiseDuplicateElimination(cmp_func=_same_genome),
        callback=GenerationLog(),
    )
    if algorithm == "nsga2":
        ga = NSGA2(pop_size=pop_size, **operators)
    elif algorithm == "nsga3":
        ga = NSGA3(
            ref_dirs=_reference_directions(problem.n_obj, pop_size), pop_size=pop_size,
            selection=TournamentSelection(func_comp=_compare_by_cv_then_random), **operators,
        )
    else:
        raise ValueError(f'algorithm must be "nsga2" or "nsga3", not {algorithm!r}.')
    seed = evaluator.seed if seed is None else seed
    return ga.setup(problem, termination=("n_gen", n_gen), seed=seed, verbose=verbose)


def run_nsga2(algorithm: NSGA2, checkpoint: str | os.PathLike, map_fn: Callable = map) -> Result:
    """ Run/continue until the algorithm's termination, checkpointing after every generation.

    map_fn: maps the evaluator over new genomes, an executor's map for parallel evaluation (see scripts/moo_run.py)
    """
    algorithm.problem.map_fn = map_fn
    while algorithm.has_next(): 
        algorithm.next()
        # write to a temporary file first, so a run killed mid-write keeps its last checkpoint
        with open(f"{checkpoint}.tmp", "wb") as f:
            pickle.dump(algorithm, f)
        os.replace(f"{checkpoint}.tmp", checkpoint)
    return algorithm.result() # Result.opt = Pareto front of the final population.


def load_checkpoint(checkpoint: str | os.PathLike) -> NSGA2:
    with open(checkpoint, "rb") as f:
        return pickle.load(f)
