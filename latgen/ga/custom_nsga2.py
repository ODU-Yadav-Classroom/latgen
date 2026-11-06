"""subclass of NSGA2Generator to support custom initial populations
    *   without this, the generator creates the initial population  
        from a uniform distribution of continuous real numbers.

"""
from xopt.generators.ga.nsga2 import NSGA2Generator
from xopt.generators.ga.operators import DummyCrossover, DummyMutation
from pydantic import Field
from typing import Literal, Annotated, Optional, Tuple, Sequence
import numpy as np


class SeededNSGA2Generator(NSGA2Generator):
    """subclass of NSGA2Generator to take a custom initial population
    """
    initial_population: list[list[float]] = Field(default_factory=list) # same type as Xopt source

    # Genes to draw random replacements from when the initial population is exhausted before a
    # population exists. Happens with deduplicate_output=True: duplicate genomes in the initial
    # population are dropped and Xopt asks for replacements. None keeps the old behavior (raise).
    refill_genes: Optional[list[float]] = None

    def _generate(self, n_candidates: int) -> list[dict]:
        if self.initial_population: # will only be True during initial pop generation
            if n_candidates > len(self.initial_population):
                raise ValueError(
                    "Requested more candidates than remain in initial_population."
                )

            rows = self.initial_population[:n_candidates]
            self.initial_population = self.initial_population[n_candidates:] # this makes it empty for future runs

            self._logger.debug( # similar logic as parent
                f"loaded {n_candidates} initial candidates, {len(self.initial_population)} remain "
                f"(no population exists yet)"
            )

        elif not self.pop:
            if not self.refill_genes:
                raise RuntimeError(
                    "The initial population has been exhausted before Xopt "
                    "formed an evaluated population."
                )

            n_genes = len(self.vocs.variable_names)
            rows = np.random.choice(self.refill_genes, size=(n_candidates, n_genes)).tolist()

            self._logger.debug(
                f"drew {n_candidates} random replacement candidates (no population exists yet)"
            )

        else:
            return super()._generate(n_candidates)

        candidates = [ # same logic as parent
            dict(zip(self.vocs.variable_names, individual))
            for individual in rows
        ]

        for cand in candidates: # same logic as parent
            cand["xopt_parent_generation"] = self.n_generations
            cand["xopt_candidate_idx"] = self.n_candidates
            self.n_candidates += 1

        return candidates


class TwoPointCrossover(DummyCrossover):
    """ Two-point crossover that swaps intact contiguous chunks between two parents.
    The hope is that the offspring inherits convenient lattice structures (ex, QF-Drift-QD triplets).
    """
    name: Literal["_dummy"] = "_dummy"

    def __call__(self, parent_a: np.ndarray, parent_b: np.ndarray, bounds: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray]:
        """ two parents -> two offsprings
        overrides parent CrossoverOperator __call__

        Parameters
        ----------
        parent_a : numpy.ndarray
            (Xopt) First parent solution, a 1D array of decision variables.
        parent_b : numpy.ndarray
            (Xopt) Second parent solution, a 1D array of decision variables with
            the same shape as parent_a.
        bounds : numpy.ndarray
            (Not used) Bounds for decision variables, shape (2, n) where n is the number
            of variables. bounds[0] contains lower bounds, bounds[1] contains
            upper bounds.

        Returns
        -------
        tuple of numpy.ndarray
            A tuple containing two offspring solutions (child_a, child_b),
            each with the same shape as the parents.

        Notes
        -----
        The implementation follows these steps:
        1. Fallback if genome is too small for two pints
        2. Select two random crossover points within genome length
        3. Swap the inner chunks between the parents at those points
        """
        genome_length = len(parent_a)
        
        # fallback if the genome is too small for two points
        if genome_length < 2:
            return parent_a.copy(), parent_b.copy()

        # select two random crossover points from 0..genome_length (inclusive),
        # so the swapped chunk [pt1:pt2] can include the last gene
        pt1, pt2 = np.sort(np.random.choice(genome_length + 1, 2, replace=False))

        c1 = parent_a.copy()
        c2 = parent_b.copy()

        # swap the inner chunks between the parents
        c1[pt1:pt2] = parent_b[pt1:pt2]
        c2[pt1:pt2] = parent_a[pt1:pt2]

        return c1, c2


class CategoricalMutation(DummyMutation):
    """ Categorical mutation that replaces a random gene with a completely 
    new, randomly chosen valid gene (excluding the current value).

    Parameters
    ----------
    allowed_genes: Sequence[float]
        List of allowed genes to choose from.
    pm: float, optional
        (Xopt) Mutation probability for each decision variable, between 0 and 1.
        If None, defaults to 1/n where n is the number of variables.
    
    Returns
    ----------
    numpy.ndarray 
        Mutated genome
    """
    name: Literal["_dummy"] = "_dummy"
    
    pm: Annotated[
        Optional[float], 
        Field(strict=True, ge=0, le=1, description="Mutation probability or 1/n if None")
    ] = None # same as xopt source

    allowed_genes: Sequence[float] = Field(min_length=1)

    def __call__(self, parent: np.ndarray, bounds: np.ndarray) -> np.ndarray:
        pm = 1.0 / parent.size if self.pm is None else self.pm # default 1/n
        
        mutated = parent.copy()
        do_mutation = np.random.random(parent.shape) < pm

        # random reset selected genes
        for i in np.where(do_mutation)[0]:
            current_val = mutated[i]
            
            # exclude current value to ensure a swap
            choices = [g for g in self.allowed_genes if g != current_val]
            if choices:
                mutated[i] = np.random.choice(choices)

        return mutated