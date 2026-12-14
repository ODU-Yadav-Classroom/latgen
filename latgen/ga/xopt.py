"""setup for using Xopt's NSGA-II for latgen
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from typing import Sequence, Optional
from cheetah import ParticleBeam
import torch
from xopt import Evaluator, Xopt, VOCS
from xopt.generators.ga.operators import CrossoverOperator, MutationOperator

from latgen.optim.bounded import BoundedOptimization, max_beam_size
from latgen.optim.gradient import BEAM_OBSERVABLES, GradientOptimization
from latgen.optim.utils import _beam_loss as beam_loss
from latgen.optim.utils import _loss_scale as loss_scale
from latgen.ga.genome import BEAM_SIZE_TOLERANCE, LatgenGenomeConfig
from latgen.ga.custom_nsga2 import SeededNSGA2Generator
from latgen.ga.lattice import apply_element_settings

OBJECTIVES = {name: "MINIMIZE" for name in BEAM_OBSERVABLES}
# spot_size = sqrt(sigma_x^2 + sigma_y^2), centroid = sqrt(mu_x^2 + mu_y^2)
SPOT_CENTROID_OBJECTIVES = {"spot_size": "MINIMIZE", "centroid": "MINIMIZE"}

class LatgenXoptGeneticAlgorithm:
    def __init__(
        self,
        epochs: int,
        genome_config: LatgenGenomeConfig,
        optimizer: GradientOptimization | BoundedOptimization,
        crossover: CrossoverOperator,
        mutation: MutationOperator,
        output_dir: str | os.PathLike | None=None,
        objectives: dict[str, str] = OBJECTIVES,
        population_size: int = 50,
        restarts: int = 1,
    ):
        """
        Parameters
        -----
        epochs: int
            Number of epochs to run GA (i.e. number of generations to consider)
        genome_config: LatgenGenomeConfig
            configuration settings for each genome individual
        optimizer: GradientOptimization | BoundedOptimization
            optimizer for the inner optimization layer (element settings of one genome)
        crossover: CrossoverOpertaor
            Xopt GA crossover object
        mutation: MutationOperator
            Xopt GA mutation object
        output_dir: str | os.PathLike, optional
            (Xopt) Directory to save algorithm state and population history. The path actually
            written to, after expansion and collision avoidance, is `output_dir_resolved`.
        objectives: dict[str, str] = OBJECTIVES
            any of BEAM_OBSERVABLES from optim.gradient, "spot_size", or "centroid"
            (ie: SPOT_CENTROID_OBJECTIVES)
        population_size: int = 50
            population size of each generation
        restarts: int = 1
            starting points (initial element values) optimized per genome; the lowest-loss one
            is its fitness. The optimum depends strongly on the start, so this makes a genome's
            fitness much less noisy.

        Attributes
        -----
        run_ga: Runs the GA. You can come back from a checkpoint by specifying checkpoint_file
        """
        self.epochs = epochs
        self.output_dir = output_dir
        self.genome_config = genome_config
        self.optimizer = optimizer
        self.objectives = objectives
        self.crossover = crossover
        self.mutation = mutation
        self.pop_size = population_size
        self.restarts = restarts

        self.xopt: Optional[Xopt] = None


    @staticmethod
    def evaluate_genome(
        inputs: dict,
        genome_config: LatgenGenomeConfig,
        beam: ParticleBeam,
        optimizer: GradientOptimization | BoundedOptimization,
        restarts: int = 1,
    ) -> dict:
        genome: Sequence[float] = genome_config.decode_genome(inputs)
        scale = loss_scale(beam)

        limit = genome_config.max_beam_size
        optim_lattice, best_key, best_size = None, None, None
        for restart in range(restarts):
            # seeded per genome (and restart), so re-evaluating a genome reproduces its fitness
            lattice = genome_config.to_randomized_lattice(
                genome, seed=genome_config.genome_seed(genome, restart)
            )

            if isinstance(optimizer, BoundedOptimization):
                candidate, loss = optimizer.optimize(
                    lattice, beam, genome_config.max_lattice_length, genome_config.min_lattice_length,
                    max_beam_size=limit,
                )
            else:
                # projection keeps parameters physical after every step
                candidate, _, _ = optimizer.optimize(
                    lattice, beam, projection=genome_config.constraint_projection
                )
                with torch.no_grad():
                    loss = beam_loss(candidate.track(beam), scale).item()

            # feasible restarts first (lowest loss), then the least oversized one
            size = max_beam_size(candidate, beam)
            feasible = limit is None or size <= limit * (1 + BEAM_SIZE_TOLERANCE)
            key = (not feasible, loss if feasible else size)
            if best_key is None or key < best_key:
                optim_lattice, best_key, best_size = candidate, key, size

        # TODO: retrieve obj. values from optimizer instead of running beam again
        with torch.no_grad():
            optim_beam = optim_lattice.track(beam)

        # NOTE: absolute value to MINIMIZE to zero
        vocs_objectives = {
            name: float(abs(getattr(optim_beam, name)))
            for name in BEAM_OBSERVABLES
        }
        # combined observables (always returned, so either objective set can be used)
        vocs_objectives["spot_size"] = float(np.hypot(vocs_objectives["sigma_x"], vocs_objectives["sigma_y"]))
        vocs_objectives["centroid"] = float(np.hypot(vocs_objectives["mu_x"], vocs_objectives["mu_y"]))

        # NOTE: passing additional metadata (this won't get processed by Xopt, but will get saved)
        # read from the optimized lattice itself: the optimizer's value history is recorded
        # before each step, so its last entry lags the lattice that produced the objectives.
        final_settings = {
            ele.name: {param: p.item() for param, p in ele.named_parameters(recurse=False)}
            for ele in optim_lattice.elements
        }

        # total length and beam size are checked against LatgenGenomeConfig.xopt_constraints
        return (
            vocs_objectives
            | {"lattice_length": optim_lattice.length.item(), "max_beam_size": best_size}
            | final_settings
        )


    @property
    def xopt_vocs(self) -> VOCS:
        return VOCS(
            variables=self.genome_config.xopt_variables, 
            objectives=self.objectives,
            constraints=self.genome_config.xopt_constraints,
            )


    @property
    def xopt_evaluator(self) -> Evaluator:
        """ max_workers: Number of candidates to evaluate per xopt.step()
                For GA, we want this to be the population size.
            executor: at most one process per CPU, each with one torch thread. Otherwise
                population_size processes x torch's default thread count oversubscribe the CPUs.
        """
        executor = None
        if self.pop_size > 1:
            executor = ProcessPoolExecutor(
                max_workers=min(self.pop_size, os.cpu_count() or 1),
                initializer=torch.set_num_threads,
                initargs=(1,),
            )
        return Evaluator(
            function=self.evaluate_genome, 
            function_kwargs={
                "genome_config": self.genome_config,
                "beam": self.genome_config.input_beam,
                "optimizer": self.optimizer,
                "restarts": self.restarts,
            },
            max_workers=self.pop_size,
            executor=executor,
            )


    def run_ga(
            self,
            checkpoint_freq: int = 1,
            checkpoint_file: str | None=None,
            deduplicate_output: bool = True,
        ) -> Xopt:
        """
        checkpoint_freq : int, default=1
            (Xopt) Frequency (in generations) at which to save checkpoints.
        checkpoint_file : str, optional
            (Xopt) Path to checkpoint file to load from. If provided, the generator will be initialized
            from the checkpoint state. 
        deduplicate_output : bool, default=True
            (Xopt) Whether to ensure all generated candidates are unique.
        """

        if checkpoint_file is None:
            init_pop = self.genome_config.random_population(self.pop_size)
        else:
            init_pop = []

        generator = SeededNSGA2Generator(
            initial_population=init_pop,
            vocs=self.xopt_vocs,
            population_size=self.pop_size,
            crossover_operator=self.crossover,
            mutation_operator=self.mutation,
            output_dir=self.output_dir,
            checkpoint_freq=checkpoint_freq,
            checkpoint_file=checkpoint_file,
            deduplicate_output=deduplicate_output,
            # replaces initial genomes that deduplication drops (instead of crashing)
            refill_genes=[float(g) for g in self.genome_config.allowed_genes],
        )

        self.xopt = Xopt(
            vocs=self.xopt_vocs,
            generator=generator, 
            evaluator=self.xopt_evaluator
        )

        for _ in range(self.epochs):
            self.xopt.step()

        return self.xopt


    def candidate_from_row(self, row: pd.Series) -> dict:
        """Rebuild a candidate (genome, initial + optimized lattice) from an Xopt data row."""
        genome = self.genome_config.decode_genome(row)
        lattice_rand = self.genome_config.to_randomized_lattice(genome)
        lattice = apply_element_settings(copy.deepcopy(lattice_rand), row.to_dict())

        return {
            "genome": genome,
            "spot_size": float(np.sqrt(row["sigma_x"]**2 + row["sigma_y"]**2)),
            "centroid": float(np.sqrt(row["mu_x"]**2 + row["mu_y"]**2)),
            "lattice_rand": lattice_rand,   # initial values the optimizer started from
            "lattice": lattice,             # optimized values that produced the objectives
            "settings": [row[name] for name in lattice.element_names],
            }


    def _best_candidate(self, score: pd.Series) -> dict | None:
        if self.xopt is None:
            return None
        data = self.xopt.data
        valid = data[~data["xopt_error"].astype(bool) & self.xopt.vocs.feasibility_data(data)["feasible"]]
        if valid.empty:
            return None
        return self.candidate_from_row(valid.loc[score.loc[valid.index].idxmin()])


    def get_best_spot_size_candidate(self) -> dict | None:
        if self.xopt is None:
            return None
        df = self.xopt.data
        return self._best_candidate(np.sqrt(df["sigma_x"]**2 + df["sigma_y"]**2))


    def get_best_centroid_candidate(self) -> dict | None:
        if self.xopt is None:
            return None
        df = self.xopt.data
        return self._best_candidate(np.sqrt(df["mu_x"]**2 + df["mu_y"]**2))


    def get_pareto_front_of_final_population(self) -> pd.DataFrame | None:
        """Feasible, non-dominated individuals of the final NSGA-II population
        (variables + objectives + constraints)."""
        if self.xopt is None:
            return None

        vocs = self.xopt.vocs
        pop_df = pd.DataFrame(self.xopt.generator.pop)
        pop_df = pop_df[vocs.feasibility_data(pop_df)["feasible"]].reset_index(drop=True)
        front = non_dominated_mask(pop_df[vocs.objective_names].to_numpy())
        columns = vocs.variable_names + vocs.objective_names + vocs.constraint_names
        return pop_df.loc[front, columns].reset_index(drop=True)


def non_dominated_mask(F: np.ndarray) -> np.ndarray:
    """Boolean mask of the rows of F (n_points, n_objectives; minimized) that no other row dominates."""
    F = np.asarray(F, dtype=float)
    mask = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        dominated_by = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        mask[i] = not dominated_by.any()
    return mask



    
