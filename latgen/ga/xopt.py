"""setup for using Xopt's NSGA-II for latgen
"""
from __future__ import annotations

import os
import numpy as np
from typing import Sequence, Optional
from cheetah import ParticleBeam
import torch
from xopt import Evaluator, Xopt, VOCS
from xopt.generators.ga.operators import CrossoverOperator, MutationOperator

from latgen.optim.gradient import BEAM_OBSERVABLES, GradientOptimization
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.custom_nsga2 import SeededNSGA2Generator

OBJECTIVES = {name: "MINIMIZE" for name in BEAM_OBSERVABLES} # TODO: mu_r = sqrt(mu_x^2 + mu_y^2)

class LatgenXoptGeneticAlgorithm:
    def __init__(
        self,
        epochs: int,
        genome_config: LatgenGenomeConfig,
        optimizer: GradientOptimization,
        crossover: CrossoverOperator,
        mutation: MutationOperator,
        output_dir: str | os.PathLike | None=None,
        objectives: dict[str, str] = OBJECTIVES,
        population_size: int = 50,
    ):
        """
        Parameters
        -----
        epochs: int
            Number of epochs to run GA (i.e. number of generations to consider)
        genome_config: LatgenGenomeConfig
            configuration settings for each genome individual
        optimizer: GradientOptimization
            tony's optimizer class for inner optimization layer
        crossover: CrossoverOpertaor
            Xopt GA crossover object
        mutation: MutationOperator
            Xopt GA mutation object
        output_dir: str | os.PathLike, optional
            (Xopt) Directory to save algorithm state and population history. The path actually
            written to, after expansion and collision avoidance, is `output_dir_resolved`.
        objectives: dict[str, str] = OBJECTIVES
            currently only supports BEAM_OBSERVABLES from optim.gradient
        population_size: int = 50
            population size of each generation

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

        self.xopt: Optional[Xopt] = None


    @staticmethod
    def evaluate_genome(
        inputs: dict,
        genome_config: LatgenGenomeConfig,
        beam: ParticleBeam,
        optimizer: GradientOptimization,
    ) -> dict:
        genome: Sequence[float] = [float(int(inputs[f"gene_{i}"])) for i in range(genome_config.genome_length)]
        lattice = genome_config.to_randomized_lattice(genome)

        # compute objective values
        optim_lattice, _, ele_val_history = optimizer.optimize(lattice, beam)

        # TODO: retrieve obj. values from optimizer instead of running beam again
        with torch.no_grad():
            optim_beam = optim_lattice.track(beam)

        # NOTE: absolute value to MINIMIZE to zero
        vocs_objectives = {
            name: float(abs(getattr(optim_beam, name)))
            for name in BEAM_OBSERVABLES
        }

        # NOTE: passing additional metadata (this won't get processed by Xopt, but will get saved)
        final_settings = {
            ele: {param: val_history[-1] for param, val_history in params.items()}
            for ele, params in ele_val_history.items()
        }

        return vocs_objectives | final_settings


    @property
    def xopt_vocs(self) -> VOCS:
        return VOCS(
            variables=self.genome_config.xopt_variables, 
            objectives=self.objectives,
            )


    @property
    def xopt_evaluator(self) -> Evaluator:
        """ max_workers: Number of candidates to evaluate per xopt.step()
                For GA, we want this to be the population size.
        """
        return Evaluator(
            function=self.evaluate_genome, 
            function_kwargs={
                "genome_config": self.genome_config,
                "beam": self.genome_config.input_beam,
                "optimizer": self.optimizer,
            },
            max_workers=self.pop_size,
            )


    def run_ga(
            self,
            checkpoint_freq: int = 1,
            checkpoint_file: str | None=None,
            deduplicate_output: bool = False,
        ) -> Xopt:
        """
        checkpoint_freq : int, default=1
            (Xopt) Frequency (in generations) at which to save checkpoints.
        checkpoint_file : str, optional
            (Xopt) Path to checkpoint file to load from. If provided, the generator will be initialized
            from the checkpoint state. 
        deduplicate_output : bool, default=False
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
        )

        self.xopt = Xopt(
            vocs=self.xopt_vocs,
            generator=generator, 
            evaluator=self.xopt_evaluator
        )

        for _ in range(self.epochs):
            self.xopt.step()

        return self.xopt


    def get_best_spot_size_candidate(self) -> dict | None:
        if self.xopt is None:
            return None
        
        X = self.xopt
        df = X.data

        spot_size = np.sqrt(df["sigma_x"]**2 + df["sigma_y"]**2)
        best_idx = spot_size.idxmin()
        best_row = df.loc[best_idx]

        # reconstruct genome TODO: unpack final settings and cast it to the lattice elements
        best_genome = [float(int(best_row[var])) for var in X.vocs.variable_names]
        best_lattice = self.genome_config.to_randomized_lattice(best_genome)
        best_settings = [best_row[name] for name in best_lattice.element_names]
        best_spot_size = np.sqrt( best_row["sigma_x"]**2 + best_row["sigma_y"]**2 )
        centroid = np.sqrt( best_row["mu_x"]**2 + best_row["mu_y"]**2 )

        return {
            "spot_size":best_spot_size, "centroid": centroid, 
            "lattice_rand":best_lattice, "settings": best_settings
            }


    def get_best_centroid_candidate(self) -> dict | None:
        if self.xopt is None:
            return None
        
        X = self.xopt
        df = X.data

        centroid = np.sqrt(df["mu_x"]**2 + df["mu_y"]**2)
        best_idx = centroid.idxmin()
        best_row = df.loc[best_idx]

        # reconstruct genome TODO: unpack final settings and cast it to the lattice elements
        best_genome = [float(int(best_row[var])) for var in X.vocs.variable_names]
        best_lattice = self.genome_config.to_randomized_lattice(best_genome)
        best_settings = [best_row[name] for name in best_lattice.element_names]
        best_centroid = np.sqrt( best_row["mu_x"]**2 + best_row["mu_y"]**2 )
        spot_size = np.sqrt( best_row["sigma_x"]**2 + best_row["sigma_y"]**2 )

        return {
            "spot_size":spot_size, "centroid": best_centroid, 
            "lattice_rand":best_lattice, "settings": best_settings
            }


    def get_pareto_front_of_final_population(self):
        # TODO: verify that this works; this is a skeleton function generated by AI
        if self.xopt is None:
            return None

        pareto_front_df = self.xopt.generator.population
        best_genomes = []
        for _, row in pareto_front_df.iterrows():
            genome = [float(int(row[var])) for var in self.xopt.vocs.variable_names]
            best_genomes.append(genome)

        return pareto_front_df[self.xopt.vocs.objective_names]



    
