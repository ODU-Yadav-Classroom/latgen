"""A lattice design run that can be advanced step by step

The GA object is kept alive in memory between steps, so a caller
can look at each StepReport and decide to accept the result or run more generations

Attributes:
    DesignSession: set up a GA for a beam, run it in steps, and export the result
"""

from __future__ import annotations

import json
import os
import time
from typing import Sequence

import cheetah  # type: ignore

from latgen.api.beam import describe_beam
from latgen.api.report import StepReport, build_report
from latgen.ga.analysis import GARun, save_report
from latgen.ga.custom_nsga2 import CategoricalMutation, TwoPointCrossover
from latgen.ga.genes import Element
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.lattice import MIN_DRIFT_LENGTH
from latgen.ga.xopt import SPOT_CENTROID_OBJECTIVES, LatgenXoptGeneticAlgorithm
from latgen.optim.bounded import BoundedOptimization

GENES_BY_LETTER = {"Q": Element.Q, "B": Element.B, "C": Element.C}
LETTERS_BY_GENE = {gene: letter for letter, gene in GENES_BY_LETTER.items()}


class DesignSession:
    """Set up the GA for a beam, run it in steps, and export the best lattice

    Defaults follow dev_notes/check_evaluator/results.md: BoundedOptimization with
    300 L-BFGS iterations and 2 restarts per genome
    """

    def __init__(
        self,
        beam: cheetah.ParticleBeam,
        *,
        genome_length: int,
        max_lattice_length: float,
        allowed_elements: Sequence[str] = ("Q", "C"),
        min_lattice_length: float = 0.0,
        min_drift_length: float = MIN_DRIFT_LENGTH,
        max_beam_size: float | None = None,
        population_size: int = 20,
        restarts: int = 2,
        iterations: int = 300,
        mutation_probability: float | None = None,
        max_generations: int = 50,
        output_dir: str | os.PathLike | None = None,
    ):
        """
        Args:
            beam: input beam tracked through every lattice
            genome_length: number of magnets (each is followed by a drift)
            max_lattice_length: maximum total lattice length (m)
            allowed_elements: element letters a lattice may use, from "Q", "B", "C"
            min_lattice_length, min_drift_length, max_beam_size: see LatgenGenomeConfig
            population_size: GA population size
            restarts: starting points optimized per genome (see LatgenXoptGeneticAlgorithm)
            iterations: L-BFGS iterations per starting point
            mutation_probability: per-gene mutation probability, None for 1 / genome_length
            max_generations: budget, the total number of generations run() may run
            output_dir: Xopt output directory (checkpoints, data.csv), None to keep it in memory
        """
        unknown = set(allowed_elements) - set(GENES_BY_LETTER)
        if unknown:
            raise ValueError(f"Unknown element letters {sorted(unknown)}, use {list(GENES_BY_LETTER)}.")

        self.beam = beam
        self.max_generations = max_generations
        self.generations_run = 0

        # Xopt's deduplication asks for unseen genomes until it gets enough, forever if there
        # are none left. Only use it when the budget can never need more genomes than exist.
        n_genomes = len(allowed_elements) ** genome_length
        self.deduplicate = n_genomes >= population_size * max_generations

        self.genome_config = LatgenGenomeConfig(
            genome_length=genome_length,
            allowed_genes=[GENES_BY_LETTER[letter] for letter in allowed_elements],
            max_lattice_length=max_lattice_length,
            min_lattice_length=min_lattice_length,
            min_drift_length=min_drift_length,
            max_beam_size=max_beam_size,
            input_beam=beam,
        )
        self.ga = LatgenXoptGeneticAlgorithm(
            epochs=0,  # set by the first run()
            genome_config=self.genome_config,
            optimizer=BoundedOptimization(iterations=iterations),
            crossover=TwoPointCrossover(),
            mutation=CategoricalMutation(
                pm=mutation_probability, allowed_genes=self.genome_config.allowed_genes
            ),
            output_dir=output_dir,
            objectives=SPOT_CENTROID_OBJECTIVES,
            population_size=population_size,
            restarts=restarts,
        )

    @property
    def generations_left(self) -> int:
        return self.max_generations - self.generations_run

    def run(self, n_generations: int) -> StepReport:
        """Run up to n_generations more generations (capped by the budget) and report"""
        n_generations = min(n_generations, self.generations_left)
        start = time.perf_counter()

        if n_generations > 0:
            if self.ga.xopt is None:
                # first step: builds the generator and Xopt, then runs the first generations
                self.ga.epochs = n_generations
                checkpoint_freq = 1 if self.ga.output_dir is not None else -1
                self.ga.run_ga(
                    checkpoint_freq=checkpoint_freq, deduplicate_output=self.deduplicate
                )
            else:
                for _ in range(n_generations):
                    self.ga.xopt.step()
            self.generations_run += n_generations

        if self.ga.xopt is None:
            raise RuntimeError("No generations have run (max_generations is 0).")
        return build_report(self.ga.xopt, self.generations_left, time.perf_counter() - start)

    def candidate(self, candidate_idx: int | None = None) -> dict | None:
        """A candidate (see LatgenXoptGeneticAlgorithm.candidate_from_row) by its
        xopt_candidate_idx, or the feasible one with the smallest spot size if None"""
        if self.ga.xopt is None:
            return None

        run = GARun.from_xopt(self.ga.xopt)
        if candidate_idx is None:
            # GARun's feasibility check (LatgenXoptGeneticAlgorithm.get_best_spot_size_candidate
            # uses VOCS.feasibility_data, which xopt 3 removed)
            valid = run.valid_data
            if valid.empty:
                return None
            return self.ga.candidate_from_row(valid.loc[valid["spot_size"].idxmin()])

        rows = run.data[run.data["xopt_candidate_idx"] == candidate_idx]
        if rows.empty:
            raise ValueError(f"No candidate with xopt_candidate_idx={candidate_idx}.")
        return self.ga.candidate_from_row(rows.iloc[0])

    def export(self, out_dir: str | os.PathLike, candidate_idx: int | None = None) -> dict[str, str]:
        """Write a candidate's lattice, a summary, and the run's plots

        Returns the paths of the written files
        """
        candidate = self.candidate(candidate_idx)
        if candidate is None:
            raise RuntimeError("Nothing to export: no feasible candidate yet.")

        os.makedirs(out_dir, exist_ok=True)
        lattice_path = os.path.join(out_dir, "lattice.json")
        summary_path = os.path.join(out_dir, "summary.json")
        report_dir = os.path.join(out_dir, "report")

        candidate["lattice"].to_lattice_json(lattice_path, title="latgen lattice")

        summary = {
            "genome": "-".join(LETTERS_BY_GENE[gene] for gene in candidate["genome"]),
            "spot_size_m": candidate["spot_size"],
            "centroid_m": candidate["centroid"],
            "lattice_length_m": candidate["lattice"].length.item(),
            "generations_run": self.generations_run,
            "input_beam": describe_beam(self.beam),
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        assert self.ga.xopt is not None  # candidate() returned one
        save_report(
            GARun.from_xopt(self.ga.xopt), report_dir, genome_config=self.genome_config, beam=self.beam
        )

        return {"lattice": lattice_path, "summary": summary_path, "report": report_dir}
