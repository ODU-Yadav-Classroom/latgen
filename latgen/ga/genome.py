from __future__ import annotations

import functools
import numpy as np
from typing import Callable, Sequence, Any
from cheetah import ParticleBeam, Segment
from pydantic import model_validator

from latgen.ga.lattice import convert_genome_to_randomized_lattice, project_to_constraints

M_E_EV = 0.51099895e6 # mass of electron (eV)
LENGTH_TOLERANCE = 1e-4 # m, slack on min_lattice_length for float32 rounding

class LatgenGenomeConfig:
    """This is a configuration class 
        for latgen.ga.xopt.LatgenXoptGeneticAlgorithm.
    
    Attributes:
        xopt_variables: 
            returns a variable dictionary compatible with Xopt's GA
        random_genome: 
            generates a random genome for GA
        random_population: 
            generates a random population of genomes for GA
        to_randomized_lattice:
            takes a genome and converts it into a cheetah lattice with random initial values
        decode_genome:
            maps Xopt's continuous variables back onto allowed gene IDs
        constraint_projection:
            in-place function that clamps an optimized lattice back into its bounds
    """
    def __init__(
        self,
        genome_length: int,
        allowed_genes: Sequence[float],
        max_lattice_length: float,
        input_beam: ParticleBeam,
        lattice_seed: int | None = 0,
        min_lattice_length: float = 0.0,
        min_drift_length: float = 0.0,
    ):
        """Constructor for LatgenGenomeConfig

        Args:
            genome_length: Number of genes (elements) per genome
            allowed_genes: Gene IDs that may appear in a genome (see latgen.ga.genes)
            max_lattice_length: Maximum total lattice length (m)
            input_beam: Beam tracked through every lattice
            lattice_seed: Base seed for initial element values. The same genome always
                starts from the same initial values, so its fitness is not noise.
                None gives a fresh random start on every evaluation.
            min_lattice_length: Minimum total lattice length (m). Drifts are stretched to
                reach it; genomes that cannot (too few drifts) are infeasible for the GA.
                Set equal to max_lattice_length to pin the lattice end point.
            min_drift_length: Minimum length of every drift (m), ie: room for flanges,
                bellows and diagnostics between magnets. Kept during optimization.
        """
        if not 0.0 <= min_lattice_length <= max_lattice_length:
            raise ValueError("Need 0 <= min_lattice_length <= max_lattice_length.")

        self.genome_length = genome_length
        self.allowed_genes = allowed_genes
        self.max_lattice_length = max_lattice_length
        self.min_lattice_length = min_lattice_length
        self.min_drift_length = min_drift_length
        self.input_beam = input_beam
        self.lattice_seed = lattice_seed

        # ParticleBeam.energy is the total (not kinetic) energy in eV
        self.gamma_ref = input_beam.energy.item() / M_E_EV


    @model_validator(mode='after')
    def validate_genome_settings(self):
        if self.genome_length <= 0:
            raise ValueError("Genome length must be at least 1.")
        return self
    

    @property
    def variable_names(self) -> list[str]:
        # zero-padded so that Xopt's (lexicographic) variable order matches genome order,
        # ie: gene_09 < gene_10. Otherwise crossover chunks are not contiguous for genome_length > 10.
        width = len(str(self.genome_length - 1))
        return [f"gene_{i:0{width}d}" for i in range(self.genome_length)]


    @property
    def xopt_variables(self) -> dict[str, list]:
        # Xopt bounds are inclusive. Each gene owns the interval within +-0.5 of its ID
        # (see decode_gene), so continuous operators can never produce an undecodable value.
        min_gene_id = min(self.allowed_genes) - 0.5
        max_gene_id = max(self.allowed_genes) + 0.5
        return {name: [min_gene_id, max_gene_id] for name in self.variable_names}


    def decode_gene(self, value: float) -> float:
        """Snap a (possibly continuous) Xopt variable onto the nearest allowed gene ID."""
        genes = np.asarray(self.allowed_genes, dtype=float)
        return float(genes[np.argmin(np.abs(genes - value))])


    def decode_genome(self, inputs: dict) -> list[float]:
        """Xopt inputs (or a data row) -> genome of allowed gene IDs, in genome order."""
        return [self.decode_gene(inputs[name]) for name in self.variable_names]


    def genome_seed(self, genome: Sequence[float]) -> int | None:
        """Deterministic seed for a genome's initial element values."""
        if self.lattice_seed is None:
            return None
        gene_idx = [list(self.allowed_genes).index(gene) for gene in genome]
        return int(np.random.SeedSequence([self.lattice_seed, *gene_idx]).generate_state(1)[0])


    @property
    def xopt_constraints(self) -> dict[str, list]:
        """Xopt constraint on the evaluated `lattice_length` output (empty if no minimum).
        The 0.1 mm slack absorbs float32 rounding from rescaling the drifts."""
        if self.min_lattice_length <= 0.0:
            return {}
        return {"lattice_length": ["GREATER_THAN", self.min_lattice_length - LENGTH_TOLERANCE]}


    @property
    def constraint_projection(self) -> Callable[[Segment], None]:
        # functools.partial (not a lambda) so it pickles into Xopt's process pool
        return functools.partial(
            project_to_constraints,
            max_lattice_length=self.max_lattice_length,
            min_lattice_length=self.min_lattice_length,
        )


    def random_genome(self, rng:np.random.Generator) -> Sequence[float]:
        genome: Sequence[Any] = []
    
        for _ in range(self.genome_length):
            rand_idx = rng.integers(0, len(self.allowed_genes)) # int64
            gene = self.allowed_genes[int(rand_idx)]
            genome.append(gene)
    
        return genome
    

    def random_population(
        self,
        pop_size: int,
        *,
        seed: int | None=None,
    ) -> Sequence[Sequence[Any]]:
        rng = np.random.default_rng(seed)
        return [self.random_genome(rng) for _ in range(pop_size)]
    

    def to_randomized_lattice(self, genome: Sequence[float], seed: int | None=None) -> Segment:
        """seed: overrides the per-genome seed (see genome_seed) when given."""
        if seed is None:
            seed = self.genome_seed(genome)
        lattice, _ = convert_genome_to_randomized_lattice(
            genome, self.max_lattice_length, self.gamma_ref, seed=seed, min_drift_length=self.min_drift_length)
        # start the optimizer inside the length bounds (stretches drifts up to min_lattice_length)
        self.constraint_projection(lattice)
        return lattice
