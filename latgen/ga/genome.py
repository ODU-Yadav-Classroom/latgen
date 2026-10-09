from __future__ import annotations

import numpy as np
from typing import Sequence, Any
from cheetah import ParticleBeam, Segment
from pydantic import model_validator

from latgen.ga.lattice import convert_genome_to_lattice

M_E_EV = 0.51099895e6 # mass of electron (eV)

class LatgenGenomeConfig:
    def __init__(
        self,
        genome_length: int,
        allowed_genes: Sequence[float],
        max_lattice_length: float,
        input_beam: ParticleBeam,
    ):
        self.genome_length = genome_length
        self.allowed_genes = allowed_genes
        self.max_lattice_length = max_lattice_length
        self.input_beam = input_beam

        # TODO: verify ParticleBeam.energy is not kinetic energy
        self.gamma_ref = input_beam.energy.item() / M_E_EV

    @model_validator(mode='after')
    def validate_genome_settings(self):
        if self.genome_length <= 0:
            raise ValueError("Genome length must be at least 1.")

        return self

    @property
    def xopt_variables(self) -> dict[str, list]:
        return {
            f"ID_{i}": [min(self.allowed_genes), max(self.allowed_genes)] for i in range(self.genome_length)
            }

    def random_genome(self, rng:np.random.Generator) -> Sequence[float]:
        genome: Sequence[Any] = []
    
        for _ in range(self.genome_length):
            rand_idx = rng.integers(0, len(self.allowed_genes)) # int64
            gene = self.allowed_genes[int(rand_idx)]
            genome.append(gene)
    
        return genome

    def create_random_population(
        self,
        pop_size: int,
        *,
        seed: int | None=None,
    ) -> Sequence[Sequence[Any]]:
        rng = np.random.default_rng(seed)
        return [self.random_genome(rng) for _ in range(pop_size)]

    def to_lattice(self, genome: Sequence[float], seed: int | None=None) -> tuple[Segment, Sequence[float]]:
        return convert_genome_to_lattice(genome, self.max_lattice_length, self.gamma_ref, seed=seed)
