from __future__ import annotations

import numpy as np
from typing import Sequence, Any
from cheetah import ParticleBeam, Segment
from pydantic import model_validator

from latgen.ga.lattice import convert_genome_to_randomized_lattice

M_E_EV = 0.51099895e6 # mass of electron (eV)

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
        to_lattice: 
            takes a genome and converts it into a cheetah lattice with random initial values
    """
    def __init__(
        self,
        genome_length: int,
        allowed_genes: Sequence[float],
        max_lattice_length: float,
        input_beam: ParticleBeam,
    ):
        """Constructor for GradientOptimization
        
        Args:
            epochs: Number of epochs to run
            lr: Learning rate for the Adam optimizer
            device: Torch device to run computation on
        """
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
        # TODO: verify that the boundaries are inclusive.
        min_gene_id = min(self.allowed_genes)
        max_gene_id = max(self.allowed_genes) + 1.0 # added buffer to account for contniuous samplers
        return {
            f"gene_{i}": [min_gene_id, max_gene_id] for i in range(self.genome_length)
            }
    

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
        lattice, _ = convert_genome_to_randomized_lattice(genome, self.max_lattice_length, self.gamma_ref, seed=seed)
        return lattice
