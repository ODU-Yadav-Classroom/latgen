"""Tests for latgen.ga.genome.LatgenGenomeConfig"""

import pytest
import numpy as np
from latgen.ga.genes import Element
from latgen.ga.genome import LatgenGenomeConfig


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def genome_config(beam) -> LatgenGenomeConfig:
    return LatgenGenomeConfig(
        genome_length=5,
        allowed_genes=[Element.D, Element.B, Element.Q],
        max_lattice_length=10.0,
        input_beam=beam,
    )


class TestCreateRandomGenome:
    def test_random_genome_length_and_types(self, genome_config, rng):
        allowed_genes = [0.1, 0.5, 0.9, 1.2]
        length = 10

        genome_config.genome_length = length
        genome_config.allowed_genes = allowed_genes

        genome = genome_config.random_genome(rng)

        assert len(genome) == length
        assert all(gene in allowed_genes for gene in genome)

class TestCreateRandomPopulation:
    def test_population_size(self, genome_config):
        gm_length = genome_config.genome_length
        pop_size = 5
        pop = genome_config.create_random_population(pop_size=pop_size)
        
        assert len(pop) == pop_size
        assert all(len(genome) == gm_length for genome in pop)

    def test_seed_reproducibility(self, genome_config):
        """same seed produces identical populations."""
    
        pop1 = genome_config.create_random_population(pop_size=4, seed=42)
        pop2 = genome_config.create_random_population(pop_size=4, seed=42)
        pop3 = genome_config.create_random_population(pop_size=4, seed=43)

        assert pop1 == pop2
        assert pop1 != pop3

