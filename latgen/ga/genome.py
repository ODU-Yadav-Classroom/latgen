from __future__ import annotations

import numpy as np
from typing import Sequence, Any

DEFAULT_SEED = 42

def random_genome(
    genome_length: int,
    allowed_genes: Sequence[Any],
    rng: np.random.Generator,
) -> Sequence[Any]:
    if genome_length <= 0:
        raise ValueError("Genome length must be at least 1.")

    genome: Sequence[Any] = []

    for i in range(genome_length):
        rand_idx = rng.integers(0, len(allowed_genes)) # int64
        gene = allowed_genes[int(rand_idx)]
        genome.append(gene)

    return genome


def create_initial_population(
    pop_size: int,
    genome_length: int,
    allowed_genes: Sequence[Any],
    *,
    seed: int = DEFAULT_SEED,
) -> Sequence[Sequence[Any]]:
    rng = np.random.default_rng(seed)
    return [random_genome(genome_length, allowed_genes, rng) for _ in range(pop_size)]