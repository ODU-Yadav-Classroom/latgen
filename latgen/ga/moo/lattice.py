"""Genome -> cheetah lattice with random initial element values.

Checks
-------
 - Lattices are float64 (in float32, focusing a beam by orders of magnitude leaves rounding error).
 - Element constraints are stored as element metadata, where BoundedOptimization reads them.
    Current constraints: quadrupole "max_k1", dipole / corrector "max_angle", drift "min_length"
 - Magnet limits are physical (T/m, T, T m) and are converted to optics strengths with the beam rigidity Brho, 
    so they hold at any beam energy. k1 = G / Brho,  dipole angle = B L / Brho,  corrector kick = (B L) / Brho
"""
from __future__ import annotations

from typing import Sequence

import cheetah
import numpy as np
import torch
import torch.nn as nn

from latgen.ga.moo.genes import Gene
from latgen.ga.moo.consts import (
    MIN_DRIFT_LENGTH,
    ELEMENT_LENGTH,
    MAX_QUAD_GRADIENT,
    MAX_DIPOLE_FIELD,
    MAX_CORRECTOR_FIELD_INTEGRAL,
)


def _random_drift_lengths(
    n_drifts: int, min_length: float, drift_budget: float, rng: np.random.Generator
) -> np.ndarray:
    """Draw all drift lengths of a lattice jointly.

    The total drift length is uniform in [n_drifts * min_length, drift_budget], and the part
    above the minimums is split by a flat Dirichlet, so no drift position is favoured
    (drawing each drift from the remaining budget gives the first drift ~half of it).
    """
    floor = n_drifts * min_length
    total = rng.uniform(low=floor, high=drift_budget)
    return min_length + rng.dirichlet(np.ones(n_drifts)) * (total - floor)


def _random_parameter(rng: np.random.Generator, bound: float) -> nn.Parameter:
    return nn.Parameter(torch.tensor(rng.uniform(-bound, bound)))


def _element(gene: Gene, name: str, rng: np.random.Generator, brho: float) -> cheetah.Element:
    length = torch.tensor(ELEMENT_LENGTH[gene])
    if gene is Gene.Q:
        # signed: focusing in x (k1 > 0) or in y (k1 < 0)
        max_k1 = MAX_QUAD_GRADIENT / brho
        return cheetah.Quadrupole(
            length, k1=_random_parameter(rng, max_k1), name=name, metadata={"max_k1": max_k1},
        )
    if gene is Gene.B:
        max_angle = MAX_DIPOLE_FIELD * ELEMENT_LENGTH[gene] / brho
        return cheetah.Dipole(
            length, angle=_random_parameter(rng, max_angle), name=name, metadata={"max_angle": max_angle},
        )
    if gene is Gene.C:
        max_angle = MAX_CORRECTOR_FIELD_INTEGRAL / brho
        return cheetah.CombinedCorrector(
            length,
            horizontal_angle=_random_parameter(rng, max_angle),
            vertical_angle=_random_parameter(rng, max_angle),
            name=name, metadata={"max_angle": max_angle},
        )
    raise ValueError(f"Gene {gene} is not supported.")


def fits(genome: Sequence[Gene], max_lattice_length: float, min_drift_length: float = MIN_DRIFT_LENGTH) -> bool:
    """Do the elements, each followed by a minimum-length drift, fit in max_lattice_length?"""
    return sum(ELEMENT_LENGTH[gene] + min_drift_length for gene in genome) <= max_lattice_length


def build_lattice(
    genome: Sequence[Gene],
    max_lattice_length: float,
    brho: float,
    min_drift_length: float = MIN_DRIFT_LENGTH,
    seed: int | None = None,
) -> cheetah.Segment:
    """Every element is followed by its own drift, ie: Q-C -> Q-D-C-D.

    brho: beam rigidity (T m) that converts the magnet limits to optics strengths.

    Drift lengths are drawn jointly (_random_drift_lengths): each is at
    least min_drift_length, and together they fit in max_lattice_length - (total element length).
    """
    if not fits(genome, max_lattice_length, min_drift_length):
        raise ValueError(f"Genome {[g.name for g in genome]} does not fit in {max_lattice_length} m.")
    drift_budget = max_lattice_length - sum(ELEMENT_LENGTH[gene] for gene in genome)

    rng = np.random.default_rng(seed)
    drift_lengths = _random_drift_lengths(len(genome), min_drift_length, drift_budget, rng)

    elements = []
    for i, (gene, drift_length) in enumerate(zip(genome, drift_lengths)):
        elements.append(_element(gene, f"ele_{2 * i}_{gene.value}", rng, brho))
        elements.append(cheetah.Drift(
            nn.Parameter(torch.tensor(float(drift_length))),
            name=f"ele_{2 * i + 1}_Drift", metadata={"min_length": min_drift_length},
        ))
    return cheetah.Segment(elements).to(torch.float64)
