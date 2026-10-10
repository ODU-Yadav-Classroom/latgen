""" convert_genome_to_lattice()
        convert a genome (list of gene IDs) into a cheetah lattice 

Dev notes:
    - All elements are given random initial values via _random_{element-name}()
    - Currently only supports Quad, Dipole, Drift elements. 
    - nn.Parameter = quad.k1, dipole.angle, drift.length
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import cheetah
from typing import Sequence


from latgen.ga.genes import Element


FIXED_QUAD_LENGTH = 0.05    # m
FIXED_DIPOLE_LENGTH = 0.10  # m
FIXED_DIPOLE_K1 = 0.0 # 1/m^2

# TODO: make these a constraint in LatgenGenomeConfig
MAX_MAGNET_GRAD = 250 # T/m, realistically the strongest magnet out there
MAX_DIPOLE_BEND = 0.35 # rad ~ 20 degrees


def _randomize_drift(ele: cheetah.Drift, rng: np.random.Generator):
    if not "max_length" in ele.metadata:
        raise ValueError("Key 'max_length' is required in drift metadata.")
    
    rand_length = rng.uniform(low=0.0, high=ele.metadata["max_length"])
    ele.length = nn.Parameter(torch.tensor(rand_length))

    return ele


def _randomize_quadrupole(ele: cheetah.Quadrupole, rng: np.random.Generator):
    if not "max_k1" in ele.metadata:
        raise ValueError("Key 'max_k1' is required in quadrupole metadata.")
    
    rand_k1 = rng.uniform(low=0.0, high=ele.metadata["max_k1"])
    ele.k1 = nn.Parameter(torch.tensor(rand_k1))

    return ele


def _randomize_dipole(ele: cheetah.Dipole, rng: np.random.Generator):
    if not "max_angle" in ele.metadata:
        raise ValueError("Key 'max_angle' is required in dipole metadata.")
    max_angle = ele.metadata["max_angle"]
    
    rand_angle = rng.uniform(low=-max_angle, high=max_angle)
    ele.angle = nn.Parameter(torch.tensor(rand_angle))

    return ele


def _fixed_lattice_length(genome: Sequence[float], max_lattice_length: float):
    fixed_length = sum(
        FIXED_QUAD_LENGTH if gene == Element.Q
        else FIXED_DIPOLE_LENGTH if gene == Element.B
        else 0.0
        for gene in genome
    )

    if fixed_length > max_lattice_length:
        raise ValueError(
            f"Genome requires {fixed_length:.3f} m of fixed-length "
            f"elements, but max_lattice_length is "
            f"{max_lattice_length:.3f} m."
        )

    return fixed_length


def _rigidity_electron(gamma: float): 
    # Tesla-meters
    return 0.0017045 * np.sqrt(gamma**2 - 1)


def convert_genome_to_randomized_lattice(
    genome: Sequence[float],
    max_lattice_length: float,
    gamma_ref: float,
    *,
    seed: int | None=None,
) -> tuple[cheetah.Segment, Sequence[float]]:
    """Convert a genome of D/Q/B genes into a Cheetah lattice.

    Dev notes:
        Drift 
         - lengths are randomized but constrained to (maximum lattice length) - (total fixed length).
         - when maximum lattice length is reached, drifts that come after will have zero length.
        Quadrupole 
         - lengths are fixed. 
         - k1 is restricted to MAX_MAGNET_GRAD / reference rigidity
        Dipole 
         - lengts are fixed.
         - k1's are forced to be zero (I don't want to consider combined function dipoles for now).
         - all dipoles are assumed perpendicular to the entrance face for simplicity.
         - fringe effects are ignored and gap is the cheetah default
         - deflection angles are retstricted to MAX_DIPOLE_BEND
    
    Parameters
    ------
    genome: Sequence[float]
        a sequence of gene IDs (currently defined as floats in latgen.ga.genes)
    max_lattice_length: float
        maximum possible lattice length
    gamma_ref: float
        reference gamma for dipole bend

    Returns
    ------
    cheetah.Segment(elements), genome

    Raises
    ------
    ValueError
        If the fixed-length elements alone cannot fit inside
        max_lattice_length.
    """
    rng = np.random.default_rng(seed)

    # check that the fixed-length elements can fit.
    fixed_length = _fixed_lattice_length(genome, max_lattice_length)

    # remaining length available to the current/future drift element
    remaining_fixed_length = max_lattice_length - fixed_length

    elements: Sequence[cheetah.Element] = []
    Brho_ref = _rigidity_electron(gamma_ref)

    for i, gene in enumerate(genome):
        # === cheetah drift element ===
        if gene == Element.D:
            
            ele = cheetah.Drift(
                name=f"ele_{i}_Drift",
                length=torch.tensor(0.0),
                metadata={"max_length": remaining_fixed_length,}, 
            )
            _randomize_drift(ele, rng)

            remaining_fixed_length -= ele.length.item()

        # === cheetah quad element ===
        elif gene == Element.Q:

            ele = cheetah.Quadrupole(
                name=f"ele_{i}_Quad",
                length=torch.tensor(FIXED_QUAD_LENGTH),
                metadata={"max_k1": MAX_MAGNET_GRAD / Brho_ref,}, 
            )
            _randomize_quadrupole(ele, rng)

        # === cheetah dipole element ===
        elif gene == Element.B:

            ele = cheetah.Dipole(
                name=f"ele_{i}_Dipole",
                length=torch.tensor(FIXED_DIPOLE_LENGTH),
                k1=torch.tensor(FIXED_DIPOLE_K1),
                metadata={"max_angle": MAX_DIPOLE_BEND,},
            )

            _randomize_dipole(ele, rng)

        else:
            raise ValueError(f"Gene ID {gene} is not supported.")

        elements.append(ele)

    return cheetah.Segment(elements), genome
