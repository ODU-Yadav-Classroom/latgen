""" convert_genome_to_lattice()
        convert a genome (list of gene IDs) into a cheetah lattice 

Dev notes:
    - All elements are given random initial values via _random_{element-name}()
    - Currently only supports Quad, Dipole, Drift elements. 
    - nn.Parameter = quad.k1, dipole.angle, drift.length
"""

from __future__ import annotations

import ast
import numpy as np
import torch
import torch.nn as nn
import cheetah
from typing import Sequence


from latgen.ga.genes import Element


FIXED_QUAD_LENGTH = 0.05    # m
FIXED_DIPOLE_LENGTH = 0.0010  # m
FIXED_DIPOLE_K1 = 0.0 # 1/m^2

# TODO: make these a constraint in LatgenGenomeConfig
MAX_MAGNET_GRAD = 50 # T/m, realistically the strongest magnet out there
MAX_DIPOLE_BEND = 0.35 # rad ~ 20 degrees


def _randomize_drift(ele: cheetah.Drift, rng: np.random.Generator):
    if not "max_length" in ele.metadata:
        raise ValueError("Key 'max_length' is required in drift metadata.")

    rand_length = rng.uniform(low=ele.metadata.get("min_length", 0.0), high=ele.metadata["max_length"])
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


def _fixed_lattice_length(genome: Sequence[float], max_lattice_length: float, min_drift_length: float = 0.0):
    # minimum drift lengths are reserved like fixed-length elements
    fixed_length = sum(
        FIXED_QUAD_LENGTH if gene == Element.Q
        else FIXED_DIPOLE_LENGTH if gene == Element.B
        else min_drift_length
        for gene in genome
    )

    if fixed_length > max_lattice_length:
        raise ValueError(
            f"Genome requires {fixed_length:.3f} m of fixed-length "
            f"elements and minimum drifts, but max_lattice_length is "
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
    min_drift_length: float = 0.0,
) -> tuple[cheetah.Segment, Sequence[float]]:
    """Convert a genome of D/Q/B genes into a Cheetah lattice.

    Dev notes:
        Drift
         - lengths are randomized but constrained to (maximum lattice length) - (total fixed length).
         - every drift is at least min_drift_length (room for flanges, bellows, diagnostics);
           that length is reserved up front for each drift.
         - when maximum lattice length is reached, drifts that come after will have min_drift_length.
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
    min_drift_length: float
        minimum length of every drift (m)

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
    fixed_length = _fixed_lattice_length(genome, max_lattice_length, min_drift_length)

    # remaining length available to the current/future drift element (beyond their minimum)
    remaining_fixed_length = max_lattice_length - fixed_length

    elements: Sequence[cheetah.Element] = []
    Brho_ref = _rigidity_electron(gamma_ref)

    for i, gene in enumerate(genome):
        # === cheetah drift element ===
        if gene == Element.D:
            
            ele = cheetah.Drift(
                name=f"ele_{i}_Drift",
                length=torch.tensor(0.0),
                metadata={"max_length": min_drift_length + remaining_fixed_length,
                          "min_length": min_drift_length,},
            )
            _randomize_drift(ele, rng)

            remaining_fixed_length -= ele.length.item() - min_drift_length

        # === cheetah quad element ===
        elif gene == Element.Q:

            ele = cheetah.Quadrupole(
                name=f"ele_{i}_Quad",
                length=torch.tensor(FIXED_QUAD_LENGTH),
                metadata={"max_k1": MAX_MAGNET_GRAD,}, 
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


@torch.no_grad()
def apply_element_settings(lattice: cheetah.Segment, settings: dict) -> cheetah.Segment:
    """Write saved parameter values onto a lattice (in place).

    settings: {element name: {param name: value}}, as stored per element column by
        LatgenXoptGeneticAlgorithm.evaluate_genome. Values may be dicts or their string
        form (what comes back from Xopt's data.csv). Missing/NaN entries are skipped.
    """
    for ele in lattice.elements:
        params = settings.get(ele.name)
        if isinstance(params, str):
            params = ast.literal_eval(params)
        if not isinstance(params, dict):
            continue

        for param_name, value in params.items():
            getattr(ele, param_name).fill_(float(value))

    return lattice


@torch.no_grad()
def project_to_constraints(
    lattice: cheetah.Segment,
    max_lattice_length: float,
    min_lattice_length: float = 0.0,
) -> None:
    """Clamp a lattice's optimizable parameters back into their physical bounds (in place).

    Meant to be called after every gradient step so the inner optimizer
    cannot leave the space that convert_genome_to_randomized_lattice() samples from.

    Dev notes:
        Drift
         - lengths are clamped to >= metadata["min_length"] (0 if absent).
         - if the total drift length exceeds (max_lattice_length - fixed length),
           all drifts are scaled down proportionally.
         - if it falls short of (min_lattice_length - fixed length), all drifts are scaled
           up proportionally (split evenly if they are all at their minimum).
         - scaling only acts on the length above each drift's minimum.
           min_lattice_length == max_lattice_length pins the lattice end point.
         - a genome without drifts cannot be stretched; it stays short of min_lattice_length
           (LatgenGenomeConfig.xopt_constraints marks it infeasible for the GA).
        Quadrupole
         - |k1| <= metadata["max_k1"] (sign is free so the optimizer can pick focusing/defocusing)
        Dipole
         - |angle| <= metadata["max_angle"]
    """
    drifts = []
    fixed_length = 0.0

    for ele in lattice.elements:
        if isinstance(ele, cheetah.Drift):
            ele.length.clamp_(min=ele.metadata.get("min_length", 0.0))
            drifts.append(ele)
            continue

        fixed_length += ele.length.item()

        if isinstance(ele, cheetah.Quadrupole) and "max_k1" in ele.metadata:
            max_k1 = ele.metadata["max_k1"]
            ele.k1.clamp_(min=-max_k1, max=max_k1)

        elif isinstance(ele, cheetah.Dipole) and "max_angle" in ele.metadata:
            max_angle = ele.metadata["max_angle"]
            ele.angle.clamp_(min=-max_angle, max=max_angle)

    # the minimum drift lengths are reserved like fixed lengths; only the excess is scaled
    min_lengths = [d.metadata.get("min_length", 0.0) for d in drifts]
    fixed_length += sum(min_lengths)

    drift_budget = max(max_lattice_length - fixed_length, 0.0)
    min_drift = min(max(min_lattice_length - fixed_length, 0.0), drift_budget)
    total_drift = sum(d.length.item() - m for d, m in zip(drifts, min_lengths))

    if not drifts:
        return

    if total_drift > drift_budget:
        scale = drift_budget / total_drift
        for d, m in zip(drifts, min_lengths):
            d.length.sub_(m).mul_(scale).add_(m)

    elif total_drift < min_drift:
        if total_drift > 0.0:
            scale = min_drift / total_drift
            for d, m in zip(drifts, min_lengths):
                d.length.sub_(m).mul_(scale).add_(m)
        else:
            for d, m in zip(drifts, min_lengths):
                d.length.fill_(m + min_drift / len(drifts))
