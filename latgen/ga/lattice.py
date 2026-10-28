""" convert_genome_to_lattice()
        convert a genome (list of gene IDs) into a cheetah lattice 

Dev notes:
    - All elements are given random initial values via _random_{element-name}()
    - Currently only supports Quad, Dipole, Corrector, Drift elements. 
    - Drifts are not genes: every element is followed by its own drift (see lattice_genes()).
    - nn.Parameter = quad.k1, dipole.angle, corrector.horizontal_angle/vertical_angle, drift.length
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
FIXED_CORRECTOR_LENGTH = 0.05 # m

# TODO: make these a constraint in LatgenGenomeConfig
MAX_MAGNET_GRAD = 50 # T/m, realistically the strongest magnet out there
MAX_DIPOLE_BEND = 0.35 # rad ~ 20 degrees
MAX_CORRECTOR_KICK = 5e-3 # rad per plane, ie: 5e-4 T m integrated field at 30 MeV

MIN_DRIFT_LENGTH = 0.1 # m, room between magnets (flanges, diagnostics)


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


def _randomize_quadrupole(ele: cheetah.Quadrupole, rng: np.random.Generator):
    if not "max_k1" in ele.metadata:
        raise ValueError("Key 'max_k1' is required in quadrupole metadata.")
    
    # signed: focusing in x (k1 > 0) or in y (k1 < 0)
    max_k1 = ele.metadata["max_k1"]
    rand_k1 = rng.uniform(low=-max_k1, high=max_k1)
    ele.k1 = nn.Parameter(torch.tensor(rand_k1))

    return ele


def _randomize_dipole(ele: cheetah.Dipole, rng: np.random.Generator):
    if not "max_angle" in ele.metadata:
        raise ValueError("Key 'max_angle' is required in dipole metadata.")
    max_angle = ele.metadata["max_angle"]
    
    rand_angle = rng.uniform(low=-max_angle, high=max_angle)
    ele.angle = nn.Parameter(torch.tensor(rand_angle))

    return ele


def _randomize_corrector(ele: cheetah.CombinedCorrector, rng: np.random.Generator):
    if not "max_angle" in ele.metadata:
        raise ValueError("Key 'max_angle' is required in corrector metadata.")
    max_angle = ele.metadata["max_angle"]

    ele.horizontal_angle = nn.Parameter(torch.tensor(rng.uniform(low=-max_angle, high=max_angle)))
    ele.vertical_angle = nn.Parameter(torch.tensor(rng.uniform(low=-max_angle, high=max_angle)))

    return ele


def _fixed_lattice_length(genome: Sequence[float], max_lattice_length: float):
    fixed_length = sum(
        FIXED_QUAD_LENGTH if gene == Element.Q
        else FIXED_DIPOLE_LENGTH if gene == Element.B
        else FIXED_CORRECTOR_LENGTH if gene == Element.C
        else 0.0
        for gene in genome
    )

    if fixed_length > max_lattice_length:
        raise ValueError(
            f"Genome requires {fixed_length:.3f} m of fixed-length "
            f"elements and minimum drifts, but max_lattice_length is "
            f"{max_lattice_length:.3f} m."
        )

    return fixed_length


def lattice_genes(genome: Sequence[float]) -> list[float]:
    """Genome -> gene ID of every lattice element, in order.

    Drifts are not genes: every element is followed by its own (optimized) drift,
    ie: Q-B -> Q-D-B-D. Element i of the lattice is named after position i of this list,
    not of the genome.

    Raises
    ------
    ValueError
        If the genome contains a drift gene.
    """
    genes: list[float] = []
    for gene in genome:
        if gene == Element.D:
            raise ValueError("Drifts are placed automatically after every element; "
                             "a genome must not contain drift genes.")
        genes.extend((gene, Element.D))
    return genes


def _rigidity_electron(gamma: float): 
    # Tesla-meters
    return 0.0017045 * np.sqrt(gamma**2 - 1)


def convert_genome_to_randomized_lattice(
    genome: Sequence[float],
    max_lattice_length: float,
    gamma_ref: float,
    *,
    seed: int | None=None,
    min_drift_length: float = MIN_DRIFT_LENGTH,
) -> tuple[cheetah.Segment, Sequence[float]]:
    """Convert a genome of Q/B/C genes into a Cheetah lattice.

    Dev notes:
        Drift 
         - not part of the genome: one follows every element (see lattice_genes()).
         - lengths are drawn jointly (see _random_drift_lengths()): each is at least
           min_drift_length and together they fit in (maximum lattice length) - (total fixed length).
        Quadrupole 
         - lengths are fixed. 
         - k1 is drawn from [-MAX_MAGNET_GRAD, MAX_MAGNET_GRAD] (both signs)
         - k1 is restricted to MAX_MAGNET_GRAD / reference rigidity
        Dipole 
         - lengts are fixed.
         - k1's are forced to be zero (I don't want to consider combined function dipoles for now).
         - all dipoles are assumed perpendicular to the entrance face for simplicity.
         - fringe effects are ignored and gap is the cheetah default
         - deflection angles are retstricted to MAX_DIPOLE_BEND
        Corrector
         - combined horizontal + vertical steering kick, length is fixed.
         - each plane's kick is drawn from and restricted to +-MAX_CORRECTOR_KICK
    
    Parameters
    ------
    genome: Sequence[float]
        a sequence of gene IDs (currently defined as floats in latgen.ga.genes), excluding drifts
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
        If the fixed-length elements plus the minimum drift lengths cannot fit inside
        max_lattice_length.
    """
    rng = np.random.default_rng(seed)

    # check that the fixed-length elements can fit.
    fixed_length = _fixed_lattice_length(genome, max_lattice_length, min_drift_length)

    genes = lattice_genes(genome)
    n_drifts = genes.count(Element.D)
    drift_budget = max_lattice_length - fixed_length
    if n_drifts * min_drift_length > drift_budget:
        raise ValueError(
            f"Genome requires {fixed_length + n_drifts * min_drift_length:.3f} m of fixed-length "
            f"elements and minimum-length drifts, but max_lattice_length is "
            f"{max_lattice_length:.3f} m."
        )
    drift_lengths = iter(_random_drift_lengths(n_drifts, min_drift_length, drift_budget, rng))

    elements: Sequence[cheetah.Element] = []
    Brho_ref = _rigidity_electron(gamma_ref)

    for i, gene in enumerate(genes):
        # === cheetah drift element ===
        if gene == Element.D:
            
            ele = cheetah.Drift(
                name=f"ele_{i}_Drift",
                length=nn.Parameter(torch.tensor(float(next(drift_lengths)))),
                metadata={"min_length": min_drift_length,}, 
            )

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

        # === cheetah corrector element ===
        elif gene == Element.C:

            ele = cheetah.CombinedCorrector(
                name=f"ele_{i}_Corrector",
                length=torch.tensor(FIXED_CORRECTOR_LENGTH),
                metadata={"max_angle": MAX_CORRECTOR_KICK,},
            )
            _randomize_corrector(ele, rng)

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
         - lengths are clamped to >= metadata["min_length"] (0 if not given).
         - if the total drift length exceeds (max_lattice_length - fixed length),
           every drift's length above its minimum is scaled down proportionally.
         - if it falls short of (min_lattice_length - fixed length), the lengths above the
           minimums are scaled up proportionally (split evenly if they are all zero).
           min_lattice_length == max_lattice_length pins the lattice end point.
         - a lattice without drifts cannot be stretched; it stays short of min_lattice_length
           (LatgenGenomeConfig.xopt_constraints marks it infeasible for the GA).
           Lattices built from a genome always have one drift per element.
        Quadrupole
         - |k1| <= metadata["max_k1"] (sign is free so the optimizer can pick focusing/defocusing)
        Dipole
         - |angle| <= metadata["max_angle"]
        Corrector
         - |horizontal_angle|, |vertical_angle| <= metadata["max_angle"]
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

        elif isinstance(ele, cheetah.CombinedCorrector) and "max_angle" in ele.metadata:
            max_angle = ele.metadata["max_angle"]
            ele.horizontal_angle.clamp_(min=-max_angle, max=max_angle)
            ele.vertical_angle.clamp_(min=-max_angle, max=max_angle)

    if not drifts:
        return

    floors = [d.metadata.get("min_length", 0.0) for d in drifts]
    floor = sum(floors)
    # lengths above each drift's minimum: the part that can be rescaled
    drift_budget = max(max_lattice_length - fixed_length - floor, 0.0)
    min_excess = min(max(min_lattice_length - fixed_length - floor, 0.0), drift_budget)
    excess = sum(d.length.item() for d in drifts) - floor

    if excess > drift_budget:
        scale = drift_budget / excess
        for d, lo in zip(drifts, floors):
            d.length.sub_(lo).mul_(scale).add_(lo)

    elif excess < min_excess:
        if excess > 0.0:
            scale = min_excess / excess
            for d, lo in zip(drifts, floors):
                d.length.sub_(lo).mul_(scale).add_(lo)
        else:
            for d, lo in zip(drifts, floors):
                d.length.fill_(lo + min_excess / len(drifts))
