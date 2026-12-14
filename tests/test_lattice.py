"""Tests for latgen.ga.lattice"""

import cheetah
import pytest

from latgen.ga.genes import Element
from latgen.ga.lattice import FIXED_QUAD_LENGTH, convert_genome_to_randomized_lattice

MAX_LATTICE_LENGTH = 10.0
GAMMA = 10.0


def test_gene_not_supported_error():
    genome = [0.0]
    with pytest.raises(ValueError, match=f"Gene ID {genome[0]} is not supported."):
        convert_genome_to_randomized_lattice(genome, MAX_LATTICE_LENGTH, GAMMA)


def test_drift_gene_rejected():
    with pytest.raises(ValueError, match="a genome must not contain drift genes"):
        convert_genome_to_randomized_lattice([Element.D], MAX_LATTICE_LENGTH, GAMMA)


def test_convert_genome_to_randomized_lattice():
    genome = [Element.B, Element.Q]
    lattice, _ = convert_genome_to_randomized_lattice(genome, MAX_LATTICE_LENGTH, GAMMA, seed=0)

    # a drift follows every element
    assert lattice.element_names == ["ele_0_Dipole", "ele_1_Drift", "ele_2_Quad", "ele_3_Drift"]
    assert type(lattice.elements[0]) is cheetah.Dipole
    assert type(lattice.elements[1]) is cheetah.Drift
    assert type(lattice.elements[2]) is cheetah.Quadrupole
    assert type(lattice.elements[3]) is cheetah.Drift


def test_fixed_length_fits_lattice_length():
    genome = [Element.Q]
    bad_lattice_length = FIXED_QUAD_LENGTH * 0.1

    with pytest.raises(
        ValueError,
        match=f"Genome requires {FIXED_QUAD_LENGTH:.3f} m of fixed-length "
        f"elements and minimum drifts, but max_lattice_length is "
        f"{bad_lattice_length:.3f} m.",
    ):
        convert_genome_to_randomized_lattice(genome, bad_lattice_length, GAMMA)
