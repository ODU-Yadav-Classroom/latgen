"""Tests for latgen.ga.lattice"""

import cheetah
import pytest

from latgen.ga.genes import Element
from latgen.ga.lattice import convert_genome_to_lattice, FIXED_QUAD_LENGTH


MAX_LATTICE_LENGTH = 10.0
GAMMA = 10.0


def test_gene_not_supported_error():
    genome = [0.0]
    with pytest.raises(ValueError,match=f"Gene ID {genome[0]} is not supported."):
        convert_genome_to_lattice(genome, MAX_LATTICE_LENGTH, GAMMA)


def test_convert_genome_to_lattice():
    genome = [Element.D, Element.B, Element.Q]
    lattice, _ = convert_genome_to_lattice(genome, MAX_LATTICE_LENGTH, GAMMA)

    assert lattice.element_names == ['ele_0_Drift', 'ele_1_Dipole', 'ele_2_Quad']
    assert type(lattice.elements[0]) == cheetah.Drift
    assert type(lattice.elements[1]) == cheetah.Dipole
    assert type(lattice.elements[2]) == cheetah.Quadrupole


def test_fixed_length_fits_lattice_length():
    genome = [Element.Q]
    bad_lattice_length = FIXED_QUAD_LENGTH * 0.1

    with pytest.raises(ValueError, 
            match=f"Genome requires {FIXED_QUAD_LENGTH:.3f} m of fixed-length "
                f"elements, but max_lattice_length is "
                f"{bad_lattice_length:.3f} m."
        ):
        convert_genome_to_lattice(genome, bad_lattice_length, GAMMA)

