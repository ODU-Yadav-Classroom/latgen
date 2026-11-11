from __future__ import annotations

from enum import Enum


class Gene(Enum):
    """Lattice element held by one genome (see latgen.ga.moo.lattice.build_lattice).
    Drifts are not genes: one follows every element automatically.
    """
    Q = "Quadrupole"
    B = "Dipole"
    C = "Corrector" # combined horizontal + vertical
