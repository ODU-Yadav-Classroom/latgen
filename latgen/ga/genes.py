
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Element:
    D: float = 1.0 # drift ID
    Q: float = 2.0 # quadrupole ID
    B: float = 3.0 # dipole ID
    C: float = 4.0 # corrector ID (combined horizontal + vertical)
