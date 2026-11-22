"""
- chirped_beam: distgen input (templates/distgen30MeV_chirped.yaml)
"""
from __future__ import annotations

import cheetah
import torch

from distgen import Generator

def chirped_beam(distgen_input: str) -> cheetah.ParticleBeam:
    gen = Generator(distgen_input)
    gen.run()
    pg = gen.particles
    pg.drift_to_z() # needed for cheetah to recognize chirp
    return cheetah.ParticleBeam.from_openpmd_particlegroup(
        pg, energy=torch.tensor(pg["mean_energy"], dtype=torch.float64), dtype=torch.float64,
    )