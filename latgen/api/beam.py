"""Build and describe the input beam

Attributes:
    load_beam:  distgen input (YAML path or dict) to cheetah ParticleBeam
    describe_beam:  short, readable summary of a beam for an agent or reporting
"""

from __future__ import annotations

import os

import cheetah  # type: ignore
import torch
from distgen import Generator  # type: ignore


def load_beam(distgen_input: str | os.PathLike | dict) -> cheetah.ParticleBeam:
    """Run distgen and convert its particles into a cheetah ParticleBeam

    Args:
        distgen_input: path to a distgen YAML file or the same settings as a dict
    """
    if isinstance(distgen_input, os.PathLike):
        distgen_input = str(distgen_input)

    gen = Generator(distgen_input, verbose=0)
    gen.run()
    particles = gen.particles

    return cheetah.ParticleBeam.from_openpmd_particlegroup(
        particles,
        energy=torch.tensor(particles["mean_energy"], dtype=torch.float32),
        dtype=torch.float32,
    )


def describe_beam(beam: cheetah.ParticleBeam) -> dict[str, float]:
    """Energy, size, offset and emittance of a beam, in readable units"""
    return {
        "energy_MeV": beam.energy.item() / 1e6,
        "num_particles": int(beam.num_particles),
        "total_charge_pC": beam.total_charge.item() * 1e12,
        "sigma_x_mm": beam.sigma_x.item() * 1e3,
        "sigma_y_mm": beam.sigma_y.item() * 1e3,
        "mu_x_mm": beam.mu_x.item() * 1e3,
        "mu_y_mm": beam.mu_y.item() * 1e3,
        "norm_emittance_x_um": beam.normalized_emittance_x.item() * 1e6,
        "norm_emittance_y_um": beam.normalized_emittance_y.item() * 1e6,
    }
