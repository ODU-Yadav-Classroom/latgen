"""Shared fixtures for latgen tests"""

import cheetah  # type: ignore
import pytest
import torch
import torch.nn as nn
from distgen import Generator  # type: ignore

from latgen.ga.genes import Element
from latgen.ga.genome import LatgenGenomeConfig


@pytest.fixture
def genome_config(beam) -> LatgenGenomeConfig:
    return LatgenGenomeConfig(
        genome_length=5,
        allowed_genes=[Element.C, Element.Q],
        max_lattice_length=10.0,
        input_beam=beam,
    )


@pytest.fixture
def lattice() -> cheetah.Segment:
    """Small segment with quadrupoles and correctors designated as parameters

    Metadata holds the bounds BoundedOptimization needs (GradientOptimization ignores them).
    """
    return cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.5), name="d1"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1),
                k1=nn.Parameter(torch.tensor(5.0)),
                name="q1",
                metadata={"max_k1": 10.0},
            ),
            cheetah.Drift(length=torch.tensor(0.5), name="d2"),
            cheetah.HorizontalCorrector(
                length=torch.tensor(0.05),
                angle=nn.Parameter(torch.tensor(0.0)),
                name="hcor1",
                metadata={"max_angle": 5e-3},
            ),
            cheetah.VerticalCorrector(
                length=torch.tensor(0.05),
                angle=nn.Parameter(torch.tensor(0.0)),
                name="vcor1",
                metadata={"max_angle": 5e-3},
            ),
            cheetah.Drift(length=torch.tensor(0.5), name="d3"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1),
                k1=nn.Parameter(torch.tensor(-5.0)),
                name="q2",
                metadata={"max_k1": 10.0},
            ),
            cheetah.Drift(length=torch.tensor(1.0), name="d4"),
        ],
        name="test_lattice",
    )


@pytest.fixture
def beam() -> cheetah.ParticleBeam:
    """Offset, correlated distgen particle beam so there is something to correct

    The beam is elliptical and x-y coupled, converging in x and diverging in y.
    """
    gen = Generator(
        {
            "n_particle": 1_000,
            "random": {"type": "hammersley"},
            "species": "electron",
            "start": {"type": "free"},
            "total_charge": {"value": 10, "units": "pC"},
            "x_dist": {
                "type": "gaussian",
                "avg_x": {"value": 1, "units": "mm"},
                "sigma_x": {"value": 0.3, "units": "mm"},
            },
            "y_dist": {
                "type": "gaussian",
                "avg_y": {"value": -1, "units": "mm"},
                "sigma_y": {"value": 0.1, "units": "mm"},
            },
            "z_dist": {"type": "gaussian", "sigma_z": {"value": 0.1, "units": "mm"}},
            "px_dist": {
                "type": "gaussian",
                "sigma_px": {"value": 10, "units": "keV/c"},
            },
            "py_dist": {
                "type": "gaussian",
                "sigma_py": {"value": 10, "units": "keV/c"},
            },
            "pz_dist": {
                "type": "gaussian",
                "avg_pz": {"value": 100, "units": "MeV/c"},
                "sigma_pz": {"value": 0.1, "units": "MeV/c"},
            },
            "transforms": {
                "order": ["xy_coupling", "x_converging", "y_diverging"],
                "xy_coupling": {
                    "type": "rotate2d x:y",
                    "angle": {"value": 20, "units": "deg"},
                    "origin": "centroid",
                },
                "x_converging": {
                    "type": "shear x:px",
                    "shear_coefficient": {"value": -50, "units": "keV/c/mm"},
                    "origin": "centroid",
                },
                "y_diverging": {
                    "type": "shear y:py",
                    "shear_coefficient": {"value": 50, "units": "keV/c/mm"},
                    "origin": "centroid",
                },
            },
        },
        verbose=0,
    )
    gen.run()
    particles = gen.particles

    return cheetah.ParticleBeam.from_openpmd_particlegroup(
        particles,
        energy=torch.tensor(particles["mean_energy"], dtype=torch.float32),
        dtype=torch.float32,
    )
