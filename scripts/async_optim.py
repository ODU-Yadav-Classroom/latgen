"""This script demonstrates some asynchronous lattice optimization

Note: This is not a production script, this is just a demonstration
"""

import asyncio
import time

import cheetah  # type: ignore
import torch
import torch.nn as nn
from distgen import Generator  # type: ignore

from latgen.optim import GradientOptimization

# Random lattices, already pretty good
lattices = [
    cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.5), name="d1"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(5.0)), name="q1"
            ),
            cheetah.Drift(length=torch.tensor(0.3), name="d2"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(-5.0)), name="q2"
            ),
            cheetah.Drift(length=torch.tensor(1.0), name="d3"),
        ],
        name="doublet",
    ),
    cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.4), name="d1"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(4.0)), name="q1"
            ),
            cheetah.Drift(length=torch.tensor(0.2), name="d2"),
            cheetah.Quadrupole(
                length=torch.tensor(0.2), k1=nn.Parameter(torch.tensor(-6.0)), name="q2"
            ),
            cheetah.Drift(length=torch.tensor(0.2), name="d3"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(4.0)), name="q3"
            ),
            cheetah.Drift(length=torch.tensor(0.8), name="d4"),
        ],
        name="triplet",
    ),
    cheetah.Segment(
        elements=[
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(3.0)), name="qf1"
            ),
            cheetah.Drift(length=torch.tensor(0.6), name="d1"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1),
                k1=nn.Parameter(torch.tensor(-3.0)),
                name="qd1",
            ),
            cheetah.Drift(length=torch.tensor(0.6), name="d2"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(3.0)), name="qf2"
            ),
            cheetah.Drift(length=torch.tensor(0.6), name="d3"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1),
                k1=nn.Parameter(torch.tensor(-3.0)),
                name="qd2",
            ),
            cheetah.Drift(length=torch.tensor(0.6), name="d4"),
        ],
        name="fodo",
    ),
    cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.3), name="d1"),
            cheetah.HorizontalCorrector(
                length=torch.tensor(0.05),
                angle=nn.Parameter(torch.tensor(0.0)),
                name="hcor1",
            ),
            cheetah.VerticalCorrector(
                length=torch.tensor(0.05),
                angle=nn.Parameter(torch.tensor(0.0)),
                name="vcor1",
            ),
            cheetah.Drift(length=torch.tensor(0.4), name="d2"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(6.0)), name="q1"
            ),
            cheetah.Drift(length=torch.tensor(0.4), name="d3"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(-6.0)), name="q2"
            ),
            cheetah.Drift(length=torch.tensor(0.3), name="d4"),
            cheetah.HorizontalCorrector(
                length=torch.tensor(0.05),
                angle=nn.Parameter(torch.tensor(0.0)),
                name="hcor2",
            ),
            cheetah.VerticalCorrector(
                length=torch.tensor(0.05),
                angle=nn.Parameter(torch.tensor(0.0)),
                name="vcor2",
            ),
            cheetah.Drift(length=torch.tensor(0.5), name="d5"),
        ],
        name="steered_doublet",
    ),
    cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.5), name="d1"),
            cheetah.Dipole(
                length=torch.tensor(0.3), angle=torch.tensor(0.05), name="b1"
            ),
            cheetah.Drift(length=torch.tensor(0.4), name="d2"),
            cheetah.Quadrupole(
                length=torch.tensor(0.15),
                k1=nn.Parameter(torch.tensor(-4.5)),
                name="q1",
            ),
            cheetah.Drift(length=torch.tensor(0.3), name="d3"),
            cheetah.Quadrupole(
                length=torch.tensor(0.15), k1=nn.Parameter(torch.tensor(4.5)), name="q2"
            ),
            cheetah.Drift(length=torch.tensor(0.4), name="d4"),
            cheetah.Dipole(
                length=torch.tensor(0.3), angle=torch.tensor(-0.05), name="b2"
            ),
            cheetah.Drift(length=torch.tensor(0.5), name="d5"),
        ],
        name="dogleg",
    ),
]

# Gaussian beam, slightly off-center with minor x-y and phase-space correlations
# Nothing very interesting
gen = Generator(
    {
        "n_particle": 10_000,
        "random": {"type": "hammersley"},
        "species": "electron",
        "start": {"type": "free"},
        "total_charge": {"value": 10, "units": "pC"},
        "x_dist": {
            "type": "gaussian",
            "avg_x": {"value": 0.2, "units": "mm"},
            "sigma_x": {"value": 0.2, "units": "mm"},
        },
        "y_dist": {
            "type": "gaussian",
            "avg_y": {"value": -0.1, "units": "mm"},
            "sigma_y": {"value": 0.2, "units": "mm"},
        },
        "z_dist": {"type": "gaussian", "sigma_z": {"value": 0.1, "units": "mm"}},
        "px_dist": {"type": "gaussian", "sigma_px": {"value": 10, "units": "keV/c"}},
        "py_dist": {"type": "gaussian", "sigma_py": {"value": 10, "units": "keV/c"}},
        "pz_dist": {
            "type": "gaussian",
            "avg_pz": {"value": 100, "units": "MeV/c"},
            "sigma_pz": {"value": 0.1, "units": "MeV/c"},
        },
        "transforms": {
            "order": ["xy_coupling", "x_shear", "y_shear"],
            "xy_coupling": {
                "type": "rotate2d x:y",
                "angle": {"value": 5, "units": "deg"},
                "origin": "centroid",
            },
            "x_shear": {
                "type": "shear x:px",
                "shear_coefficient": {"value": -10, "units": "keV/c/mm"},
                "origin": "centroid",
            },
            "y_shear": {
                "type": "shear y:py",
                "shear_coefficient": {"value": 10, "units": "keV/c/mm"},
                "origin": "centroid",
            },
        },
    },
    verbose=0,
)
gen.run()
particles = gen.particles

beam = cheetah.ParticleBeam.from_openpmd_particlegroup(
    particles,
    energy=torch.tensor(particles["mean_energy"]),
    dtype=torch.float32,
)


async def optimize_all(
    optimizer: GradientOptimization,
    lattices: list[cheetah.Segment],
    beam: cheetah.ParticleBeam,
) -> list[tuple[cheetah.Segment, dict, dict]]:
    """Optimize every lattice concurrently, one thread per lattice"""
    t0 = time.perf_counter()

    def run(lattice: cheetah.Segment) -> tuple[cheetah.Segment, dict, dict]:
        print(f"[{time.perf_counter() - t0:6.2f}s] starting lattice {lattice.name}")
        result = optimizer.optimize(lattice, beam)
        print(f"[{time.perf_counter() - t0:6.2f}s] ending lattice {lattice.name}")
        return result

    return await asyncio.gather(
        *(asyncio.to_thread(run, lattice) for lattice in lattices)
    )


if __name__ == "__main__":
    optimizer = GradientOptimization(epochs=200, lr=1e-2)
    results = asyncio.run(optimize_all(optimizer, lattices, beam))

    for lattice, loss_history, _ in results:
        continue
