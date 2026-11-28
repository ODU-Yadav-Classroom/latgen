"""Utility function for optimization"""

import copy

import cheetah  # type: ignore
import torch
import torch.nn.functional as F

BEAM_OBSERVABLES = ("mu_x", "sigma_x", "mu_y", "sigma_y")
_LOSS_SCALE_BY = {
    "mu_x": "sigma_x",
    "sigma_x": "sigma_x",
    "mu_y": "sigma_y",
    "sigma_y": "sigma_y",
}


def _loss_scale(beam: cheetah.Beam) -> torch.Tensor:
    """Per-observable normalization by each plane's entrance beam size"""
    with torch.no_grad():
        return torch.stack([getattr(beam, _LOSS_SCALE_BY[name]) for name in BEAM_OBSERVABLES])


def _beam_loss(outgoing: cheetah.Beam, scale: torch.Tensor) -> torch.Tensor:
    """Mean square of the exit observables, each in units of `loss_scale`"""
    observed = torch.stack([getattr(outgoing, name) for name in BEAM_OBSERVABLES])
    return F.mse_loss(observed / scale, torch.zeros_like(observed))


def _beam_extent(beam: cheetah.Beam) -> torch.Tensor:
    """RMS distance of the particles from the beamline axis per plane, sqrt(mu^2 + sigma^2)"""
    return torch.stack(
        [
            torch.sqrt(beam.mu_x**2 + beam.sigma_x**2),
            torch.sqrt(beam.mu_y**2 + beam.sigma_y**2),
        ]
    )


def _moments(beam: cheetah.Beam) -> cheetah.ParameterBeam:
    """The beam's first and second moments as a new parameter beam"""
    if isinstance(beam, cheetah.ParticleBeam):
        return beam.as_parameter_beam()
    return copy.deepcopy(beam)  # type: ignore


def _clear_transfer_map_cache(lattice: cheetah.Segment) -> None:
    """Cheetah caches transfer maps by id(tensor); functional_call passes new tensors every
    step, and a new tensor can reuse a freed one's id, so a stale map comes back"""
    for module in lattice.modules():
        module.__dict__.pop("_cache", None)
