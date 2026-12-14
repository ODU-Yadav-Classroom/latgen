"""Tests for latgen.optim.bounded"""

import cheetah  # type: ignore
import pytest
import torch
import torch.nn as nn

from latgen.optim import BoundedOptimization
from latgen.optim.bounded import max_beam_size
from latgen.optim.utils import _beam_loss, _loss_scale

ITERATIONS = 50
MIN_DRIFT = 0.1
MIN_LENGTH, MAX_LENGTH = 2.0, 4.0


@pytest.fixture
def bounded_lattice(lattice) -> cheetah.Segment:
    """The shared lattice with its drift lengths made optimizable, at least MIN_DRIFT each"""
    for ele in lattice.elements:
        if isinstance(ele, cheetah.Drift):
            ele.length = nn.Parameter(ele.length.clone())
            ele.metadata["min_length"] = MIN_DRIFT
    return lattice


def _exit_loss(lattice: cheetah.Segment, beam: cheetah.Beam) -> float:
    with torch.no_grad():
        return _beam_loss(lattice.track(beam), _loss_scale(beam)).item()


def _optimize(lattice, beam, **kwargs):
    return BoundedOptimization(iterations=ITERATIONS).optimize(
        lattice, beam, max_lattice_length=MAX_LENGTH, min_lattice_length=MIN_LENGTH, **kwargs
    )


def test_loss_decreases(bounded_lattice, beam):
    optimized, _ = _optimize(bounded_lattice, beam)

    assert _exit_loss(optimized, beam) < _exit_loss(bounded_lattice, beam)


def test_returned_loss_matches_returned_lattice(bounded_lattice, beam):
    optimized, loss = _optimize(bounded_lattice, beam)

    assert loss == pytest.approx(_exit_loss(optimized, beam), rel=1e-3)


def test_input_lattice_untouched(bounded_lattice, beam):
    before = {name: p.detach().clone() for name, p in bounded_lattice.named_parameters()}

    _optimize(bounded_lattice, beam)

    for name, param in bounded_lattice.named_parameters():
        assert torch.equal(param, before[name])


def test_parameters_stay_in_bounds(bounded_lattice, beam):
    optimized, _ = _optimize(bounded_lattice, beam)

    total_length = 0.0
    for ele in optimized.elements:
        total_length += ele.length.item()
        if isinstance(ele, cheetah.Drift):
            assert ele.length.item() >= MIN_DRIFT
        elif isinstance(ele, cheetah.Quadrupole):
            assert abs(ele.k1.item()) <= ele.metadata["max_k1"]
        else:
            assert abs(ele.angle.item()) <= ele.metadata["max_angle"]

    assert MIN_LENGTH <= total_length <= MAX_LENGTH + 1e-6


def test_drift_lengths_optimized(bounded_lattice, beam):
    optimized, _ = _optimize(bounded_lattice, beam)

    for before, after in zip(bounded_lattice.elements, optimized.elements):
        if isinstance(before, cheetah.Drift):
            assert after.length.item() != pytest.approx(before.length.item())


def test_missing_bound_raises(beam):
    lattice = cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(1.0), name="d1"),
            cheetah.Quadrupole(length=torch.tensor(0.1), k1=nn.Parameter(torch.tensor(5.0))),
        ]
    )

    with pytest.raises(ValueError, match="No bound known"):
        BoundedOptimization(iterations=ITERATIONS).optimize(lattice, beam, max_lattice_length=10.0)


def test_max_beam_size_penalty_limits_beam(bounded_lattice, beam):
    free, _ = _optimize(bounded_lattice, beam)
    free_size = max_beam_size(free, beam)
    # the input beam is already ~1 mm off-axis, so only a slightly tighter limit is reachable
    limit = 0.98 * free_size

    limited, _ = _optimize(bounded_lattice, beam, max_beam_size=limit)

    # a penalty, not a hard bound, so allow a small overshoot
    assert max_beam_size(limited, beam) < free_size
    assert max_beam_size(limited, beam) <= 1.01 * limit
