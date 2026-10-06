"""Tests for latgen.optim.gradient"""

import cheetah  # type: ignore
import pytest
import torch

from latgen.optim import GradientOptimization

EPOCHS = 20


def test_loss_decreases(lattice, beam):
    _, loss_history, _ = GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)

    assert loss_history["loss"][-1] < loss_history["loss"][0]


def test_loss_history_shape(lattice, beam):
    _, loss_history, _ = GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)

    assert set(loss_history) == {"loss", "mu_x", "sigma_x", "mu_y", "sigma_y"}
    assert all(len(history) == EPOCHS for history in loss_history.values())


def test_value_history_tracks_designated_parameters(lattice, beam):
    _, _, value_history = GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)

    assert {element: set(attrs) for element, attrs in value_history.items()} == {
        "q1": {"k1"},
        "q2": {"k1"},
        "hcor1": {"angle"},
        "vcor1": {"angle"},
    }
    assert all(
        len(history) == EPOCHS
        for attrs in value_history.values()
        for history in attrs.values()
    )


def test_input_lattice_untouched(lattice, beam):
    before = {name: p.detach().clone() for name, p in lattice.named_parameters()}

    GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)

    for name, param in lattice.named_parameters():
        assert torch.equal(param, before[name])


def test_optimized_lattice_parameters_change(lattice, beam):
    optimized, _, _ = GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)

    original = dict(lattice.named_parameters())
    for name, param in optimized.named_parameters():
        assert not torch.equal(param, original[name])


def test_no_parameters_raises(beam):
    lattice = cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(1.0), name="d1"),
            cheetah.Quadrupole(
                length=torch.tensor(0.1), k1=torch.tensor(5.0), name="q1"
            ),
        ]
    )

    with pytest.raises(ValueError):
        GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)
