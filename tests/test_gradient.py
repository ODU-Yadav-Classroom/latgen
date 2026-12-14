"""Tests for latgen.optim.gradient"""

import cheetah  # type: ignore
import pytest
import torch

from latgen.optim import GradientOptimization
from latgen.optim.utils import _beam_loss, _loss_scale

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
        len(history) == EPOCHS for attrs in value_history.values() for history in attrs.values()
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
            cheetah.Quadrupole(length=torch.tensor(0.1), k1=torch.tensor(5.0), name="q1"),
        ]
    )

    with pytest.raises(ValueError):
        GradientOptimization(epochs=EPOCHS).optimize(lattice, beam)


def test_lr_scheduler_decays_to_lr_final(lattice, beam, monkeypatch):
    lr, lr_final = 1e-2, 1e-4
    step_lrs: list[float] = []

    class RecordingExponentialLR(torch.optim.lr_scheduler.ExponentialLR):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)  # calls step() once itself; not recorded
            self.recording = True

        def step(self, *args, **kwargs):
            if getattr(self, "recording", False):
                # lr the optimizer step just used, before the scheduler decays it
                step_lrs.append(self.optimizer.param_groups[0]["lr"])
            super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim.lr_scheduler, "ExponentialLR", RecordingExponentialLR)
    GradientOptimization(epochs=EPOCHS, lr=lr, lr_final=lr_final).optimize(lattice, beam)

    assert len(step_lrs) == EPOCHS
    assert step_lrs[0] == pytest.approx(lr)
    assert step_lrs[-1] == pytest.approx(lr_final)
    assert all(a > b for a, b in zip(step_lrs, step_lrs[1:]))


def test_keep_best_returns_lowest_loss_lattice(lattice, beam):
    # a large learning rate overshoots, so the last epoch is not the best one
    optimizer = GradientOptimization(epochs=EPOCHS, lr=1e-1, keep_best=True)
    optimized, loss_history, _ = optimizer.optimize(lattice, beam)
    assert loss_history["loss"][-1] > min(loss_history["loss"])

    with torch.no_grad():
        final_loss = _beam_loss(optimized.track(beam), _loss_scale(beam)).item()

    assert final_loss == pytest.approx(min(loss_history["loss"]), rel=1e-5)


def test_projection_applied_after_every_step(lattice, beam):
    max_k1 = 1.0
    calls = 0

    def clamp_quads(segment):
        nonlocal calls
        calls += 1
        with torch.no_grad():
            for ele in segment.elements:
                if isinstance(ele, cheetah.Quadrupole):
                    ele.k1.clamp_(min=-max_k1, max=max_k1)

    optimized, _, value_history = GradientOptimization(epochs=EPOCHS, lr=1e-1).optimize(
        lattice, beam, projection=clamp_quads
    )

    assert calls == EPOCHS
    elements = {ele.name: ele for ele in optimized.elements}
    for name in ("q1", "q2"):
        # the fixture starts at |k1| = 5; every value recorded after the first step is clamped
        assert all(abs(k1) <= max_k1 for k1 in value_history[name]["k1"][1:])
        assert abs(elements[name].k1.item()) <= max_k1
