"""This module defines gradient-based optimization methods utilizing Cheetah

Attributes:
    GradientOptimization - Class responsible for optimizing arbitrary lattice
"""

import copy
from typing import Callable
from warnings import deprecated

import cheetah  # type: ignore
import torch
import torch.nn as nn
import torch.nn.functional as F

# Beam properties driven towards zero at the end of the lattice
BEAM_OBSERVABLES = ("mu_x", "sigma_x", "mu_y", "sigma_y")
# Entrance beam size each observable is measured in
_LOSS_SCALE_BY = {
    "mu_x": "sigma_x",
    "sigma_x": "sigma_x",
    "mu_y": "sigma_y",
    "sigma_y": "sigma_y",
}


def _loss_scale(beam: cheetah.Beam) -> torch.Tensor:
    """Per-observable normalization by each plane's entrance beam size"""
    with torch.no_grad():
        return torch.stack(
            [getattr(beam, _LOSS_SCALE_BY[name]) for name in BEAM_OBSERVABLES]
        )


def _beam_loss(outgoing: cheetah.Beam, scale: torch.Tensor) -> torch.Tensor:
    """Mean square of the exit observables, each in units of `loss_scale`"""
    observed = torch.stack([getattr(outgoing, name) for name in BEAM_OBSERVABLES])
    return F.mse_loss(observed / scale, torch.zeros_like(observed))


@deprecated("Utilize the BoundedOptimization class instead")
class GradientOptimization:
    """This class is responsible for performing gradient-based optimization
    for any arbitrary cheetah segment

    Attributes:
        optimize: For a given lattice and beam, optimize to minimize size and offset
    """

    def __init__(
        self,
        epochs: int,
        lr: float = 1e-3,
        device: str = "cpu",
        lr_final: float | None = None,
        keep_best: bool = False,
    ) -> None:
        """Constructor for GradientOptimization

        Args:
            epochs: Number of epochs to run
            lr: Learning rate for the Adam optimizer
            device: Torch device to run computation on
            lr_final: If given, the learning rate decays exponentially from lr to
                lr_final over the epochs
            keep_best: Return the lowest-loss parameters seen during optimization
                instead of the last ones
        """
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device)
        self.lr_final = lr_final
        self.keep_best = keep_best

    @staticmethod
    def _designated_parameters(
        lattice: cheetah.Segment,
    ) -> dict[str, dict[str, nn.Parameter]]:
        """Collect the parameters designated for optimization in a lattice"""
        designated = {}
        for element in lattice.flattened().elements:  # type: ignore
            params = dict(element.named_parameters(recurse=False))
            if params:
                designated[element.name] = params
        return designated

    def optimize(
        self,
        lattice: cheetah.Segment,
        beam: cheetah.ParticleBeam,
        projection: Callable[[cheetah.Segment], None] | None = None,
    ) -> tuple[cheetah.Segment, dict, dict]:
        """Optimize an arbitrary cheetah segment to minimize spot size and offset

        Args:
            lattice: The cheetah segment subject to optimization
            beam: Beam to optimize the lattice for
            projection: Optional in-place function applied to the lattice after
                every optimizer step (clamping parameters into bounds)

        Returns:
            Tuple containing the optimized lattice, loss history,
            and element value changes. Value changes are on an element basis
            (ie: ["q1"]={"k1": [value_history]}).
        """
        # Work on a copy so the caller's lattice is left untouched
        # Could in place flag this later
        lattice = copy.deepcopy(lattice).to(self.device)
        beam = beam.to(self.device)

        scale = _loss_scale(beam)
        designated = self._designated_parameters(lattice)
        if not designated:
            raise ValueError("Lattice contains no parameters to optimize")

        optimizer = torch.optim.Adam(lattice.parameters(), lr=self.lr)

        scheduler = None
        if self.lr_final is not None:
            # Per-epoch factor so the last step runs at lr_final
            gamma = (self.lr_final / self.lr) ** (1.0 / max(self.epochs - 1, 1))
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

        best_loss = float("inf")
        best_state: dict | None = None

        loss_history: dict[str, list[float]] = {
            name: [] for name in ("loss", *BEAM_OBSERVABLES)
        }
        value_history: dict[str, dict[str, list]] = {
            element: {attr: [] for attr in params}
            for element, params in designated.items()
        }

        for _ in range(self.epochs):
            optimizer.zero_grad()

            out = lattice.track(beam)
            observed = torch.stack([getattr(out, name) for name in BEAM_OBSERVABLES])

            loss = _beam_loss(out, scale)
            loss.backward()

            loss_history["loss"].append(loss.item())
            for name, value in zip(BEAM_OBSERVABLES, observed.detach().cpu()):
                loss_history[name].append(value.item())
            for element, params in designated.items():
                for attr, param in params.items():
                    value_history[element][attr].append(param.detach().cpu().tolist())

            if self.keep_best and loss.item() < best_loss:
                best_loss = loss.item()
                best_state = copy.deepcopy(lattice.state_dict())

            optimizer.step()
            if projection is not None:
                projection(lattice)
            if scheduler is not None:
                scheduler.step()

        if self.keep_best and best_state is not None:
            with torch.no_grad():
                out = lattice.track(beam)
                final_loss = _beam_loss(out, scale).item()
            if final_loss > best_loss:
                lattice.load_state_dict(best_state)

        return lattice, loss_history, value_history
