"""Bounded L-BFGS optimization of a cheetah lattice

Attributes:
    BoundedOptimization - Optimizes a lattice's parameters strictly inside their physical bounds
    max_beam_size - Largest RMS beam distance from the axis at any element exit

Example:
    Given an input `beam` and a cheetah `lattice` whose tunable values are `nn.Parameter` and whose
    elements carry their bounds as metadata ("max_k1", "max_angle", "min_length"):

    >>> optimizer = BoundedOptimization(iterations=300)
    >>> optimized, loss = optimizer.optimize(
    ...     lattice, beam, max_lattice_length=10.0, max_beam_size=5e-3
    ... )
    >>> loss                            # final exit loss, without the beam size penalty
    >>> optimized.q1.k1                 # optimized k1 of element "q1"
    >>> max_beam_size(optimized, beam)  # largest RMS beam distance from the axis
"""

from __future__ import annotations

import copy

import cheetah  # type: ignore
import torch
from torch.func import functional_call

from .utils import _beam_extent, _beam_loss, _clear_transfer_map_cache, _loss_scale, _moments

_K1_PARAMS = ("k1",)
_ANGLE_PARAMS = ("angle", "horizontal_angle", "vertical_angle")
_EDGE = 1e-3


@torch.no_grad()
def max_beam_size(lattice: cheetah.Segment, beam: cheetah.Beam) -> float:
    """Largest RMS beam distance from the axis, over both planes and all element exits

    Args:
        lattice: Cheetah lattice to check beam size in
        beam: The starting beam in question

    Returns:
        The largest size of the beam at any point in the lattice
    """
    lattice = copy.deepcopy(lattice).to(torch.float64)
    beam = _moments(beam).to(torch.float64)
    largest = 0.0
    for ele in lattice.elements:  # type: ignore
        beam = ele.track(beam)
        largest = max(largest, _beam_extent(beam).max().item())
    return largest


class _BoundedParameters:
    """Unconstrained variables to a lattice's physical parameters (stays in bounds).
    Targets `k1`, `angles`, and drift lengths from the metadata.

    Attributes:
        k1: Quadrupole strength
        angles: Corrector angles
        drifts: Drift lengths
    """

    def __init__(
        self,
        lattice: cheetah.Segment,
        max_lattice_length: float,
        min_lattice_length: float,
    ):
        """Constructor for _BoundedParameters"""
        self.bounded: list[tuple[str, float]] = []  # (parameter name, bound)
        self.drifts: list[str] = []
        floors: list[float] = []
        fixed_length = 0.0

        for i, ele in enumerate(lattice.elements):  # type: ignore
            params = dict(ele.named_parameters(recurse=False))
            if isinstance(ele, cheetah.Drift):
                if "length" in params:
                    self.drifts.append(f"elements.{i}.length")
                    floors.append(ele.metadata.get("min_length", 0.0))
                else:
                    fixed_length += ele.length.item()
                continue

            fixed_length += ele.length.item()
            for name in params:
                if name in _K1_PARAMS and "max_k1" in ele.metadata:
                    bound = ele.metadata["max_k1"]
                elif name in _ANGLE_PARAMS and "max_angle" in ele.metadata:
                    bound = ele.metadata["max_angle"]
                else:
                    raise ValueError(
                        f"No bound known for parameter '{name}' of element {ele.name}."
                    )
                self.bounded.append((f"elements.{i}.{name}", bound))

        self.floors = torch.tensor(floors, dtype=torch.float64)
        floor = sum(floors)
        self.ex_max = max(max_lattice_length - fixed_length - floor, 0.0)
        self.ex_min = min(max(min_lattice_length - fixed_length - floor, 0.0), self.ex_max)

        current = dict(lattice.named_parameters())
        u = [
            torch.atanh((current[name].detach() / bound).clamp(-1 + _EDGE, 1 - _EDGE))
            for name, bound in self.bounded
        ]
        parts = [torch.stack(u)] if u else []
        if self.drifts:
            lengths = torch.stack([current[name].detach() for name in self.drifts])
            excess = (lengths - self.floors).clamp(min=_EDGE)
            span = max(self.ex_max - self.ex_min, 1e-12)
            frac = ((excess.sum() - self.ex_min) / span).clamp(_EDGE, 1 - _EDGE)
            parts += [torch.log(excess / excess.sum()), torch.logit(frac).reshape(1)]
        self.variables = torch.cat(parts).clone().requires_grad_(True)

    def physical(self, variables: torch.Tensor) -> dict[str, torch.Tensor]:
        """Get the physically bound values"""
        n = len(self.bounded)
        values = {
            name: bound * torch.tanh(variables[j]) for j, (name, bound) in enumerate(self.bounded)
        }
        if self.drifts:
            w, t = variables[n:-1], variables[-1]
            excess = self.ex_min + (self.ex_max - self.ex_min) * torch.sigmoid(t)
            lengths = self.floors + torch.softmax(w, dim=0) * excess
            values |= {name: lengths[j] for j, name in enumerate(self.drifts)}
        return values

    @torch.no_grad()
    def write(self, lattice: cheetah.Segment, variables: torch.Tensor) -> None:
        """Write to the dictionary"""
        params = dict(lattice.named_parameters())
        for name, value in self.physical(variables).items():
            params[name].fill_(value.item())


class BoundedOptimization:
    """Minimize the exit spot size and centroid of a lattice with L-BFGS, inside physical bounds

    Every optimizable parameter is mapped from an unconstrained variable, so no step can leave the
    bounds. This keeps the problem smooth, which lets L-BFGS converge in a few hundred iterations.

    Bounds come from element metadata: quadrupole "max_k1", dipole / corrector "max_angle",
    drift "min_length" (0 if not given), plus the lattice length bounds passed to `optimize()`.
    """

    def __init__(
        self,
        iterations: int = 300,
        moments_only: bool = True,
        penalty_weight: float = 1e3,
    ) -> None:
        """Constructor for BoundedOptimization

        Args:
            iterations: Maximum L-BFGS iterations
            moments_only: Optimize on the beam's first and second moments (ParameterBeam) instead
                of its particles. Exact (to float precision) for first-order tracking and faster
            penalty_weight: Weight of the max_beam_size penalty
        """
        self.iterations = iterations
        self.moments_only = moments_only
        self.penalty_weight = penalty_weight

    def optimize(
        self,
        lattice: cheetah.Segment,
        beam: cheetah.Beam,
        max_lattice_length: float,
        min_lattice_length: float = 0.0,
        max_beam_size: float | None = None,
    ) -> tuple[cheetah.Segment, float]:
        """Optimize a Cheetah lattice and return the strengths and loss

        Args:
            lattice: Cheetah lattice to optimize
            beam: Input beam
            max_lattice_length: Maximum allowed lattice length
            min_lattice_length: Minimum allowed lattice length
            max_beam_size: Limit on the RMS beam distance from the axis at every element exit
                enforced by a penalty (so it can be exceeded slightly)

        Returns:
            Optimized Cheetah segment and loss value
        """
        result = copy.deepcopy(lattice)
        lattice = copy.deepcopy(lattice).to(torch.float64)
        beam = (_moments(beam) if self.moments_only else copy.deepcopy(beam)).to(torch.float64)
        scale = _loss_scale(beam)

        bounded = _BoundedParameters(lattice, max_lattice_length, min_lattice_length)
        variables = bounded.variables
        best_loss, best_variables = float("inf"), variables.detach().clone()
        best_exit_loss = float("inf")

        # `elements.<i>.<param>` to element i's own parameter names, for functional_call per element
        per_element: dict[int, list[tuple[str, str]]] = {}
        for name in bounded.physical(variables.detach()):
            _, i, param = name.split(".")
            per_element.setdefault(int(i), []).append((name, param))

        def closure() -> torch.Tensor:
            nonlocal best_loss, best_variables, best_exit_loss
            optimizer.zero_grad()
            _clear_transfer_map_cache(lattice)
            values = bounded.physical(variables)

            out, penalty = beam, torch.zeros((), dtype=torch.float64)
            for i, ele in enumerate(lattice.elements):  # type: ignore
                params = {param: values[name] for name, param in per_element.get(i, [])}
                out = functional_call(ele, params, (out,))
                if max_beam_size is not None:
                    excess = torch.relu(_beam_extent(out) / max_beam_size - 1.0)
                    penalty = penalty + (excess**2).sum()

            exit_loss = _beam_loss(out, scale)
            loss = torch.log(exit_loss + 1e-30) + self.penalty_weight * penalty
            loss.backward()

            if loss.item() < best_loss:
                best_loss, best_variables = loss.item(), variables.detach().clone()
                best_exit_loss = exit_loss.item()

            return loss

        optimizer = torch.optim.LBFGS(
            [variables],
            lr=1.0,
            max_iter=self.iterations,
            history_size=20,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )
        optimizer.step(closure)

        bounded.write(lattice, best_variables)
        with torch.no_grad():
            result_params = dict(result.named_parameters())
            for name, value in lattice.named_parameters():
                result_params[name].fill_(value.item())
        return result, best_exit_loss
