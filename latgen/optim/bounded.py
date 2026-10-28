"""Bounded (reparametrized) L-BFGS optimization of a cheetah lattice

Attributes:
    BoundedOptimization - optimizes a lattice's parameters strictly inside their physical bounds
    max_beam_size - largest rms beam distance from the axis at any element exit
"""

from __future__ import annotations

import copy

import cheetah  # type: ignore
import torch
from torch.func import functional_call

from latgen.optim.gradient import beam_loss, loss_scale

# parameters bounded by +-metadata["max_k1"] / +-metadata["max_angle"]
_K1_PARAMS = ("k1",)
_ANGLE_PARAMS = ("angle", "horizontal_angle", "vertical_angle")
# keeps the inverse of tanh / sigmoid finite for starting values on a bound
_EDGE = 1e-3


def _beam_extent(beam: cheetah.Beam) -> torch.Tensor:
    """rms distance of the particles from the beamline axis per plane, sqrt(mu^2 + sigma^2):
    beam size and centroid offset together, as an aperture sees them."""
    return torch.stack([
        torch.sqrt(beam.mu_x ** 2 + beam.sigma_x ** 2),
        torch.sqrt(beam.mu_y ** 2 + beam.sigma_y ** 2),
    ])


@torch.no_grad()
def max_beam_size(lattice: cheetah.Segment, beam: cheetah.Beam) -> float:
    """Largest rms beam distance from the axis (see _beam_extent), over both planes and all
    element exits, tracked on the beam's moments in float64.

    In a drift the beam's second moments are quadratic in s, so their maximum is at an element
    boundary; inside the short magnets the beam barely changes.
    """
    lattice = copy.deepcopy(lattice).to(torch.float64)
    beam = _moments(beam).to(torch.float64)
    largest = 0.0
    for ele in lattice.elements:
        beam = ele.track(beam)
        largest = max(largest, _beam_extent(beam).max().item())
    return largest


def _moments(beam: cheetah.Beam) -> cheetah.ParameterBeam:
    """The beam's first and second moments, as a new beam (never the caller's)."""
    if isinstance(beam, cheetah.ParticleBeam):
        return beam.as_parameter_beam()
    return copy.deepcopy(beam)


def _clear_transfer_map_cache(lattice: cheetah.Segment) -> None:
    """cheetah caches transfer maps keyed by id(tensor). functional_call passes new tensors every
    step, and a new tensor can reuse a freed one's id, so a stale (graph-freed) map comes back."""
    for module in lattice.modules():
        module.__dict__.pop("_cache", None)


class _BoundedParameters:
    """Unconstrained variables <-> a lattice's physical parameters, which always stay in bounds.

    - k1 / angles: value = bound * tanh(u)
    - drifts: length_i = min_length_i + softmax(w)_i * excess, where the total excess above the
      minimum lengths is ex_min + (ex_max - ex_min) * sigmoid(t), so the lattice length is always
      within [min_lattice_length, max_lattice_length] (see project_to_constraints for the same bounds).
    """

    def __init__(self, lattice: cheetah.Segment, max_lattice_length: float, min_lattice_length: float):
        self.bounded: list[tuple[str, float]] = []   # (parameter name, bound)
        self.drifts: list[str] = []
        floors: list[float] = []
        fixed_length = 0.0

        for i, ele in enumerate(lattice.elements):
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
                    raise ValueError(f"No bound known for parameter '{name}' of element {ele.name}.")
                self.bounded.append((f"elements.{i}.{name}", bound))

        self.floors = torch.tensor(floors, dtype=torch.float64)
        floor = sum(floors)
        self.ex_max = max(max_lattice_length - fixed_length - floor, 0.0)
        self.ex_min = min(max(min_lattice_length - fixed_length - floor, 0.0), self.ex_max)

        # start from the lattice's current values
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
        params = dict(lattice.named_parameters())
        for name, value in self.physical(variables).items():
            params[name].fill_(value.item())


class BoundedOptimization:
    """Minimize the exit spot size and centroid of a lattice with L-BFGS, inside physical bounds.

    Every optimizable parameter is mapped from an unconstrained variable (see _BoundedParameters),
    so no step can leave the bounds and no projection/clamping is needed. This keeps the problem
    smooth, which lets L-BFGS converge in a few hundred iterations where a projected Adam with one
    learning rate for meters, 1/m^2 and radians does not.

    The loss is log(beam_loss): spot sizes span orders of magnitude, and the log keeps
    pulling once they are small. With max_beam_size, every element exit whose rms beam distance
    from the axis (see _beam_extent) exceeds it adds penalty_weight * (excess / max_beam_size)^2.
    Without that limit, the smallest exit spot comes from blowing the beam up to meters inside
    the lattice and refocusing it, which is neither buildable nor numerically meaningful.

    Tracking runs in float64: focusing a beam by orders of magnitude cancels large terms of the
    transfer maps, and in float32 the optimizer finds "spots" that are rounding error.

    Bounds come from element metadata: quadrupole "max_k1", dipole / corrector "max_angle",
    drift "min_length" (0 if not given), plus the lattice length bounds passed to optimize().
    """

    def __init__(
        self, iterations: int = 300, moments_only: bool = True, penalty_weight: float = 1e3
    ) -> None:
        """
        Args:
            iterations: Maximum L-BFGS iterations
            moments_only: Optimize on the beam's first and second moments (ParameterBeam) instead
                of its particles. Exact (to float precision) for first-order tracking, which is what
                cheetah uses for drifts, quadrupoles and correctors, and much faster.
            penalty_weight: weight of the max_beam_size penalty (see optimize)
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
        """Returns a (copied) optimized lattice and its beam_loss.

        max_beam_size: limit (m) on the rms beam distance from the axis at every element exit,
            enforced by a penalty (so it can be exceeded slightly); None for no limit.
        """
        result = copy.deepcopy(lattice)
        lattice = copy.deepcopy(lattice).to(torch.float64)
        beam = (_moments(beam) if self.moments_only else copy.deepcopy(beam)).to(torch.float64)
        scale = loss_scale(beam)

        bounded = _BoundedParameters(lattice, max_lattice_length, min_lattice_length)
        variables = bounded.variables
        best_loss, best_variables = float("inf"), variables.detach().clone()
        best_exit_loss = float("inf")

        # "elements.<i>.<param>" -> element i's own parameter names, for functional_call per element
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
            for i, ele in enumerate(lattice.elements):
                params = {param: values[name] for name, param in per_element.get(i, [])}
                out = functional_call(ele, params, (out,))
                if max_beam_size is not None:
                    excess = torch.relu(_beam_extent(out) / max_beam_size - 1.0)
                    penalty = penalty + (excess ** 2).sum()

            exit_loss = beam_loss(out, scale)
            loss = torch.log(exit_loss + 1e-30) + self.penalty_weight * penalty
            loss.backward()
            # the line search can end on a worse point than one it already visited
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
