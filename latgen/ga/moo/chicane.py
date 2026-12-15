"""Chicane problem (scripts/chicane_run.py, findings in docs/chicane.md)
- chirped_beam: distgen input (templates/distgen30MeV_chirped.yaml)
- ChicaneDipole: dipole whose faces stay at angle/2 while its angle changes
- ChicaneOptimization: BoundedOptimization that also shortens the bunch and keeps the line straight,
  optionally closes the dispersion (max_dispersion) and prefers small bends (bend_weight)
- ChicaneEvaluator, ChicaneProblem: add sigma_tau, projected_emittance_x and bend_strength to the results / objectives,
  with log10 objectives (ChicaneGenerationLog keeps the log in metres for analysis.py)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import cheetah
import numpy as np
import torch
from distgen import Generator
from torch.func import functional_call

from latgen.ga.moo.consts import OBSERVABLES
from latgen.ga.moo.genes import Gene
from latgen.ga.moo.nsga2 import GenerationLog
from latgen.ga.moo.problem import LatticeEvaluator, LatticeProblem
from latgen.optim.bounded import (
    BoundedOptimization,
    _beam_extent,
    _BoundedParameters,
    _clear_transfer_map_cache,
    _moments,
)
from latgen.optim.gradient import beam_loss, loss_scale

CHICANE_OBSERVABLES = (
    *OBSERVABLES, "sigma_tau", "projected_emittance_x", "bend_strength", "dispersion_x", "dispersion_px",
)
CHICANE_OBJECTIVES = ("sigma_x", "sigma_y", "centroid", "sigma_tau")
# sigma_tau (m, exit bunch length), 
# projected_emittance_x (m rad, exit; grows only when dispersion is left open)
# bend_strength (1/m, see bend_strength())
# dispersion_x, dispersion_px: |R16| (m) and |R26| (rad) of the whole lattice, 0 for a closed chicane


def chirped_beam(distgen_input: str) -> cheetah.ParticleBeam:
    gen = Generator(distgen_input)
    gen.run()
    pg = gen.particles
    pg.drift_to_z() # needed for cheetah to recognize chirp
    return cheetah.ParticleBeam.from_openpmd_particlegroup(
        pg, energy=torch.tensor(pg["mean_energy"], dtype=torch.float64), dtype=torch.float64,
    )


class ChicaneDipole(cheetah.Dipole):
    """rectangular dipole such that the faces are recalculated every time an angle changes,
    purely for the sake of optimization. (In reality this should be fixed by the actual dipole you can buy.)
    """

    def register_buffer_or_parameter(self, name: str, value: torch.Tensor, persistent: bool = True) -> None:
        if name in ("_e1", "_e2"):
            return
        super().register_buffer_or_parameter(name, value, persistent)

    @property
    def _e1(self) -> torch.Tensor:
        return self.angle / 2

    @property
    def _e2(self) -> torch.Tensor:
        return self.angle / 2


def with_chicane_dipoles(lattice: cheetah.Segment) -> cheetah.Segment:
    """The lattice with every cheetah.Dipole replaced by a ChicaneDipole (same length, angle, name, metadata). """
    elements = [
        ChicaneDipole(ele.length, angle=ele.angle, name=ele.name, metadata=ele.metadata, dtype=ele.angle.dtype)
        if type(ele) is cheetah.Dipole else ele
        for ele in lattice.elements
    ]
    return cheetah.Segment(elements, name=lattice.name)


def _dipole_angles(lattice: cheetah.Segment) -> list[str]:
    """Names (as in _BoundedParameters) of the optimized dipole angles."""
    params = dict(lattice.named_parameters())
    return [
        f"elements.{i}.angle" for i, ele in enumerate(lattice.elements)
        if isinstance(ele, cheetah.Dipole) and f"elements.{i}.angle" in params
    ]


def bend_strength(lattice: cheetah.Segment) -> float:
    """sum of angle^2 / length over the dipoles (1/m): prop to the energy lost to incoherent
    synchrotron radiation (~ gamma^4 * integral of 1/rho^2). A proxy for "prefer small bends":
    not yet implemented as an objective."""
    return sum(
        (ele.angle ** 2 / ele.length).item() for ele in lattice.elements if isinstance(ele, cheetah.Dipole)
    )


class ChicaneOptimization(BoundedOptimization):
    """BoundedOptimization for the chicane problem. optimize() is BoundedOptimization.optimize with
    these changes (marked "chicane:"):
     - every cheetah.Dipole is replaced with a ChicaneDipole
     - loss = beam_loss * (sigma_tau / entrance sigma_tau)^2, ie: log(loss) = log(beam_loss) + log(tau^2)
       a 10 % shorter bunch is worth as much as a 10 % smaller beam_loss
     - with max_net_bend, |sum of dipole angles| above it adds penalty_weight * (excess / max_net_bend)^2,
       like max_beam_size, so the optimizer keeps the lattice a linac! (before only the GA saw net bend)
     - with max_dispersion, |R16| (m) and |R26| (rad) above it add penalty_weight * (excess / max_dispersion)^2.
       R16, R26 are measured directly: a probe beam with delta + 1 is tracked along, and
       (probe - beam) centroid = (R16, R26) since the tracking is linear. default off.
     - bend_weight (m) adds bend_weight * bend_strength to the log loss: prefer small bends (less SR) default off.
     - tau_only: the exit loss is (sigma_tau / entrance sigma_tau)^2 alone, without beam_loss (benchmark). default off.
    """
    max_dispersion: float | None = None 
    bend_weight: float = 0.0
    tau_only: bool = False

    def __init__(
        self, iterations: int = 300, moments_only: bool = True, penalty_weight: float = 1e3,
        max_net_bend: float | None = None, max_dispersion: float | None = None, bend_weight: float = 0.0,
        tau_only: bool = False,
    ) -> None:
        """max_net_bend: limit (rad) on |sum of dipole angles|, None for no limit. Use the evaluator's.
        max_dispersion: limit on |R16| (m) and |R26| (rad) of the lattice, None for no limit.
        bend_weight: weight (m) of bend_strength in the log loss, 0 for none.
        tau_only: minimize the bunch length alone (no beam_loss)."""
        super().__init__(iterations, moments_only, penalty_weight)
        self.max_net_bend = max_net_bend
        self.max_dispersion = max_dispersion
        self.bend_weight = bend_weight
        self.tau_only = tau_only

    def optimize(
        self,
        lattice: cheetah.Segment,
        beam: cheetah.Beam,
        max_lattice_length: float,
        min_lattice_length: float = 0.0,
        max_beam_size: float | None = None,
    ) -> tuple[cheetah.Segment, float]:
        """Returns a optimized lattice and its exit loss."""
        lattice = with_chicane_dipoles(lattice) # chicane rect. dipoles with custom faces
        result = copy.deepcopy(lattice)
        lattice = copy.deepcopy(lattice).to(torch.float64)
        beam = (_moments(beam) if self.moments_only else copy.deepcopy(beam)).to(torch.float64)
        scale = loss_scale(beam)
        tau_scale = beam.sigma_tau.detach() # chicane
        if tau_scale.item() == 0.0:
            raise ValueError("The beam has no bunch length (sigma_tau = 0): load it with chicane.chirped_beam.")

        bounded = _BoundedParameters(lattice, max_lattice_length, min_lattice_length)
        variables = bounded.variables
        best_loss, best_variables = float("inf"), variables.detach().clone()
        best_exit_loss = float("inf")
        dipole_angles = _dipole_angles(lattice) # chicane
        dipole_lengths = torch.tensor( # chicane: fixed, only the angles are optimized
            [lattice.elements[int(name.split(".")[1])].length.item() for name in dipole_angles], dtype=torch.float64,
        )
        probe = None # chicane: dispersion probe, the beam's centroid with delta + 1
        if self.max_dispersion is not None:
            probe = _moments(beam)
            with torch.no_grad():
                probe.mu[..., 5] += 1.0

        # "elements.<i>.<param>"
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
            out_probe, extra = probe, torch.zeros((), dtype=torch.float64) # chicane
            for i, ele in enumerate(lattice.elements):
                params = {param: values[name] for name, param in per_element.get(i, [])}
                out = functional_call(ele, params, (out,))
                if out_probe is not None:
                    out_probe = functional_call(ele, params, (out_probe,))
                if max_beam_size is not None:
                    excess = torch.relu(_beam_extent(out) / max_beam_size - 1.0)
                    penalty = penalty + (excess ** 2).sum()

            # chicane: net-bend penalty
            if self.max_net_bend is not None and dipole_angles:
                net_bend = torch.stack([values[name] for name in dipole_angles]).sum()
                penalty = penalty + torch.relu(net_bend.abs() / self.max_net_bend - 1.0) ** 2

            # chicane: dispersion penalty, (R16, R26) from the probe
            if out_probe is not None:
                eta = torch.stack([out_probe.mu_x - out.mu_x, out_probe.mu_px - out.mu_px])
                extra = extra + self.penalty_weight * (torch.relu(eta.abs() / self.max_dispersion - 1.0) ** 2).sum()

            # chicane: small bends
            if self.bend_weight and dipole_angles:
                angles = torch.stack([values[name] for name in dipole_angles])
                extra = extra + self.bend_weight * (angles ** 2 / dipole_lengths).sum()

            # chicane: bunch length in the exit loss (product = sum of logs)
            exit_loss = (out.sigma_tau / tau_scale) ** 2
            if not self.tau_only:
                exit_loss = beam_loss(out, scale) * exit_loss
            loss = torch.log(exit_loss + 1e-30) + extra + self.penalty_weight * penalty
            loss.backward()
            # the line search can end on a worse point than one it already visited
            if loss.item() < best_loss:
                best_loss, best_variables = loss.item(), variables.detach().clone()
                best_exit_loss = (exit_loss * torch.exp(extra)).item() # chicane: = exit_loss with both off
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


@dataclass(frozen=True)
class ChicaneEvaluator(LatticeEvaluator):
    """LatticeEvaluator whose results also have CHICANE_OBSERVABLES.
    Needs a ChicaneOptimization with the same max_net_bend, and a chirped beam from chirped_beam."""

    def __post_init__(self):
        if not isinstance(self.optimizer, ChicaneOptimization):
            raise TypeError("ChicaneEvaluator needs a ChicaneOptimization.")
        if self.optimizer.max_net_bend != self.max_net_bend:
            raise ValueError(f"max_net_bend differs: evaluator {self.max_net_bend}, optimizer {self.optimizer.max_net_bend}.")

    def _evaluate(self, genome: Sequence[Gene]) -> dict:
        result = super()._evaluate(genome)
        with torch.no_grad():
            exit_beam = result["lattice"].track(self.beam)
        result["sigma_tau"] = abs(exit_beam.sigma_tau.item())
        result["projected_emittance_x"] = exit_beam.projected_emittance_x.item()
        result["bend_strength"] = bend_strength(result["lattice"])
        with torch.no_grad():
            R = result["lattice"].first_order_transfer_map(self.beam.energy, self.beam.species)
        result["dispersion_x"], result["dispersion_px"] = abs(R[0, 5].item()), abs(R[1, 5].item())
        return result


class ChicaneProblem(LatticeProblem):
    """LatticeProblem with CHICANE_OBSERVABLES and pymoo log10 objectives."""

    def __init__(
        self,
        n_genes: int,
        genes: Sequence[Gene],
        evaluator: ChicaneEvaluator,
        objectives: Sequence[str] = CHICANE_OBJECTIVES,
    ):
        if unknown := set(objectives) - set(CHICANE_OBSERVABLES):
            raise ValueError(f"Unknown objectives {unknown}, choose from {CHICANE_OBSERVABLES}.")
        
        super().__init__(n_genes, genes, evaluator, objectives=[OBSERVABLES[0]] * len(objectives))
        self.objectives = list(objectives)

    def _evaluate(self, X, out, *args, **kwargs):
        super()._evaluate(X, out, *args, **kwargs)
        out["F"] = np.log10(out["F"]) # F is already >= OBJECTIVE_FLOOR > 0 (a failed evaluation stays inf)


class ChicaneGenerationLog(GenerationLog):
    """GenerationLog that stores the population's objectives in metres again so analysis.py works unchanged."""

    def notify(self, algorithm):
        super().notify(algorithm)
        self.data["F"][-1] = 10.0 ** self.data["F"][-1]
