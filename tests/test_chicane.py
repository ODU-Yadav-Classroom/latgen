"""Tests for latgen.ga.moo.chicane"""

import cheetah
import numpy as np
import pytest
import torch
from torch.func import functional_call

from latgen.ga.moo.chicane import (
    ChicaneDipole,
    ChicaneEvaluator,
    ChicaneGenerationLog,
    ChicaneOptimization,
    ChicaneProblem,
    bend_strength,
    chirped_beam,
    with_chicane_dipoles,
)
from latgen.ga.moo.analysis import hypervolumes
from latgen.ga.moo.genes import Gene
from latgen.ga.moo.lattice import build_lattice
from latgen.ga.moo.nsga2 import setup_nsga2
from latgen.ga.moo.problem import _net_bend
from latgen.optim.bounded import BoundedOptimization

BRHO = 0.1 # T m, ~30 MeV electrons
CHIRP = 10.0 # 1/m


def t(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64)


@pytest.fixture
def beam() -> cheetah.ParameterBeam:
    """30 MeV moments beam with a 100 um bunch and a chirp of CHIRP (delta = CHIRP * tau)."""
    sigma_tau, sigma_p0 = 1e-4, 5e-4
    return cheetah.ParameterBeam.from_parameters(
        mu_x=t(2e-4), mu_y=t(2e-4), sigma_x=t(4e-4), sigma_y=t(4e-4), sigma_px=t(1.7e-3), sigma_py=t(1.7e-3),
        sigma_tau=t(sigma_tau), sigma_p=t(np.hypot(sigma_p0, CHIRP * sigma_tau)), cov_taup=t(CHIRP * sigma_tau**2),
        energy=t(30e6), dtype=torch.float64,
    )


def rect_dipole(angle: float) -> cheetah.Dipole:
    return cheetah.Dipole(t(0.1), angle=t(angle), dipole_e1=t(angle / 2), dipole_e2=t(angle / 2), dtype=torch.float64)


def chicane_dipole(angle: float) -> ChicaneDipole:
    return ChicaneDipole(t(0.1), angle=torch.nn.Parameter(t(angle)), dtype=torch.float64)


def test_chirped_beam_keeps_bunch_length_and_chirp():
    beam = chirped_beam("templates/distgen30MeV_chirped.yaml")
    assert beam.sigma_tau.item() == pytest.approx(1e-4, rel=0.05)
    assert beam.cov_taup.item() / beam.sigma_tau.item() ** 2 == pytest.approx(CHIRP, rel=0.01)


def test_chicane_dipole_faces_follow_the_angle(beam):
    dipole = chicane_dipole(0.2)
    assert dipole.dipole_e1.item() == dipole.dipole_e2.item() == pytest.approx(0.1)
    assert torch.allclose(dipole.track(beam).sigma_x, rect_dipole(0.2).track(beam).sigma_x)
    # functional_call (how the optimizer tracks) and an in-place change both move the faces
    moved = functional_call(dipole, {"angle": t(-0.3)}, (beam,))
    assert torch.allclose(moved.sigma_y, rect_dipole(-0.3).track(beam).sigma_y)
    with torch.no_grad():
        dipole.angle.fill_(-0.3)
    assert torch.allclose(dipole.track(beam).sigma_y, rect_dipole(-0.3).track(beam).sigma_y)


def test_with_chicane_dipoles_replaces_only_dipoles():
    lattice = build_lattice([Gene.B, Gene.Q, Gene.B], 3.0, BRHO, seed=0)
    converted = with_chicane_dipoles(lattice)
    types = [type(ele) for ele in converted.elements]
    assert types[0] is types[4] is ChicaneDipole and types[2] is cheetah.Quadrupole
    assert converted.elements[0].angle is lattice.elements[0].angle # shared parameter
    assert converted.elements[0].metadata == lattice.elements[0].metadata


def test_closed_chicane_compresses(beam):
    """B D B D B D B with faces at angle/2: dispersion closed, and the positive chirp compresses."""
    drift = lambda length: cheetah.Drift(t(length))
    lattice = cheetah.Segment([chicane_dipole(0.2), drift(1.0), chicane_dipole(-0.2), drift(0.5),
                               chicane_dipole(-0.2), drift(1.0), chicane_dipole(0.2)])
    R = lattice.first_order_transfer_map(beam.energy, beam.species)
    assert abs(R[0, 5].item()) < 1e-12 and abs(R[4, 1].item()) < 1e-12 and R[4, 5].item() < 0
    assert lattice.track(beam).sigma_tau.item() < 0.6 * beam.sigma_tau.item()


def test_bend_strength():
    lattice = cheetah.Segment([rect_dipole(0.2), cheetah.Drift(t(1.0)), rect_dipole(-0.1)])
    assert bend_strength(lattice) == pytest.approx((0.04 + 0.01) / 0.1)


def test_optimizer_keeps_the_line_straight(beam):
    lattice = build_lattice([Gene.B, Gene.B], 2.0, BRHO, seed=0)
    assert abs(_net_bend(lattice)) > 0.1 # random start is not straight
    result, loss = ChicaneOptimization(iterations=30, max_net_bend=1e-3).optimize(lattice, beam, 2.0)
    assert all(type(ele) is ChicaneDipole for ele in result.elements[::2])
    assert abs(_net_bend(result)) < 2e-3 and np.isfinite(loss)
    assert type(lattice.elements[0]) is cheetah.Dipole # input not changed


def lattice_dispersion(lattice, beam) -> tuple[float, float]:
    R = lattice.first_order_transfer_map(beam.energy, beam.species)
    return abs(R[0, 5].item()), abs(R[1, 5].item())


def test_optimizer_closes_the_dispersion(beam):
    """B Q B Q B: with max_dispersion, |R16| and |R26| end near or below it; without, they stay open."""
    lattice = build_lattice([Gene.B, Gene.Q, Gene.B, Gene.Q, Gene.B], 4.0, BRHO, seed=0)
    closed, _ = ChicaneOptimization(iterations=100, max_net_bend=1e-3, max_dispersion=1e-3).optimize(lattice, beam, 4.0)
    assert max(lattice_dispersion(closed, beam)) < 1.5e-3
    open_, _ = ChicaneOptimization(iterations=100, max_net_bend=1e-3).optimize(lattice, beam, 4.0)
    assert max(lattice_dispersion(open_, beam)) > 1e-2


def test_bend_weight_prefers_small_bends(beam):
    lattice = build_lattice([Gene.B, Gene.B, Gene.B, Gene.B], 4.0, BRHO, seed=0)
    plain, _ = ChicaneOptimization(iterations=100, max_net_bend=1e-3).optimize(lattice, beam, 4.0)
    small, _ = ChicaneOptimization(iterations=100, max_net_bend=1e-3, bend_weight=1.0).optimize(lattice, beam, 4.0)
    assert bend_strength(small) < bend_strength(plain)


def test_tau_only_minimizes_the_bunch_length_alone(beam):
    """B B B B with max_dispersion: tau_only compresses a closed chicane, and the exit loss is (tau / tau_in)^2 alone"""
    lattice = build_lattice([Gene.B, Gene.B, Gene.B, Gene.B], 4.0, BRHO, seed=0)
    optimizer = ChicaneOptimization(iterations=300, max_net_bend=1e-3, max_dispersion=1e-3, tau_only=True)
    result, loss = optimizer.optimize(lattice, beam, 4.0)
    ratio = result.track(beam).sigma_tau.abs().item() / beam.sigma_tau.item()
    assert ratio < 0.6 and loss == pytest.approx(ratio ** 2, rel=1e-2) # + the small dispersion penalty left
    assert max(lattice_dispersion(result, beam)) < 1.5e-3


def test_optimizer_needs_a_bunch_length(beam):
    """ie: a time-start distgen beam that was not drifted to z (every tau = 0)"""
    cov = beam.cov.clone()
    cov[4, :] = cov[:, 4] = 0.0
    flat = cheetah.ParameterBeam(mu=beam.mu, cov=cov, energy=beam.energy, dtype=torch.float64)
    with pytest.raises(ValueError, match="bunch length"):
        ChicaneOptimization(iterations=1).optimize(build_lattice([Gene.B], 1.0, BRHO, seed=0), flat, 1.0)


def make_evaluator(beam, **kwargs) -> ChicaneEvaluator:
    kwargs = dict(optimizer=ChicaneOptimization(iterations=5, max_net_bend=1e-3), max_net_bend=1e-3) | kwargs
    return ChicaneEvaluator(beam=beam, max_lattice_length=3.0, max_beam_size=5e-3, restarts=1, **kwargs)


def test_evaluator_results(beam):
    result = make_evaluator(beam)((Gene.B, Gene.Q, Gene.B))
    assert result["error"] is None
    exit_beam = result["lattice"].track(beam)
    assert result["sigma_tau"] == pytest.approx(abs(exit_beam.sigma_tau.item()))
    assert result["projected_emittance_x"] == pytest.approx(exit_beam.projected_emittance_x.item())
    assert result["bend_strength"] == pytest.approx(bend_strength(result["lattice"]))
    assert (result["dispersion_x"], result["dispersion_px"]) == pytest.approx(lattice_dispersion(result["lattice"], beam))


def test_evaluator_checks_its_optimizer(beam):
    with pytest.raises(TypeError):
        make_evaluator(beam, optimizer=BoundedOptimization(iterations=5))
    with pytest.raises(ValueError, match="max_net_bend"):
        make_evaluator(beam, max_net_bend=None)


def test_problem_objectives(beam):
    evaluator = make_evaluator(beam)
    problem = ChicaneProblem(3, [Gene.B, Gene.Q], evaluator, objectives=["sigma_x", "sigma_tau", "bend_strength"])
    assert problem.objectives == ["sigma_x", "sigma_tau", "bend_strength"] and problem.n_obj == 3
    with pytest.raises(ValueError, match="Unknown objectives"):
        ChicaneProblem(3, [Gene.B, Gene.Q], evaluator, objectives=["sigma_x", "bunch"])
    problem.map_fn = map
    X = np.array([[Gene.B, Gene.Q, Gene.B]], dtype=object)
    out = {}
    problem._evaluate(X, out)
    result = problem.evaluations[(Gene.B, Gene.Q, Gene.B)]
    # F columns follow the objectives, in log10
    assert out["F"][0, 1] == pytest.approx(np.log10(max(result["sigma_tau"], 1e-8)))
    assert out["F"][0, 2] == pytest.approx(np.log10(max(result["bend_strength"], 1e-8)))


@pytest.mark.parametrize("algorithm", ["nsga2", "nsga3"])
def test_ga_log_keeps_metres(beam, algorithm):
    """The GA sees log10 objectives; ChicaneGenerationLog stores metres, so analysis.py works unchanged."""
    problem = ChicaneProblem(3, [Gene.B, Gene.Q, Gene.C], make_evaluator(beam))
    ga = setup_nsga2(problem, pop_size=6, n_gen=2, seed=0, verbose=False, algorithm=algorithm)
    ga.callback = ChicaneGenerationLog()
    while ga.has_next():
        ga.next()
    log = ga.callback
    assert len(log.data["F"]) == 2
    for x, f in zip(ga.pop.get("X"), log.data["F"][-1]):
        result = problem.evaluations[tuple(x)]
        assert f == pytest.approx([max(result[name], 1e-8) for name in problem.objectives])
    assert np.all((hypervolumes(log) >= 0.0) & (hypervolumes(log) <= 1.0))
