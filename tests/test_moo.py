"""Tests for latgen.ga.moo"""

from dataclasses import dataclass, field

import cheetah
import numpy as np
import pytest
import torch

from latgen.ga.moo.analysis import (
    evaluations,
    hypervolumes,
    is_feasible,
    pareto_table,
    parse_genome,
    populations,
    save_report,
)
from latgen.ga.moo.consts import (
    ELEMENT_LENGTH,
    HV_REFERENCE,
    MAX_CORRECTOR_FIELD_INTEGRAL,
    MAX_DIPOLE_FIELD,
    MAX_QUAD_GRADIENT,
    MIN_DRIFT_LENGTH,
    OBJECTIVE_FLOOR,
)
from latgen.ga.moo.genes import Gene
from latgen.ga.moo.lattice import build_lattice, fits
from latgen.ga.moo.nsga2 import GenerationLog, load_checkpoint, run_nsga2, setup_nsga2
from latgen.ga.moo.operators import LatticeRepair, LatticeSampling
from latgen.ga.moo.problem import (
    LatticeEvaluator,
    LatticeProblem,
    _genome_seed,
    _net_bend,
)
from latgen.optim.bounded import BoundedOptimization
from pymoo.termination.max_gen import MaximumGenerationTermination

BRHO = 0.1 # T m, ~30 MeV electrons
MAX_LATTICE_LENGTH = 10.0
GENES = [Gene.B, Gene.C, Gene.Q]


def fake_result(genome) -> dict:
    """Distinct values for every genome and objective, so misaligned rows or columns show up."""
    code = sum(list(Gene).index(g) * 3**i for i, g in enumerate(genome)) # unique per genome
    n_dipoles = sum(g is Gene.B for g in genome)
    return {
        "mu_x": 0.0, "mu_y": 0.0, "spot_size": 0.0,
        "sigma_x": 1e-6 * (code + 1),
        "sigma_y": 1e-6 / (code + 1),
        "centroid": 1e-9 * (code % 7), # some below OBJECTIVE_FLOOR
        "max_beam_size": 1e-3 * (1 + n_dipoles),
        "net_bend": 0.1 * n_dipoles,
        "lattice": build_lattice(genome, MAX_LATTICE_LENGTH, BRHO, seed=0), # not optimized
    }


@dataclass(frozen=True)
class FakeEvaluator(LatticeEvaluator):
    """Instant stand-in for the optimizer: fake_result, and a log of every evaluated genome."""
    calls: list = field(default_factory=list)

    def __call__(self, genome) -> dict:
        self.calls.append(tuple(genome))
        return fake_result(genome)


def fake_problem(n_genes=4, genes=GENES, max_lattice_length=MAX_LATTICE_LENGTH, **limits) -> LatticeProblem:
    evaluator = FakeEvaluator(beam=None, optimizer=None, max_lattice_length=max_lattice_length, **limits)
    return LatticeProblem(n_genes, genes, evaluator)


def as_genomes(*genomes) -> np.ndarray:
    """pymoo's genome format: an object array of Gene."""
    return np.array([list(g) for g in genomes], dtype=object)


# ----- lattice.py -----

def test_build_lattice_layout():
    lattice = build_lattice([Gene.Q, Gene.B, Gene.C], MAX_LATTICE_LENGTH, BRHO, seed=0)

    assert [type(ele) for ele in lattice.elements] == [
        cheetah.Quadrupole, cheetah.Drift, cheetah.Dipole, cheetah.Drift, cheetah.CombinedCorrector, cheetah.Drift,
    ]
    assert lattice.element_names == [
        "ele_0_Quadrupole", "ele_1_Drift", "ele_2_Dipole", "ele_3_Drift", "ele_4_Corrector", "ele_5_Drift",
    ]


@pytest.mark.parametrize("seed", range(5))
def test_build_lattice_lengths(seed):
    genome = [Gene.Q, Gene.B, Gene.C, Gene.Q]
    lattice = build_lattice(genome, MAX_LATTICE_LENGTH, BRHO, seed=seed)

    magnets, drifts = lattice.elements[::2], lattice.elements[1::2]
    assert [ele.length.item() for ele in magnets] == pytest.approx([ELEMENT_LENGTH[g] for g in genome])
    assert all(ele.length.item() >= MIN_DRIFT_LENGTH for ele in drifts)
    assert lattice.length.item() <= MAX_LATTICE_LENGTH


@pytest.mark.parametrize("seed", range(5))
def test_build_lattice_bounds(seed):
    lattice = build_lattice([Gene.Q, Gene.B, Gene.C], MAX_LATTICE_LENGTH, BRHO, seed=seed)
    quad, dipole, corrector = lattice.elements[::2]

    max_k1 = MAX_QUAD_GRADIENT / BRHO
    assert quad.metadata["max_k1"] == pytest.approx(max_k1)
    assert abs(quad.k1.item()) <= max_k1

    max_bend = MAX_DIPOLE_FIELD * ELEMENT_LENGTH[Gene.B] / BRHO
    assert dipole.metadata["max_angle"] == pytest.approx(max_bend)
    assert abs(dipole.angle.item()) <= max_bend

    max_kick = MAX_CORRECTOR_FIELD_INTEGRAL / BRHO
    assert corrector.metadata["max_angle"] == pytest.approx(max_kick)
    assert abs(corrector.horizontal_angle.item()) <= max_kick
    assert abs(corrector.vertical_angle.item()) <= max_kick

    assert all(ele.metadata["min_length"] == MIN_DRIFT_LENGTH for ele in lattice.elements[1::2])


def test_build_lattice_float64():
    lattice = build_lattice([Gene.Q, Gene.B, Gene.C], MAX_LATTICE_LENGTH, BRHO, seed=0)

    parameters = dict(lattice.named_parameters())
    assert parameters # strengths and drift lengths are optimizable
    assert all(p.dtype == torch.float64 for p in parameters.values())
    assert all(ele.length.dtype == torch.float64 for ele in lattice.elements)


def test_build_lattice_seeded():
    def values(seed):
        lattice = build_lattice([Gene.Q, Gene.C, Gene.Q], MAX_LATTICE_LENGTH, BRHO, seed=seed)
        return [p.item() for p in lattice.parameters()]

    assert values(1) == values(1)
    assert values(1) != values(2)


def test_build_lattice_does_not_fit():
    with pytest.raises(ValueError, match="does not fit"):
        build_lattice([Gene.B] * 3, 0.5, BRHO)


def test_fits():
    genome = [Gene.Q, Gene.B]
    needed = ELEMENT_LENGTH[Gene.Q] + ELEMENT_LENGTH[Gene.B] + 2 * MIN_DRIFT_LENGTH
    assert fits(genome, needed)
    assert not fits(genome, needed - 1e-3)


# ----- problem.py -----

def test_genome_seed():
    genome = (Gene.Q, Gene.C)
    assert _genome_seed(genome, 0) == _genome_seed(genome, 0)
    assert _genome_seed(genome, 0) != _genome_seed(genome, 1)
    assert _genome_seed(genome, 0) != _genome_seed(genome, 0, restart=1)
    assert _genome_seed(genome, 0) != _genome_seed((Gene.C, Gene.Q), 0)
    assert _genome_seed(genome, None) is None


def test_net_bend():
    lattice = build_lattice([Gene.B, Gene.C, Gene.B, Gene.Q], MAX_LATTICE_LENGTH, BRHO, seed=0)
    first, _, second, _ = lattice.elements[::2]
    first.angle.data.fill_(0.3)
    second.angle.data.fill_(-0.1)

    assert _net_bend(lattice) == pytest.approx(0.2) # corrector kicks do not count


def test_violations():
    evaluator = FakeEvaluator(beam=None, optimizer=None, max_lattice_length=1.0, max_beam_size=1e-3, max_net_bend=1e-3)
    G = evaluator.violations({"max_beam_size": 1e-3 * 1.01, "net_bend": -2e-3}) # beam size at its tolerance

    assert evaluator.n_constraints == 3 # evaluation succeeded, beam size, net bend
    assert G == pytest.approx([0.0, 0.0, 1.0])
    assert evaluator.violations({"error": "RuntimeError: nan"}) == [1.0, 1.0, 1.0] # failed: infeasible


def test_unknown_objective():
    with pytest.raises(ValueError, match="Unknown objectives"):
        LatticeProblem(3, GENES, FakeEvaluator(beam=None, optimizer=None, max_lattice_length=1.0), ["emittance"])


def test_problem_F_and_G_match_results():
    problem = fake_problem(n_genes=3, max_beam_size=2e-3, max_net_bend=0.15)
    X = as_genomes(
        [Gene.Q, Gene.C, Gene.B], [Gene.C, Gene.C, Gene.C], [Gene.Q, Gene.C, Gene.B], [Gene.B, Gene.B, Gene.Q],
    )
    out = problem.evaluate(X, return_as_dictionary=True) # through pymoo, which reshapes F and G

    for x, f, g in zip(X, out["F"], out["G"]):
        expected = fake_result(x)
        assert f == pytest.approx([max(expected[name], OBJECTIVE_FLOOR) for name in problem.objectives])
        assert g == pytest.approx(problem.evaluator.violations(expected))


def test_problem_without_limits():
    problem = fake_problem(n_genes=2)
    out = {}
    problem._evaluate(as_genomes([Gene.Q, Gene.C]), out)

    assert problem.n_ieq_constr == 1 # only "the evaluation succeeded"
    assert out["G"].tolist() == [[0.0]]


@dataclass(frozen=True)
class FlakyEvaluator(LatticeEvaluator):
    """Fails on every genome that starts with a dipole, through LatticeEvaluator's own error handling."""

    def _evaluate(self, genome) -> dict:
        if genome[0] is Gene.B:
            raise RuntimeError("tracking gave nan")
        return fake_result(genome)


def test_failed_evaluation_does_not_stop_the_run(tmp_path):
    evaluator = FlakyEvaluator(beam=None, optimizer=None, max_lattice_length=MAX_LATTICE_LENGTH)
    problem = LatticeProblem(4, GENES, evaluator)
    with pytest.warns(UserWarning, match="tracking gave nan"):
        algorithm, _ = run(problem, 3, tmp_path / "checkpoint.pkl")

    failed = [g for g, r in problem.evaluations.items() if r["error"]]
    assert failed and all(g[0] is Gene.B for g in failed)
    assert problem.evaluations[failed[0]] == {"error": "RuntimeError: tracking gave nan"}
    assert not any(is_feasible(problem, problem.evaluations[g]) for g in failed)
    assert all(parse_genome(g)[0] is not Gene.B for g in pareto_table(algorithm)["genome"])
    assert evaluations(problem)["error"].notna().sum() == len(failed) # the failures are in evaluations.csv


def test_problem_caches_results():
    problem = fake_problem(n_genes=2)
    a, b, c = [Gene.Q, Gene.C], [Gene.C, Gene.Q], [Gene.B, Gene.Q]

    problem._evaluate(as_genomes(a, b, a), {})
    problem._evaluate(as_genomes(b, c), {})

    assert problem.evaluator.calls == [tuple(a), tuple(b), tuple(c)] # each genome optimized once
    assert set(problem.evaluations) == {tuple(a), tuple(b), tuple(c)}


def test_evaluator_returns_best_restart(beam):
    beam = beam.to(torch.float64)
    evaluator = LatticeEvaluator(
        beam=beam, optimizer=BoundedOptimization(iterations=5), max_lattice_length=2.0, restarts=2,
    )
    genome = (Gene.Q, Gene.C, Gene.Q)
    result = evaluator(genome)

    assert {"sigma_x", "sigma_y", "centroid", "max_beam_size", "net_bend", "lattice"} <= set(result)
    assert result["lattice"].length.item() <= 2.0
    assert all(p.dtype == torch.float64 for p in result["lattice"].parameters())
    assert evaluator(genome)["sigma_x"] == result["sigma_x"] # seeded: same genome, same fitness


# ----- operators.py -----

def test_sampling_draws_allowed_genes():
    problem = fake_problem(n_genes=5, genes=[Gene.C, Gene.Q])
    X = LatticeSampling()._do(problem, 200, random_state=np.random.default_rng(0))

    assert X.shape == (200, 5)
    assert {g for g in X.flat} == {Gene.C, Gene.Q} # Gene members (not strings), never B


def test_repair_fits_and_only_swaps_in_replacement():
    n_genes = 5
    # room for all C (or Q) but not for all B
    max_length = n_genes * (ELEMENT_LENGTH[Gene.C] + MIN_DRIFT_LENGTH) + 0.01
    problem = fake_problem(n_genes=n_genes, max_lattice_length=max_length)

    rng = np.random.default_rng(0)
    X = LatticeSampling()._do(problem, 100, random_state=rng)
    X[0] = Gene.B
    before = X.copy()
    after = LatticeRepair(Gene.C)._do(problem, X.copy(), random_state=rng)

    for x0, x1 in zip(before, after):
        assert fits(x1, max_length)
        changed = x0 != x1
        assert all(g is Gene.B for g in x0[changed]) # only elements longer than C are swapped
        assert all(g is Gene.C for g in x1[changed])
        if fits(x0, max_length):
            assert not changed.any()


# ----- nsga2.py -----

def test_setup_rejects_bad_replacement():
    with pytest.raises(ValueError, match="not one of the allowed genes"):
        setup_nsga2(fake_problem(genes=[Gene.B, Gene.Q]), replacement=Gene.C, verbose=False)

    tight = (ELEMENT_LENGTH[Gene.C] + MIN_DRIFT_LENGTH) * 4 - 0.01 # 4 x C does not fit
    with pytest.raises(ValueError, match="does not fit"):
        setup_nsga2(fake_problem(n_genes=4, max_lattice_length=tight), verbose=False)


def run(problem, n_gen, checkpoint):
    algorithm = setup_nsga2(problem, pop_size=8, n_gen=n_gen, verbose=False)
    return algorithm, run_nsga2(algorithm, checkpoint)


def test_run_never_reevaluates_a_genome(tmp_path):
    problem = fake_problem(max_beam_size=2.5e-3)
    algorithm, res = run(problem, 5, tmp_path / "checkpoint.pkl")

    calls = problem.evaluator.calls
    assert len(calls) == len(set(calls)) == len(problem.evaluations)
    assert len(algorithm.callback.data["X"]) == 5
    assert len(res.opt) > 0


def test_nsga3_uses_reference_directions(tmp_path):
    problem = fake_problem() # 3 objectives
    algorithm = setup_nsga2(problem, pop_size=8, n_gen=3, verbose=False, algorithm="nsga3")
    run_nsga2(algorithm, tmp_path / "checkpoint.pkl")

    assert type(algorithm).__name__ == "NSGA3"
    assert algorithm.ref_dirs.shape == (6, 3) # Das-Dennis, 2 partitions: the most that fit in 8
    assert len(algorithm.callback.data["X"]) == 3
    with pytest.raises(ValueError, match="nsga2"):
        setup_nsga2(fake_problem(), verbose=False, algorithm="spea2")


def test_resume_matches_uninterrupted_run(tmp_path):
    checkpoint = tmp_path / "checkpoint.pkl"
    run(fake_problem(), 3, checkpoint)

    resumed = load_checkpoint(checkpoint)
    resumed.termination = MaximumGenerationTermination(6)
    run_nsga2(resumed, checkpoint)

    uninterrupted, _ = run(fake_problem(), 6, tmp_path / "uninterrupted.pkl")

    assert len(resumed.callback.data["X"]) == 6
    assert (resumed.pop.get("X") == uninterrupted.pop.get("X")).all()
    assert resumed.problem.evaluations.keys() == uninterrupted.problem.evaluations.keys()


# ----- analysis.py -----

def test_hypervolumes_normalized():
    corner, reference = OBJECTIVE_FLOOR, HV_REFERENCE
    middle = np.sqrt(corner * reference) # halfway in log10
    log = GenerationLog()
    log.data["F"] = [np.array([[corner, corner]]), np.array([[reference, reference]]),
                     np.array([[middle, middle]]), np.array([[corner, corner]])]
    log.data["CV"] = [np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([1.0])]

    assert hypervolumes(log) == pytest.approx([1.0, 0.0, 0.25, 0.0]) # last: infeasible, ignored


def test_evaluations_generation(tmp_path):
    algorithm, _ = run(fake_problem(), 4, tmp_path / "checkpoint.pkl")
    table = evaluations(algorithm.problem, algorithm.callback)

    # cumulative count of genomes evaluated by each generation's end matches the log
    assert table["generation"].value_counts().sort_index().cumsum().tolist() == algorithm.callback.data["n_evaluated"]


def test_populations_match_log(tmp_path):
    algorithm, _ = run(fake_problem(max_beam_size=2.5e-3), 4, tmp_path / "checkpoint.pkl")
    pop, log = populations(algorithm), algorithm.callback

    for gen, (X, CV) in enumerate(zip(log.data["X"], log.data["CV"]), start=1):
        rows = pop[pop["generation"] == gen]
        assert [parse_genome(g) for g in rows["genome"]] == [tuple(x) for x in X]
        assert rows["feasible"].tolist() == (CV <= 0.0).tolist()


def test_pareto_table_is_feasible_front(tmp_path):
    algorithm, _ = run(fake_problem(max_beam_size=2.5e-3), 4, tmp_path / "checkpoint.pkl")
    problem = algorithm.problem
    table = pareto_table(algorithm)

    genomes = [parse_genome(g) for g in table["genome"]]
    assert {tuple(x) for x in algorithm.opt.get("X")} == set(genomes) # pymoo's own final front
    assert all(is_feasible(problem, problem.evaluations[g]) for g in genomes)
    assert [list(problem.evaluations)[i] for i in table["candidate_idx"]] == genomes
    assert table["spot_size"].is_monotonic_increasing


def test_save_report_writes_xopt_report_files(tmp_path, beam):
    problem = fake_problem(n_genes=3)
    problem.evaluator = FakeEvaluator(beam=beam.to(torch.float64), optimizer=None, max_lattice_length=MAX_LATTICE_LENGTH)
    algorithm, _ = run(problem, 2, tmp_path / "checkpoint.pkl")
    save_report(algorithm, tmp_path / "report", n_candidates=1)

    assert sorted(p.name for p in (tmp_path / "report").iterdir()) == [
        "best_centroid.json", "best_centroid_beam.png", "best_spot_size.json", "best_spot_size_beam.png",
        "candidate_0.png", "diversity.png", "gene_composition.png", "hypervolume.png",
        "objective_pairs.png", "objective_progress.png", "pareto.csv",
    ]
