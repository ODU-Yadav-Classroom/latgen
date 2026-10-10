"""Tests for latgen.ga.xopt"""

import pytest
from xopt.generators.ga.operators import DummyCrossover, DummyMutation

from latgen.optim.gradient import GradientOptimization, BEAM_OBSERVABLES
from latgen.ga.xopt import LatgenXoptGeneticAlgorithm


def fake_evaluate_genome(inputs, genome_config, beam, optimizer):
    metadata = {"dummy": True}
    return {name: 0.0 for name in BEAM_OBSERVABLES} | metadata


@pytest.fixture
def genetic_algorithm(genome_config):
    return LatgenXoptGeneticAlgorithm(
        epochs=1,
        output_dir=None,
        genome_config=genome_config,
        optimizer=GradientOptimization(epochs=1),
        crossover=DummyCrossover(),
        mutation=DummyMutation(),
        population_size=2,
    )


def test_xopt_vocs_uses_genome_variables_and_objectives(genetic_algorithm):
    vocs = genetic_algorithm.xopt_vocs

    assert vocs.variable_names == ["gene_0", "gene_1", "gene_2", "gene_3", "gene_4"]
    assert vocs.variables == {
        name: tuple(bounds)
        for name, bounds in genetic_algorithm.genome_config.xopt_variables.items()
    }
    assert set(vocs.objective_names) == set(BEAM_OBSERVABLES)
    assert vocs.constants == {}


def test_xopt_evaluator_has_correct_settings(genetic_algorithm):
    evaluator = genetic_algorithm.xopt_evaluator

    assert evaluator.max_workers == genetic_algorithm.pop_size
    assert evaluator.function == genetic_algorithm.evaluate_genome
    assert evaluator.function_kwargs == {
        "genome_config": genetic_algorithm.genome_config,
        "beam": genetic_algorithm.genome_config.input_beam,
        "optimizer": genetic_algorithm.optimizer,
    }


def test_run_ga_creates_and_runs_xopt_problem(genetic_algorithm, monkeypatch):
    monkeypatch.setattr(
        LatgenXoptGeneticAlgorithm,
        "evaluate_genome",
        staticmethod(fake_evaluate_genome),
    )

    xopt_ga = genetic_algorithm.run_ga(
        checkpoint_freq=-1, # no checkpoint
        deduplicate_output=False,
    )

    assert xopt_ga.generator.population_size == genetic_algorithm.pop_size
    assert xopt_ga.generator.n_generations == 1
    assert len(xopt_ga.generator.pop) == genetic_algorithm.pop_size
    assert len(xopt_ga.data) == genetic_algorithm.pop_size
    assert xopt_ga.data.loc[0, "dummy"] # check that metadata is being saved