"""Tests for latgen.ga.custom_nsga2"""

import pytest
from xopt import VOCS

from latgen.ga.custom_nsga2 import SeededNSGA2Generator


@pytest.fixture
def vocs():
    return VOCS(
        variables={"gene_0": (0.0, 2.0), "gene_1": (0.0, 2.0)},
        objectives={"score": "MINIMIZE"},
    )

class TestGenerate:
    def test_returns_seeded_candidates_and_consumes_them(self, vocs):
        initial_population = [[0.0, 1.0], [2.0, 0.0]]
        generator = SeededNSGA2Generator(
            vocs=vocs,
            population_size=2,
            initial_population=initial_population,
            deduplicate_output=False,
        )

        candidates = generator._generate(2)

        assert candidates == [
            {
                "gene_0": 0.0,
                "gene_1": 1.0,
                "xopt_parent_generation": 0,
                "xopt_candidate_idx": 0,
            },
            {
                "gene_0": 2.0,
                "gene_1": 0.0,
                "xopt_parent_generation": 0,
                "xopt_candidate_idx": 1,
            },
        ]
        assert generator.initial_population == []
        assert generator.n_candidates == 2


    def test_rejects_request_larger_than_remaining_seeded_population(self, vocs):
        generator = SeededNSGA2Generator(
            vocs=vocs,
            population_size=2,
            initial_population=[[0.0, 1.0]],
            deduplicate_output=False,
        )

        with pytest.raises(
            ValueError,
            match="Requested more candidates than remain in initial_population",
        ):
            generator._generate(2)


    def test_does_not_default_uniform_sampling_before_population_exists(self, vocs):
        generator = SeededNSGA2Generator(
            vocs=vocs,
            population_size=1,
            initial_population=[[0.0, 1.0]],
            deduplicate_output=False,
        )

        generator._generate(1)

        with pytest.raises(
            RuntimeError,
            match="initial population has been exhausted",
        ):
            generator._generate(1)


    def test_generate_delegates_to_parent_after_population_exists(self, vocs, monkeypatch):
        generator = SeededNSGA2Generator(
            vocs=vocs,
            population_size=1,
            initial_population=[],
            deduplicate_output=False,
        )
        generator.pop = [{"gene_0": 0.0, "gene_1": 1.0, "score": 0.0}]
        expected = [{"gene_0": 1.0, "gene_1": 2.0}]

        def parent_generate(self, n_candidates):
            assert n_candidates == 1
            return expected

        monkeypatch.setattr(
            "xopt.generators.ga.nsga2.NSGA2Generator._generate",
            parent_generate,
        )

        assert generator._generate(1) == expected