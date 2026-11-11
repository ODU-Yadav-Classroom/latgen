"""Tests for latgen.api"""

import json

import cheetah  # type: ignore
import pytest
import torch

from latgen.api import DesignSession


@pytest.fixture
def session(beam) -> DesignSession:
    # small, but with enough distinct genomes (2^5) that deduplication never runs dry
    return DesignSession(
        beam,
        genome_length=5,
        max_lattice_length=10.0,
        population_size=4,
        restarts=1,
        iterations=20,
        max_generations=3,
    )


def test_run_steps_and_respects_budget(session):
    report = session.run(1)
    assert report.generation == 1
    assert report.generations_left == 2
    assert not report.budget_exhausted

    report = session.run(10)  # capped at the 2 generations left
    assert report.generation == 3
    assert report.budget_exhausted

    text = report.to_text()
    assert "Generation 3" in text
    assert "budget_exhausted=True" in text
    assert "Progress (last" in text


def test_unknown_element_letter_is_rejected(beam):
    with pytest.raises(ValueError):
        DesignSession(beam, genome_length=2, max_lattice_length=10.0, allowed_elements=("Q", "X"))


def test_export_reproduces_reported_spot_size(session, beam, tmp_path):
    session.run(1)
    paths = session.export(tmp_path)

    lattice = cheetah.Segment.from_lattice_json(paths["lattice"])
    with open(paths["summary"]) as f:
        summary = json.load(f)

    with torch.no_grad():
        out = lattice.track(beam)
    spot_size = torch.hypot(out.sigma_x, out.sigma_y).item()
    assert spot_size == pytest.approx(summary["spot_size_m"], rel=1e-3)


def test_small_genome_space_does_not_hang(beam):
    # 2^3 = 8 genomes, fewer than population_size * max_generations: with Xopt's
    # deduplication on, the second generation would loop forever looking for unseen genomes
    session = DesignSession(
        beam,
        genome_length=3,
        max_lattice_length=10.0,
        population_size=4,
        restarts=1,
        iterations=20,
        max_generations=4,
    )
    assert not session.deduplicate
    assert session.run(4).generation == 4
