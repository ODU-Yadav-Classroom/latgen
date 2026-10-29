from __future__ import annotations

import numpy as np
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling

from latgen.ga.moo.genes import Gene
from latgen.ga.moo.lattice import fits
from latgen.ga.moo.consts import ELEMENT_LENGTH


class LatticeSampling(Sampling):
    """Randomly draw gene uniformly from problem.genes."""

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        genes = np.array(problem.genes, dtype=object)
        return genes[random_state.integers(len(genes), size=(n_samples, problem.n_var))]


class LatticeRepair(Repair):
    """ Repair lattice to ensure that all fixed length elements fit inside max_lattice_length."""

    def __init__(self, replacement: Gene):
        super().__init__()
        self.replacement = replacement

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        evaluator = problem.evaluator
        for x in X:
            while not fits(x, evaluator.max_lattice_length, evaluator.min_drift_length):
                longer = [i for i, gene in enumerate(x) if ELEMENT_LENGTH[gene] > ELEMENT_LENGTH[self.replacement]]
                x[random_state.choice(longer)] = self.replacement
        return X
