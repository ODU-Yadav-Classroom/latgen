"""subclass of NSGA2Generator to support custom initial populations
    *   without this, the generator creates the initial population  
        from a uniform distribution of continuous real numbers.

"""
from xopt.generators.ga.nsga2 import NSGA2Generator
from pydantic import Field


class SeededNSGA2Generator(NSGA2Generator):
    """subclass of NSGA2Generator to take a custom initial population
    """
    initial_population: list[list[float]] = Field(default_factory=list) # same type as Xopt source

    def _generate(self, n_candidates: int) -> list[dict]:
        if self.initial_population: # will only be True during initial pop generation
            if n_candidates > len(self.initial_population):
                raise ValueError(
                    "Requested more candidates than remain in initial_population."
                )

            rows = self.initial_population[:n_candidates]
            self.initial_population = self.initial_population[n_candidates:] # this makes it empty for future runs

            candidates = [ # same logic as parent
                dict(zip(self.vocs.variable_names, individual))
                for individual in rows
            ]

            self._logger.debug( # similar logic as parent
                f"loaded {n_candidates} initial candidates out of {len(self.initial_population)} initial candidates."
                f"(no population exists yet)"
            )
            
            for cand in candidates: # same logic as parent
                cand["xopt_parent_generation"] = self.n_generations
                cand["xopt_candidate_idx"] = self.n_candidates
                self.n_candidates += 1

            return candidates

        if not self.pop:
            raise RuntimeError(
                "The initial population has been exhausted before Xopt "
                "formed an evaluated population."
            )

        return super()._generate(n_candidates)
