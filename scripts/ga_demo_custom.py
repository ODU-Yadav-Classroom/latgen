"""demo script for running latgen GA with custom mutation/crossover operators. 
#TODO: confirm output
"""

import torch
import cheetah
from distgen import Generator

from latgen.optim.gradient import GradientOptimization
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.genes import Element
from latgen.ga.xopt import LatgenXoptGeneticAlgorithm
from latgen.ga.custom_nsga2 import TwoPointCrossover, CategoricalMutation

def input_beam(input_path: str) -> cheetah.ParticleBeam:
    gen = Generator(input_path)
    gen.run()
    pg = gen.particles

    beam = cheetah.ParticleBeam.from_openpmd_particlegroup(
        pg,
        energy=torch.tensor(pg["mean_energy"], dtype=torch.float32),
        dtype=torch.float32,
    )

    return beam

def ga_configure(
        ga_epochs: int,
        optim_epochs: int, 
        input_beam: cheetah.ParticleBeam, 
        output_dir: str,
        mutation_probability: float | None=None, 
        ):
    # config settings for length 5 genomes and max lattice length 10 meters.
    genome_config = LatgenGenomeConfig(
        genome_length=5,
        allowed_genes=[Element.D, Element.B, Element.Q],
        max_lattice_length=10.0,
        input_beam=input_beam,
    )

    # config settings for gradient optim
    optim = GradientOptimization(epochs=optim_epochs)

    # config settings for mutation/crossover operators
    crossover = TwoPointCrossover()
    mutation = CategoricalMutation(pm=mutation_probability, allowed_genes=genome_config.allowed_genes)

    # genetic algorithm object
    xopt_ga = LatgenXoptGeneticAlgorithm(
        epochs=ga_epochs,
        genome_config=genome_config,
        optimizer=optim,
        crossover=crossover,
        mutation=mutation,
        output_dir=output_dir,
        population_size=10,
    )

    return xopt_ga


if __name__ == "__main__":
    import sys
    distgen_input = sys.argv[1]
    output_dir = sys.argv[2]

    beam = input_beam(distgen_input)
    
    latgen_ga = ga_configure(
        ga_epochs=10, mutation_probability=0.1,
        optim_epochs=100, input_beam=beam, 
        output_dir=output_dir
    )
    latgen_ga.run_ga(checkpoint_freq=1, deduplicate_output=True)
    # best_cand_spot = latgen_ga.get_best_spot_size_candidate()
    # best_cand_cent = latgen_ga.get_best_centroid_candidate()


