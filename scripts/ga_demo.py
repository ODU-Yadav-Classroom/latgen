"""demo script for running latgen GA with defualt Xopt mutation/crossover operators. 
comfirmed that it runs, haven't checked the output data thoroughly yet (and whether the final outputs make sense)
"""

import torch
import cheetah
from distgen import Generator
from xopt.generators.ga.operators import SimulatedBinaryCrossover, PolynomialMutation

from latgen.optim.gradient import GradientOptimization
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.genes import Element
from latgen.ga.xopt import LatgenXoptGeneticAlgorithm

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
        generations: int,
        genome_length: int,
        population_size: int,
        optim_epochs: int, 
        input_beam: cheetah.ParticleBeam, 
        output_dir: str,
        mutation_probability: float | None=None, 
    ):
    # config settings for genomes with max lattice length 10 meters.
    genome_config = LatgenGenomeConfig(
        genome_length=genome_length,
        allowed_genes=[Element.D, Element.B, Element.Q],
        max_lattice_length=10.0,
        input_beam=input_beam,
    )

    # config settings for gradient optim
    optim = GradientOptimization(epochs=optim_epochs)

    # config settings for mutation/crossover operators
    crossover = SimulatedBinaryCrossover()
    mutation = PolynomialMutation(pm=mutation_probability)

    # genetic algorithm object
    xopt_ga = LatgenXoptGeneticAlgorithm(
        epochs=generations,
        genome_config=genome_config,
        optimizer=optim,
        crossover=crossover,
        mutation=mutation,
        output_dir=output_dir,
        population_size=population_size,
    )
    
    return xopt_ga

if __name__ == "__main__":
    import sys
    distgen_input = sys.argv[1]
    output_dir = sys.argv[2]

    beam = input_beam(distgen_input)
    
    latgen_ga = ga_configure(
        generations=100, 
        genome_length=10,
        population_size=15,
        mutation_probability=0.1,
        optim_epochs=30, 
        input_beam=beam, 
        output_dir=output_dir,
    )
    latgen_ga.run_ga(checkpoint_freq=1, deduplicate_output=True)
