# Quick Reference Guide for Genetic Algorithm (GA)
Dev notes:
* *Genome*: Since Xopt's NSGA-II takes genomes as a sequence of floats, I've casted unique float IDs to each element type via the python class `Element` (it just makes it easier to read the code). 
 - This means the initial population will simply look like `[[1.0, 2.0, 2.0,...], [3.0, 2.0,...], ...]`
* *Genome to lattice*: Within the evaluation layer, the genome gets converted into a cheetah segment. See the section on genome and lattice.

## Test Single Genome and Initial Population
How to generate a single genome for testing. Currently supports Dipole (ID: 1.0), Quadrupole (ID: 2.0), and Dipole (ID: 3.0).
Note that `generate_lattice()` casts random values to each element type within the defined constraints.

```
from src.elements import Element # readable ID mapping
from src.genome import random_genome, create_initial_population
from src.lattice import generate_lattice 

# setup
genome_length = 10
allowed_genes = [Element.D, Element.Q, Element.B]
max_lattice_length = 10.0
gamma_ref = 10.0
init_pop_size = 100
seed = 42

# rng
rng = np.random.default_rng(seed)

# generate a genome of length 10
genome = random_genome(genome_length, allowed_genes, rng)
print(genome)

# convert genome into cheetah segment and verify that it works
segment, genome = generate_lattice(genome, max_lattice_length, gamma_ref, seed=seed)
print(segment.element_names)
```

If this works, now generate a initial population for GA
```
init_pop = create_initial_population(
    init_pop_size, 
    genome_length, 
    allowed_types, 
    seed=seed)
```
Now we can cast this into our GA.

## Genetic Algorithm
Use Xopt's `NSGA2Generator`. According to GitHub copilot, this is what the source code for version 2.7.0 does:
1. `generator.generate(n_candidates)` is called.
2. If de-duplication is enabled, Xopt wraps generation in a duplicate-removal loop.
3. `NSGA2Generator._generate()` checks whether `self.pop` exists: If no population exists, it samples each variable with `np.random.uniform`. If a population exists, it creates offspring using selection, crossover, and mutation.
4. The evaluated candidates are passed back through `generator.add_data(...)`.
5. Evaluated individuals are stored in `child`.
6. Once at least `population_size` evaluated individuals are available, Xopt: 
 - Adds them to pop. 
 - Ranks them using non-dominated sorting and crowding distance.
 - Keeps the best `population_size` individuals.
7. Future generations are made from that evaluated population.

Since we want only discrete, specific ID values for our genes (and not a uniform sample), we'll have to define our own initial population. This is handled in `custom_ngsa2.py`

```
generator_pop_size = 50

initial_population = create_initial_population(
    pop_size=generator_pop_size,
    genome_length=genome_length,
    allowed_genes=allowed_genes,
)

generator = SeededNSGA2Generator(
    vocs=vocs,
    population_size=generator_pop_size,
    initial_population=initial_population,
)
```