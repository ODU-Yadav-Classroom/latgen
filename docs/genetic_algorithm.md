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
init_pop_size = 100

# generate a genome of length 10
genome = random_genome(genome_length, allowed_genes, seed=42)
print(genome)

# convert genome into cheetah segment and verify that it works
segment, genome = generate_lattice(genome, max_lattice_length=10.0, gamma_ref=10.0, seed=42)
print(segment.element_names)
```

If this works, now generate a initial population for GA
```
init_pop = create_initial_population(init_pop_size, genome_length, allowed_types)
```
Now we can cast this into our GA.

## Genetic Algorithm
