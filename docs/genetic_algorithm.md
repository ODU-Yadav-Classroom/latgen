# Quick Reference Guide for Genetic Algorithm (GA)
Dev notes:
* *Genome*: Since Xopt's NSGA-II takes genomes as a sequence of floats, I've casted unique float IDs to each element type via the python class `Element` (it just makes it easier to read the code). 
 - This means the initial population will simply look like `[[1.0, 2.0, 2.0,...], [3.0, 2.0,...], ...]`
* *Genome to lattice*: Within the evaluation layer, the genome gets converted into a cheetah segment. See the section on genome and lattice.

## Quick Run
Follow the script `ga_demo.py` to see the workflow.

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
