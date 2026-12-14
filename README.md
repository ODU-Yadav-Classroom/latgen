# Lattice Generation

`latgen` searches for accelerator beam line layouts (lattices) that deliver a desired beam output.

This tool contains two levels:

* **Outer Loop: Genetic Algorithm.** Each candidate lattice is a *genome*, an ordered list of elements
  to manipulate. NSGA-II/NSGA-III evolves these genomes over several objectives,
  such as exit spot size and centroid.
* **Inner Loop: Gradient Optimization.** Each genome is built into a
  [Cheetah](https://github.com/desy-ml/cheetah) lattice. The element strengths and drift lengths
  are then tuned with bounded L-BFGS. The optimized exit beam
  determines the genome's fitness for the next population.

The input beam is generated with [distgen](https://github.com/ColwynGulliford/distgen) from a YAML
file. `templates/distgen30MeV.yaml` is a 30 $MeV$ example (and the default).

## Installation

### Local (Conda)

```bash
make            # create the `latgen` conda env and install environment.yaml
conda activate latgen
```

Run `make update` after changing `environment.yaml`.

### ODU HPC

* Load the Python module: `module load container_env pytorch-gpu/2.8.0`
* Set up the environment with the utility script: `make`. This creates it at `~/envs/latgen` via `crun`.
* Run commands inside the environment with `crun -p ~/envs/latgen ...`, for example
  `crun -p ~/envs/latgen python scripts/moo_run.py templates/distgen30MeV.yaml smoke`

## Running

All scripts take a distgen input YAML as their first argument. Run any script with `--help` to see
every option.

### PyMoo NSGA-II Search

```bash
# Quick local check
python scripts/moo_run.py templates/distgen30MeV.yaml smoke \
    --pop-size 10 --n-gen 6 --restarts 1 --optim-iterations 50

# Full run (10 genes, 20 m max length, 50 genomes x 100 generations, 8 restarts x 300 L-BFGS iterations)
python scripts/moo_run.py templates/distgen30MeV.yaml full

# Continue a run up to 150 generations in total
python scripts/moo_run.py templates/distgen30MeV.yaml full --resume --n-gen 150

# Rebuild the report from an existing run's checkpoint
python scripts/moo_run.py templates/distgen30MeV.yaml full --analyze-only
```

Outputs go to `.local/moo_runs/<run_name>/`: `settings.json`, `checkpoint.pkl`, `evaluations.csv`,
`populations.csv`, `generations.png`, and a `report/` folder. This report folder contains
plots, `pareto.csv`, and the best lattices found.
See [`latgen/ga/moo/README.md`](latgen/ga/moo/README.md) for the design.

### Brute-Force Benchmark

`scripts/moo_enumerate.py` evaluates every genome of a given length to find the true Pareto front.
It can then check how fast a GA run recovered that front:

```bash
python scripts/moo_enumerate.py templates/distgen30MeV.yaml enum6
python scripts/moo_run.py templates/distgen30MeV.yaml ga6 \
    --lookup .local/moo_runs/enum6/enumeration.pkl --pop-size 10 --n-gen 30
python scripts/moo_enumerate.py templates/distgen30MeV.yaml enum6 --compare .local/moo_runs/ga6
```

### Xopt GA (Original Implementation)

```bash
# GA with custom operators, plus an analysis report in <output_dir>/report/
python scripts/ga_run_analyze.py templates/distgen30MeV.yaml output
python scripts/ga_run_analyze.py templates/distgen30MeV.yaml output --analyze-only

# Minimal demos
python scripts/ga_demo.py templates/distgen30MeV.yaml output
python scripts/ga_demo_custom.py templates/distgen30MeV.yaml output
```

### Evaluator Convergence Check

`scripts/check_evaluator.py` measures how many optimizer iterations give consistent fitness values
for a fixed set of genomes. Results are in `dev_notes/check_evaluator/results.md`.

```bash
python scripts/check_evaluator.py --out .local/check_evaluator
```

## Development

Tasks are defined in `pyproject.toml` and run with [poethepoet](https://poethepoet.natn.io/):

```bash
poe test      # pytest with coverage
poe format    # ruff format + ruff check (with fix)
poe lint      # mypy + ruff check
```

## Project Layout

```
latgen/
├── latgen/                 # The Python package
│   ├── optim/              # Inner-loop lattice optimizers
│   └── ga/                 # Outer-loop genetic algorithms
├── scripts/                # Command-line entry points
├── templates/              # Distgen input beam definitions
├── ares/                   # ARES beamline reference lattice files
├── notebooks/              # Exploratory Jupyter notebooks
├── tests/                  # Pytest suite
├── docs/                   # Design notes (genetic algorithm reference)
├── dev_notes/              # Experiment logs and results
├── environment.yaml        # Conda environment
├── Makefile                # Conda environment setup
└── pyproject.toml          # Package metadata, dependencies, tool config
```
