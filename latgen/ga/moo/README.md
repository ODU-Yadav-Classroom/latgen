# latgen.ga.moo: pymoo NSGA-II lattice search

A replacement for the Xopt GA in `latgen/ga/` (left unchanged, since existing scripts depend on it). NSGA-II searches over lattice layouts (genomes). Each genome is scored by an inner L-BFGS optimization of its element settings, and the optimized exit beam values are the genome's fitness.

Run it with `scripts/moo_run.py`. Outputs go to `.local/moo_runs/<run_name>/`.

```bash
# cheap local check (~20 s on 4 cores)
python scripts/moo_run.py templates/distgen30MeV.yaml smoke --pop-size 10 --n-gen 6 --restarts 1 --iterations 50
# full run (defaults: 50 genomes x 100 generations, 8 restarts x 300 iterations) - use NERSC
python scripts/moo_run.py templates/distgen30MeV.yaml full
# continue a run to 150 generations in total
python scripts/moo_run.py templates/distgen30MeV.yaml full --resume --n-gen 150
```

## Files

| File | Contents |
|---|---|
| `genes.py` | `Gene` enum: `Q` (quadrupole), `B` (dipole), `C` (combined corrector). Drifts are not genes. |
| `consts.py` | Shared constants: `OBSERVABLES`, element lengths, `MIN_DRIFT_LENGTH`, physical magnet limits, `OBJECTIVE_FLOOR`, `BEAM_SIZE_TOLERANCE`. |
| `lattice.py` | `build_lattice()`: genome → float64 cheetah lattice with seeded random start values (drift lengths, element strengths). `fits()`. |
| `problem.py` | `LatticeEvaluator` (fitness of one genome) and `LatticeProblem` (the pymoo problem, with a cache of every result). `DEFAULT_OBJECTIVES`; private helpers `_genome_seed`, `_beam_observables`, `_net_bend`, `_rigidity`. |
| `operators.py` | `LatticeSampling` (uniform random genes) and `LatticeRepair` (fits genomes into `max_lattice_length`). |
| `nsga2.py` | `setup_nsga2()`, `run_nsga2()` (checkpoints every generation), `load_checkpoint()`, `GenerationLog`. |
| `analysis.py` | `evaluations()` (table of all evaluated genomes), `hypervolumes()`, `plot_generations()`. |

## How a generation runs in pymoo

```
initial: LatticeSampling → LatticeRepair → remove duplicates → evaluate
each generation:
  binary tournament → TwoPointCrossover → ChoiceRandomMutation → LatticeRepair
  → remove duplicates (vs. population and other offspring) → evaluate
  → RankAndCrowding survival (feasible first, then Pareto rank, then crowding distance)
evaluate: cached genomes are looked up; only new ones are optimized (in parallel)
```

## Design

### Genome representation
- **A genome is `n_genes` slots, each a `Choice` over the allowed `Gene`s.** pymoo stores genomes as numpy object arrays of `Gene` members.
- **`Gene` is a plain `Enum` with string values. 
- **Genome length is fixed.** Variable-length genomes were considered and dropped. More quadrupoles nearly always give a better spot, so without a cost per element, genomes would drift to the maximum length anyway.
- **The lattice is built during evaluation, not stored in the genome.** Crossover, mutation and duplicate checks need cheap, comparable genes. The lattice is a deterministic function of the genome, and each restart needs a fresh copy. The *optimized* lattice is kept with each result.

### Physical limits (`consts.py`, applied in `lattice.py`)
Limits are physical quantities, converted to optics strengths with the beam rigidity Bρ = p0c / c. They therefore hold at any beam energy.

| Element | Length | Limit | At 30 MeV (Bρ = 0.100 T m) |
|---|---|---|---|
| Quadrupole | 0.05 m | gradient 20 T/m (iron quad, pole tip ~0.3–0.5 T at a 15–25 mm bore) | \|k1\| ≤ 200 1/m² |
| Dipole | 0.10 m | field 1.0 T | \|angle\| ≤ 1.0 rad |
| Corrector | 0.05 m | 5e-4 T m per plane | \|kick\| ≤ 5 mrad |
| Drift | free | ≥ `min_drift_length` (0.1 m); total lattice ≤ `max_lattice_length` | |


### Evaluation (`problem.py`)
- **`LatticeEvaluator`** runs `BoundedOptimization` (L-BFGS inside the bounds, float64, moments only) from `restarts` seeded starting points. It keeps the best feasible restart (lowest loss), or else the one with the least total constraint violation.
- **Defaults: `restarts=8`, 300 iterations.** This is the smallest setting that evaluated all test lattices consistently (`/dev_notes/check_evaluator/results.md`).
- **One `seed`** seeds both the GA (`setup_nsga2`) and every genome's starting points (`_genome_seed`), so a run is reproducible. `seed=None` makes everything random. `setup_nsga2(seed=...)` (`moo_run.py --ga-seed`) seeds the GA on its own, so GA runs with different seeds share the same fitness for every genome.
- **Caching:** every result is stored in `LatticeProblem.evaluations`, keyed by genome. A genome that returns in a later generation is never optimized again. pymoo itself only removes duplicates within the current population and offspring.
- **Objectives:** absolute exit values, raised to at least `OBJECTIVE_FLOOR = 1e-8` m. Smaller differences are numerical noise and must not decide Pareto dominance. Raw values stay in `evaluations.csv`.
- **Constraints** (pymoo `G ≤ 0`, each normalized by its limit; `LatticeEvaluator.violations`):
  - **Beam size:** `max_beam_size_reached / (max_beam_size · 1.01) − 1`, i.e. the rms distance from the axis at every element exit.
  - **Net bend:** `|net_bend| / max_net_bend − 1`, where `net_bend` is the sum of the dipole angles. This keeps the beamline straight (exit parallel to the entrance; an offset, as in a dogleg, is allowed). It is optional and off by default: turn it on with e.g. `--max-net-bend 1e-3` (rad). Only the GA sees this constraint for now (not the inner optimizer) so a genome with dipoles is feasible only if its optimized angles happen to cancel.
  - `min_lattice_length` needs no constraint, because `BoundedOptimization` keeps the length inside its bounds by construction.

### Objectives
- **Default: `sigma_x sigma_y centroid`** (`DEFAULT_OBJECTIVES` in `problem.py`). Choose any subset of `OBSERVABLES` (`mu_x sigma_x mu_y sigma_y spot_size centroid`) with `--objectives`.
- `spot_size = hypot(sigma_x, sigma_y)` collapses the σx-vs-σy trade-off in quadrupoles into one compromise, so it is better to keep σx and σy separate.
- `centroid = hypot(mu_x, mu_y)` merges the two centroids. Unlike spot size, these barely conflict with each other or with the beam sizes, because the correctors steer the centroid almost independently of the optics.

### Repair (`operators.py`)
- `LatticeRepair(replacement)` swaps randomly chosen elements longer than `replacement` (default `Gene.C`) for it, until the genome fits `max_lattice_length`.
- `setup_nsga2` checks up front that a genome made entirely of the replacement fits, which guarantees the repair ends.
- At current lengths (5 genes, ≤ 0.2 m each with drifts, 10 m allowed) it never triggers.

### Outputs and checkpoints
- **`checkpoint.pkl`:** the whole algorithm, written after every generation through a temporary file, so a killed run keeps its last checkpoint. It includes the population, random state, `evaluations` cache and `GenerationLog`. `LatticeProblem.map_fn` (the process pool) is excluded via pymoo's `exclude_from_serialization` and attached again by `run_nsga2`.
- **`evaluations.csv`:** one row per evaluated genome, in evaluation order. It has the raw exit values, `max_beam_size`, `net_bend`, `lattice_length`, and every optimized setting as `<element>.<parameter>`.
- **`generations.png`:** per generation, the feasible Pareto front size (vs. population size), new genomes evaluated, hypervolume, share of feasible genomes, and share of each gene.
  - Hypervolume is computed on log10 objectives inside a fixed box per objective, from `OBJECTIVE_FLOOR` (1e-8 m) to `HV_REFERENCE` (1e-2 m, in `consts.py`), and divided by the box volume. It is the dominated share of that box (0–1), so it is comparable across runs, seeds and numbers of objectives. Points worse than 1 cm in any objective add nothing; with the default `max_beam_size` (5 mm) no feasible point is.

## How pymoo behaves (findings)

- **Duplicates:**
  - Offspring are compared with the current population and with each other. pymoo keeps generating (up to 100 tries) until it has enough unique offspring.
  - Earlier generations are not checked, hence our cache.
  - The default `DefaultDuplicateElimination` needs numeric distances, so we use `ElementwiseDuplicateElimination` with gene-by-gene equality.
- **The initial sample is deduplicated but not refilled**, so generation 1 can be smaller than `pop_size`.
- **`ChoiceRandomMutation` can redraw the current gene.** This is unlike how I had my custom mutation operator set up for Xopt.
- **`TwoPointCrossover`** picks cut points in 1..n−1 and swaps the middle chunk. Crossover is applied to 90 % of matings (pymoo's default `prob=0.9`).
- **Population averages of an objective are not a progress measure.** NSGA-II keeps the population spread along the front, so an objective's average can rise while the front improves. The best value of each objective cannot get worse.
- **Hypervolume can dip.** Once the front is larger than `pop_size`, survival truncates it by crowding distance and can drop non-dominated points. 
- **Many objectives weaken NSGA-II.** The more objectives, the more likely a genome is to be non-dominated. In the smoke runs the whole population was on the front by generation 3, after which selection runs on crowding distance (spread) instead of dominance (quality). NSGA-III (reference directions) is designed for this case and should be a small change in `setup_nsga2`to implement.

## Findings from smoke runs

These come from tiny runs (≤ 10 genomes × ≤ 8 generations, 1 restart, 50 iterations). They are not results.
- **Without the net-bend constraint:** A sector dipole focuses horizontally with strength 1/ρ². At the 1 rad / 0.1 m limit, ρ = 0.1 m, so it focuses about as strongly as a quad at its limit (integrated 10 1/m). Several front genomes contained dipoles.
- **With the net-bend constraint (1 mrad): dipoles disappear.** In a 10 × 6 run, the dipole share fell from 0.38 to 0 by generation 5, and the feasible share rose from 0.2 to 1. None of the 36 dipole genomes evaluated was straight (|net bend| 0.27–1.7 rad), because the inner optimizer has no reason to cancel the angles.
- **The front saturates at the population size within ~3 generations** with 3–4 objectives (see "Many objectives" above).
- **Cost:** about 1.8 s per 300-iteration restart for a 6-element genome on a laptop. A full run (8 restarts) is about 15 s per new genome, so up to ~20 CPU-hours for 50 × 100 if all genomes were new.

## Settings: what costs time and what to cut (according to Claude)

Cost ≈ unique genomes evaluated × restarts × iterations × genome length / workers.

| Order | Setting | Advice |
|---|---|---|
| Increase | `--workers` | Free speed-up. Use every core; a `pop_size` near the worker count wastes nothing. |
| Keep | `--iterations 300` | 100 is clearly worse with ≥ 4 restarts; more than 300 doesn't help. |
| Keep | `moments_only=True` | Exact for these elements, and much faster. |
| Cut 1st | `--restarts` 8 → 4 | Halves the cost; about 1 in 10 lattices with correctors may end up off-centre. Never go below 4. |
| Cut 2nd | `--n-gen` | Stop where hypervolume and new genomes per generation level off. |
| Cut 3rd | `--pop-size` | Less diversity. Keep it well above the expected front size. |
| Last | `--genome-length`, allowed genes | Changes the problem; the search space grows as k^length. |

## Compared with the Xopt version
- **Dropped:**
  - float gene IDs and their snapping (`decode_gene`, ±0.5 bounds, zero-padded variable names)
  - `SeededNSGA2Generator` and `refill_genes`
  - the custom `TwoPointCrossover` / `CategoricalMutation`
  - `GradientOptimization` (Adam did not converge, per `dev_notes/check_evaluator/results.md`)
  - `project_to_constraints`
  - the `lattice_length` constraint
  - `non_dominated_mask` (use `Result.opt`)
- **Kept, but self-contained here:** the lattice builder (plus physical limits), the joint drift-length draw (`_random_drift_lengths`), `MIN_DRIFT_LENGTH`, restarts with feasibility-first selection, and the `max_beam_size` constraint. `moo/` imports nothing from the Xopt code; it only uses `latgen/optim`.

## Tests

`tests/test_moo.py` runs in about a second. Most tests use `FakeEvaluator`, an instant stand-in for the optimizer whose objective values differ for every genome and objective, so a misaligned row or column fails the test.
- **`build_lattice`:** element order and names, fixed and minimum drift lengths, total length, magnet limits and metadata, float64, seeding, genomes that don't fit.
- **`LatticeProblem`:** `F` and `G` match each genome's result after pymoo's own processing (this test fails if `F` is returned as a list, the bug from the first smoke run), no `G` without constraints, each genome optimized only once, unknown objectives rejected.
- **`LatticeEvaluator`:** constraint values, net bend, and one real run (2 restarts × 5 L-BFGS iterations) for returned keys, float64, length limit and seeded reproducibility.
- **Operators:** sampling draws only allowed `Gene` members; repair always fits and only swaps longer genes for the replacement.
- **NSGA-II:** bad replacements rejected, no genome evaluated twice over a run, and resuming from a checkpoint gives the same population as an uninterrupted run.
- **Hypervolume:** normalized values at the corners and middle of the box; infeasible points ignored.