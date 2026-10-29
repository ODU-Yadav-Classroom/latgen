# check_evaluator results: how many optimizer iterations/restarts give a consistent genome evaluation

Summary of `scripts/check_evaluator.py` runs (NERSC Perlmutter, 2026-10-28). The runs used commit `704ce5a` on branch `ga_testing`. The logs and plots were regenerated from the results with commit `2a89118`.
(Claude summarized the results, but I reviewed this document thoroughly.)

### Test genomes

| Name | Genome | Lattice |
|---|---|---|
| `two_corrector` | `[C, C]` | C-D-C-D |
| `fodo` | `[Q, Q]` | Q-D-Q-D |
| `double_fodo` | `[Q, Q, Q, Q]` | Q-D-Q-D-Q-D-Q-D |
| `double_fodo_2c` | `[C, Q, Q, C, Q, Q]` | C-D-Q-D-Q-D-C-D-Q-D-Q-D |

## Recommendation (Quick Results)

For `LatgenXoptGeneticAlgorithm.evaluate_genome`, use **`BoundedOptimization(iterations=300)` with `restarts=8`**. This is the only configuration tested where every trial of every test lattice is good: the GA objectives agree to within a factor of 10 across all 20 trials. (Keep in mind, however, that cost scales roughly linearly with restarts.)

- **More iterations past 300 do not help.**
  - See `convergence.png` inside `bounded/`. Results are flat from 300 to 1000 iterations.
- **Restarts reduce the spread across trials!**
  - Compare `convergence.png` for each `bounded_restarts/restarts*/`. More restarts give spreads below `1.0`.
- **Cheaper option:** `restarts=2` is as good as `restarts=4` here, at half the cost. At both, 90% of `double_fodo_2c` trials are good and the other lattices are 100%. 
- **`GradientOptimization` at `lr=1e-3` and `lr=1e-2` is very unstable.**
  - See `convergence.png` inside `adam_lr1e-3/`. Even after 1000 epochs, spreads are 1.3–2.6 decades on the GA objectives, and only 25–45% of trials are good.
  - See `convergence.png` inside `adam_lr1e-2/`. Better, but after 1000 epochs `double_fodo` and `double_fodo_2c` still have 2.0–2.3 decade spreads and only 40% and 75% of trials are good.
- **NOTE**
  - Results come from 4 small test genomes. Longer or more complex genomes may need more restarts.
  - The "good trials" column in the `.log` files show how often a trial is bad.

## What the script tests

- **Trials:** each test genome is evaluated `num_trials=20` times with `evaluate_genome`. Each trial `t` starts from a different random lattice, seeded by `genome_config.lattice_seed = t`.
- **Restarts:** with `restarts=N`, `evaluate_genome` optimizes N starting lattices per trial and keeps the lowest-loss one.
- **Observables:** the exit `mu_x`, `sigma_x`, `mu_y`, `sigma_y`, and the GA's default objectives `spot_size = hypot(sigma_x, sigma_y)` and `centroid = hypot(mu_x, mu_y)` (`--objectives spot-centroid` in `ga_run_analyze.py`).
- **Spread:** for each observable, `log10(max/min)` across the 20 trials, in decades. A spread of `1.0` means the largest and smallest result are a factor of 10 apart. Values below `floor = 1e-6 m` are clipped to the floor, so near-zero centroids count as equal.
- **Good trials:** the fraction of trials whose `spot_size` and `centroid` are both within `tol` decades (10×) of the best trial. Note with 20 trials, "100% good" only shows that bad trials are rarer than roughly 1 in 20.
- **Convergence criterion:** `spot_size` and `centroid` spreads are < `tol = 1` decade for every genome, holding at every larger iteration count swept. All trials are good when this holds.

### Common settings (all runs)

| Setting | Value |
|---|---|
| Beam | `templates/distgen30MeV.yaml` (30 MeV electrons, 10k particles, 0.2 mm offset, 0.4 mm rms size) |
| `max_lattice_length` | 10 m |
| `min_lattice_length` | 0 |
| `min_drift_length` | 0.05 m |
| `max_beam_size` | 5e-3 m (rms distance from axis at every element exit) |
| `num_trials` | 20 |
| `floor` | 1e-6 m |
| `tol` | 1 decade |


## Runs and files

All paths are relative to `dev_notes/check_evaluator/`. Each run folder contains:
- `convergence.log`: run settings; median, spread and good-trial fraction per genome/iteration count; and the "converged from" line
- `convergence.png`: `spot_size` and `centroid` only. Top row, median and min–max band across trials; bottom row, spread, with `tol` dashed

The per-trial results (`optim_values.csv`, `lattice_settings.csv`) are not committed. Rerun the commands under [Reproduce](#reproduce) to get them.

| Folder | Optimizer | Restarts | Iterations / epochs | Result |
|---|---|---|---|---|
| `adam_lr1e-3/` | Adam, lr=1e-3 | 1 | 10, 30, 100, 300, 1000 | not converged |
| `adam_lr1e-2/` | Adam, lr=1e-2 | 1 | 10, 30, 100, 300, 1000 | not converged |
| `bounded/` | L-BFGS (`BoundedOptimization`) | 1 | 10, 30, 100, 300, 1000 | not converged |
| `bounded_restarts/restarts1/` | L-BFGS | 1 | 100, 300 | not converged |
| `bounded_restarts/restarts2/` | L-BFGS | 2 | 100, 300 | not converged |
| `bounded_restarts/restarts4/` | L-BFGS | 4 | 100, 300 | not converged |
| `bounded_restarts/restarts8/` | L-BFGS | 8 | 100, 300 | **converged from 300** |

`restarts1` matches `bounded/` exactly at 100 and 300 iterations, because the seeds are deterministic.

## Results

### Restarts sweep (`bounded_restarts/`): at 300 iterations
- **Don't drop below 300 iterations.** At 100 iterations, `double_fodo_2c` has only 65–80% good trials at every restart count, including 8.
- **Restarts also improve the fitness itself, not just its consistency.** Median `double_fodo_2c` spot size drops 4× (8.0e-4 → 2.0e-4 m) from 1 to 8 restarts.
- **No trial in any run broke the beam-size limit.**

### Adam, lr=1e-3 and lr=1e-2 (`adam_lr1e-3/`, `adam_lr1e-2/`)
- Problems intrinsict to Adam:
  - **One learning rate will not suit all parameters.** The parameter scales differ by about 10⁴ (k1 up to ±50 1/m², drift lengths in metres, corrector kicks ±5e-3 rad).
  - **An earlier, unsaved local test** showed `lr=0.1` makes the corrector angles jump between their bounds every step.
  - `BoundedOptimization` avoids both problems.
- **Results are not monotonic in epochs.** `two_corrector` is 90% good at 30 epochs, but only 40–45% at 100 and 300 epochs.
- **Still worse than L-BFGS with 1 restart at 300 iterations** (see `bounded/`), which has 100% and 90% good trials on `double_fodo` and `double_fodo_2c`.

## Reproduce

```bash
# iteration sweep bounded
python scripts/check_evaluator.py --out OUT/bounded --optimizer bounded --epochs 10 30 100 300 1000 --num-trials 20

# iterations sweep adam
python scripts/check_evaluator.py --out OUT/adam_lr1e-2 --optimizer adam --lr 1e-2 --epochs 10 30 100 300 1000 --num-trials 20
python scripts/check_evaluator.py --out OUT/adam_lr1e-3 --optimizer adam --lr 1e-3 --epochs 10 30 100 300 1000 --num-trials 20

# restarts sweep (run one per N; N=8 took around ~15 min on one Perlmutter CPU task with 8 cores)
python scripts/check_evaluator.py --out OUT/restarts8 --optimizer bounded --restarts 8 --epochs 100 300 --num-trials 20
```

To redraw the plots and logs from an existing `optim_values.csv` without rerunning, use `add_objectives` and `report` from the script. This keeps the first line (run settings) of the old log:

```python
import sys, pandas as pd; from pathlib import Path
sys.path.insert(0, "scripts"); import check_evaluator as ce
d = Path("OUT/bounded")
df = ce.add_objectives(pd.read_csv(d / "optim_values.csv"))
ce.report(df, d, (d / "convergence.log").read_text().splitlines()[0], floor=1e-6, tol=1.0)
```

The collapsed-lattice counts and the outlier descriptions were found by inspecting `optim_values.csv` and `lattice_settings.csv` by hand. The script does not report them.
