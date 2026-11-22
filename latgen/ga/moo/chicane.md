# Chicane problem: findings and implementation

The question: given a bunch-compression objective, does the GA put dipoles in a chicane pattern on its own, and how does the result compare with a hand-built chicane?

Everything here is built **on top of** the straight-line `moo` code, which is unchanged. Deleting the files below returns the repo to the straight-line version.

| File | Contents |
|---|---|
| `latgen/ga/moo/chicane.py` | `chirped_beam`, `ChicaneDipole`, `with_chicane_dipoles`, `bend_strength`, `ChicaneOptimization`, `ChicaneEvaluator`, `ChicaneProblem` |
| `templates/distgen30MeV_chirped.yaml` | `distgen30MeV.yaml` plus a linear energy chirp |
| `templates/chicane_reference.json` | the hand-built chicane (cheetah lattice file), checked in `notebooks/chicane.ipynb` |
| `scripts/chicane_run.py` | run, resume or re-analyze a chicane GA run (same outputs as `moo_run.py`, plus `best_sigma_tau`) |
| `tests/test_chicane.py` | 10 tests, about 1 s |

```bash
# cheap local check (~25 s on 4 cores)
python scripts/chicane_run.py templates/distgen30MeV_chirped.yaml smoke --n-genes 6 --pop-size 8 --n-gen 3 --restarts 1 --optim-iterations 50 --workers 4
# defaults: genes B Q C, 8 genes, 20 m, objectives sigma_x sigma_y centroid sigma_tau, max_net_bend 1e-3 rad, 60 x 30 generations
python scripts/chicane_run.py templates/distgen30MeV_chirped.yaml nsga3_ga0 --algorithm nsga3 --ga-seed 0
```

## Findings

### 1. The input beam had no bunch length
`distgen30MeV.yaml` uses a time start (`tstart: 0`), so every particle has `t = 0` and the 100 µm bunch length sits in `z`. `cheetah.ParticleBeam.from_openpmd_particlegroup` builds `tau` from `t` only, so the beam reached cheetah with `sigma_tau = 0` (nothing to compress lol). `chirped_beam` calls `pg.drift_to_z()` first, which moves the spread into `t` so that `sigma_tau` becomes 98.7 µm, and the transverse values change by about 1e-10 m.

### 2. Chirp and its sign
A chicane only shortens a bunch with an energy chirp $h$ where $\delta \approx hz$ to first order. The chirp is a distgen `shear z:pz` of −0.3 MeV/c per mm, measured at **h = +10.0 1/m** in cheetah's coordinates (`delta = h · tau`, and `tau ≈ −z` after `drift_to_z`). Cheetah gives a chicane R56 < 0, so a positive h compresses. The opposite sign stretches the bunch.

### 3. Sector dipoles cannot make a working chicane
Our default `build_lattice` makes sector dipoles (faces at 0). A chicane of them leaves the dispersion open. At 0.2 rad, R16 = −0.22 and R52 = −0.22 m, so the beam divergence adds about 380 µm of bunch length. That overrides any compression even with the chirp. The implemented `ChicaneDipole` is a dipole shape (faces at $\theta/2$) which is ideal for a chicane (net dispersion zero). In the future we might need to change this to a rectangular dipole and add a dispersion objective to reflect dipoles that are available in market.
- **The GA's dipoles become `ChicaneDipole`s inside `ChicaneOptimization.optimize`.** That way neither `build_lattice` nor `LatticeEvaluator`'s restart loop had to change. The optimized lattices in the results are `ChicaneDipole`s.

### 4. Reference: hand-built textbook calculation chicane
`templates/chicane_reference.json`: B D B D B D B D with bends +0.2, −0.2, −0.2, +0.2 rad (0.2 T at 30 MeV), drifts 1 / 0.5 / 1 / 0.1 m, faces at θ/2. 

- Length 3.0 m, net bend 0.
- R56 = −0.0868 m. Full compression would need h = −1/R56 = +11.5 1/m.
- **sigma_tau 98.7 → 45.3 µm (×0.46 compression).** This is the number the GA should match or beat.

### 5. Inner loss: bunch length against beam size
The inner optimizer turns all objectives into one loss, so it decides the trade-off for each genome. The `B-B-B-B` genome, 4 restarts × 300 iterations, in a 4 m lattice:

| Inner loss | σ_tau out | σx, σy out |
|---|---|---|
| Mean square of (μx, σx, μy, σy, σ_tau), each relative to the entrance | 96 µm (barely shorter) | 1.3 mm, 0.36 mm |
| σ_tau only (scratch test, not in the code) | 44.6 µm | 2.5 mm, 2.3 mm |
| **Product `beam_loss · (σ_tau/σ_tau,in)²`, i.e. sum of logs (used)** | 78 µm | 1.4 mm, 0.51 mm |

- With the product loss, the lattice `B-Q-B-B-Q-B` reaches 46.3 µm (about the reference) with σx = 0.10 mm and σy = 0.15 mm.
- With $\sigma_\tau$ alone it finds 44.6 µm with a non-theoretical angle pattern (−0.19, +0.68, −0.69, +0.20 rad). Weird.

### 6. Net bend inside the optimizer
`ChicaneOptimization(max_net_bend=...)` adds `penalty_weight · (excess / max_net_bend)²` on |sum angles| above the limit, like `max_beam_size`.

### 7. Emittance and small bend angles
The same R56 ($\approx -2\theta^2\cdot L$) can come from a small $\theta$ with long drifts or from a large $\theta$ with a short chicane. Small $\theta$ is preferred because it means less synchrotron radiation and less emittance growth, but this isn't accounted for in my code yet (especially since Cheetah is a linear tracking code). I do have it record `projected_emittance_x` (sanity check for no radiation in linear optics) and `bend_strength = sum(theta^2/L)` (prop to energy loss in SR)
- Both are optional GA objectives (`--objectives ... bend_strength`). As GA objectives they only choose between genomes, not between $\theta$ and drift length inside one genome.

### 8. GA objectives in log10
`ChicaneProblem` hands pymoo `log10(F)`. The objectives span orders of magnitude (centroid ~1e-7 to 1e-3 m, $\sigma_\tau$ only ~45 to 100 µm), and both NSGA-II's crowding distance and NSGA-III's normalization are linear, so in metres the widest objective decides the spread and $\sigma_\tau$ barely counts. In log10 a relative change counts the same in every objective. Dominance (which genomes are on the front) is unchanged and only the spread/niching along the front changes.
- `ChicaneGenerationLog` (set in `chicane_run.py` after `setup_nsga2`) stores the population's objectives back in metres, so `analysis.py` (hypervolume, plots, report) is unchanged. pymoo's own `pop.get("F")` and the checkpoint's population are in log10.
- This also makes `bend_strength` (1/m) comparable to the other objectives in the GA, but it is still outside the hypervolume box.


## Limitations

- **One point per genome.** The inner optimizer returns one compromise per genome, chosen by its fixed loss, so the GA front is a front of those compromises, not the true front. A genome that could compress strongly (at some cost in spot size) shows up only at the point the product loss picks. This matters most for NSGA-III: its reference directions spread the population across directions in objective space, but every genome's position inside that space is set by the same loss, whatever direction it is niched to.
- **Product loss:** σ_tau and the transverse terms get equal relative weight.
- **Small θ isn't optimized.** `bend_strength` is recorded and can be a GA objective, but the inner loss doesn't penalize large $\theta$. 
- **First-order tracking.** `tracking_method="linear"` so no SR
- **Dipole faces at θ/2 are a modelling choice** (a symmetric rectangular bend). It closes the chicane like the textbook parallel-face layout, but it isn't the same magnet. 
- **Net bend limits the angle, not the offset.** A layout with exit parallel but offset is feasible. In a real line the offset would also be limited.


## Other inner optimization methods worth trying (according to Claude)

Ordered from least to most change:

1. **ε-constraint:** minimize `beam_loss` subject to `σ_tau ≤ ε·σ_tau,in` (penalty, like `max_beam_size`). Then ε is a run setting, and a few values of ε give a clear compression-vs-focus curve per layout. Physically it reads like a spec ("compress by 2, then focus").
2. **Weights from the restarts:** give each restart a different weight on σ_tau and keep the non-dominated restarts, not just one. Each genome then contributes a small front instead of a point. That needs `LatticeEvaluator` to return several lattices per genome, a bigger change.
3. **Chebyshev / achievement scalarizing function** with NSGA-III's reference directions: optimize each genome toward the direction of the niche it is assigned to. This is the principled match to NSGA-III, but the evaluation then depends on the population, so results can't be cached per genome as now.
4. **Two-stage inner optimization:** first the dipole angles and drifts for compression (σ_tau only, which finds 44.6 µm), then the quads and correctors for focus with the dipoles fixed. Simple and physically natural (compressor, then matching), and it avoids picking a weight.
5. **Mixed-variable GA without an inner optimizer:** pymoo's mixed-variable NSGA-II with the settings as genes, or Xopt's MOBO for the continuous part. The GA then sees the true front, at a much higher evaluation count.

