"""script to test the number of optim runs that are required for consistent lattice evaluations.
    
    Results: see ../dev_notes/check_evaluator/results.md

    What it checks: 
     - For each genome and epoch count, it runs --num-trials evaluations of the same genome,
        each from a different random starting lattice (seeded by trial number). 
     - It then checks whether the optimized beam observables agree across those trials: mu_x, sigma_x, mu_y and sigma_y.
     - The tolerance is in orders of magnitude. The default of 1 means the worst trial is within 10× of the best.
     - It also checks the GA objectives, spot_size = hypot(sigma_x, sigma_y) and centroid = hypot(mu_x, mu_y).
        The per-plane values can disagree across trials when the spot does not, ie: x/y mirror-image solutions.
     - The reported epoch count must hold for longer runs too. The "converged from epochs = N" line is the smallest
        N where every genome's spot_size and centroid are within tolerance, and stay within it at every larger epoch count you swept.
     - The spread is worst-case (one bad trial fails it), so the "good trials" columns give how often a trial
        is bad: the fraction of trials whose spot_size and centroid are both within tolerance of the best trial.
    
    Tested genomes (a drift is placed after every element automatically):
    - two correctors (C-D-C-D)
    - FODO (Q-D-Q-D)
    - double FODO (Q-D-Q-D-Q-D-Q-D)
    - double FODO + double corrector, one corrector ahead of each FODO cell (C-D-Q-D-Q-D-C-D-Q-D-Q-D)

    --optimizer bounded (default) uses BoundedOptimization, where --epochs are L-BFGS iterations;
    --optimizer adam uses GradientOptimization, where --epochs are Adam epochs at --lr.
    --restarts N keeps the best of N starting lattices per trial (as the GA does). evaluate_genome does
    not report which start won, so with N > 1 the 'initial' column of lattice_settings.csv is left empty.
"""

import numpy as np
import pandas as pd
import cheetah
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from distgen import Generator

from latgen.ga.xopt import LatgenXoptGeneticAlgorithm
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.genes import Element
from latgen.optim.gradient import GradientOptimization, BEAM_OBSERVABLES
from latgen.optim.bounded import BoundedOptimization


TEST_GENOMES = {
        "two_corrector":   [Element.C, Element.C],
        "fodo":            [Element.Q, Element.Q],
        "double_fodo":     [Element.Q, Element.Q, Element.Q, Element.Q],
        "double_fodo_2c":  [Element.C, Element.Q, Element.Q, Element.C, Element.Q, Element.Q],
    }
OBJECTIVES = ("spot_size", "centroid")  # the GA's default spot-centroid objectives
OBSERVABLES = (*BEAM_OBSERVABLES, *OBJECTIVES)
DISTGEN_PATH =Path(__file__).resolve().parents[1] / "templates" / "distgen30MeV.yaml"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def _input_beam(input_path: str) -> cheetah.ParticleBeam:
    gen = Generator(str(input_path))
    gen.run()
    pg = gen.particles

    beam = cheetah.ParticleBeam.from_openpmd_particlegroup(
        pg,
        energy=torch.tensor(pg["mean_energy"], dtype=torch.float32),
        dtype=torch.float32,
    )

    return beam


def evaluate_test_genomes(
        test_beam: cheetah.ParticleBeam,
        test_genomes: dict[str, list],
        max_lattice_length: float,
        min_drift_length: float,
        optim_epochs: list[int],
        num_trials: int,
        lr: float,
        optimizer: str = "bounded",
        max_beam_size: float | None = None,
        restarts: int = 1,
        ):
    
    # config settings for genome
    genome_config = LatgenGenomeConfig(
        genome_length=max(len(g) for g in test_genomes.values()), # longest genome must fit, later overridden
        allowed_genes=[Element.Q, Element.B, Element.C],
        max_lattice_length=max_lattice_length,
        input_beam=test_beam,
        min_drift_length=min_drift_length,
        max_beam_size=max_beam_size,
    )

    rows, settings = [], []
    for epochs in optim_epochs:
        # config settings for optim: epochs = L-BFGS iterations (bounded) or Adam epochs (adam)
        optim = (BoundedOptimization(iterations=epochs) if optimizer == "bounded"
                 else GradientOptimization(epochs=epochs, lr=lr))
        for name, g in test_genomes.items():
            # update genome length
            genome_config.genome_length = len(g)
            # run evaluator
            inputs = dict(zip(genome_config.variable_names, g))
            for trial in range(num_trials):
                # seed per trial: random start that is reproducible, and the same for every epoch count
                genome_config.lattice_seed = trial
                initial = genome_config.to_randomized_lattice(g)  # same lattice evaluate_genome starts from (restart 0)
                out = LatgenXoptGeneticAlgorithm.evaluate_genome(
                    inputs, genome_config, test_beam, optim, restarts)
                rows.append({"name": name, "epochs": epochs, "trial": trial,
                            **{k: out[k] for k in BEAM_OBSERVABLES},
                            "lattice_length": out["lattice_length"], "max_beam_size": out["max_beam_size"]})
                for ele in initial.elements:
                    for param, p in ele.named_parameters(recurse=False):
                        settings.append({"name": name, "epochs": epochs, "trial": trial,
                                         "element": ele.name, "param": param,
                                         "initial": p.item() if restarts == 1 else np.nan,
                                         "final": out[ele.name][param]})

    return add_objectives(pd.DataFrame(rows)), pd.DataFrame(settings)


def add_objectives(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the GA objectives (spot_size, centroid) computed from the per-plane values."""
    return df.assign(spot_size=np.hypot(df["sigma_x"], df["sigma_y"]),
                     centroid=np.hypot(df["mu_x"], df["mu_y"]))


def _log_values(df: pd.DataFrame, floor: float) -> pd.DataFrame:
    return np.log10(df[list(OBSERVABLES)].clip(lower=floor))


def convergence(df: pd.DataFrame, floor: float = 1e-12) -> pd.DataFrame:
    """Order of mag of values spanned across trials, per genome and epoch count.
    Values below floor (m) count as equal to it, ie: a centroid at 1e-5 m and 1e-7 m are both ~zero."""
    g = _log_values(df, floor).groupby([df["name"], df["epochs"]], sort=False)
    return g.max() - g.min()


def good_fraction(df: pd.DataFrame, floor: float, tol: float) -> pd.Series:
    """Fraction of trials whose spot_size and centroid are both within tol decades of the best trial,
    per genome and epoch count. Unlike the spread, this says how often a trial is bad."""
    logs = _log_values(df, floor)[list(OBJECTIVES)]
    best = logs.groupby([df["name"], df["epochs"]], sort=False).transform("min")
    good = ((logs - best) < tol).all(axis=1)
    return good.groupby([df["name"], df["epochs"]], sort=False).mean()


def summary_table(df: pd.DataFrame, spread: pd.DataFrame, good: pd.Series) -> pd.DataFrame:
    """ *ai scripted*
    One row per genome/epochs: median |value| (m) and spread (decades) side by side per observable."""
    med = df.groupby(["name", "epochs"], sort=False)[list(OBSERVABLES)].median()
    table = pd.DataFrame(index=med.index)
    for obs in OBSERVABLES:
        table[f"{obs} median [m]"] = med[obs].map("{:.3e}".format)
        table[f"{obs} spread [dec]"] = spread[obs].map("{:.2f}".format)
    table["max per-plane spread [dec]"] = spread[list(BEAM_OBSERVABLES)].max(axis=1).map("{:.2f}".format)
    table["max objective spread [dec]"] = spread[list(OBJECTIVES)].max(axis=1).map("{:.2f}".format)
    table["good trials"] = good.map("{:.0%}".format)
    return table.reset_index()


def converged_epochs(spread: pd.DataFrame, tol: float) -> int | None:
    """ *ai scripted*
    Smallest epoch count from which every genome's spot_size and centroid stay within tol decades."""
    ok = (spread[list(OBJECTIVES)] < tol).all(axis=1).groupby("epochs").all().sort_index()
    bad = ok.index[~ok]
    stable = ok.index[ok.index > bad.max()] if len(bad) else ok.index
    return int(stable[0]) if len(stable) else None


def plot_convergence(df: pd.DataFrame, spread: pd.DataFrame, tol: float, path: Path):
    """ *ai scripted*
    """
    fig, axes = plt.subplots(2, len(OBJECTIVES), figsize=(8, 6), sharex=True, sharey="row")
    for color, name in zip(COLORS, df["name"].unique()):
        stats = df[df["name"] == name].groupby("epochs")[list(OBJECTIVES)]
        lo, med, hi = stats.min(), stats.median(), stats.max()
        for j, obs in enumerate(OBJECTIVES):
            axes[0, j].plot(med.index, med[obs], color=color, lw=2, marker="o", ms=4, label=name)
            axes[0, j].fill_between(med.index, lo[obs], hi[obs], color=color, alpha=0.15, lw=0)
            axes[1, j].plot(spread.loc[name].index, spread.loc[name][obs], color=color, lw=2, marker="o", ms=4)
    lo, hi = df["epochs"].min(), df["epochs"].max()
    for j, obs in enumerate(OBJECTIVES):
        axes[0, j].set(title=obs, yscale="log")
        if lo > 0:
            axes[0, j].set_xscale("log")
        else:
            axes[0, j].set_xscale("symlog", linthresh=1)  # log axis that still shows epochs=0
        axes[0, j].set_xlim(lo / 1.3 if lo > 0 else -0.3, hi * 1.3)
        axes[1, j].axhline(tol, color="0.5", ls="--", lw=1)
        axes[1, j].set(xlabel="epochs")
    axes[0, 0].set_ylabel("|value| (m): median, min-max band")
    axes[1, 0].set_ylabel("spread across trials (decades)")
    axes[0, 0].legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.3, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def report(results: pd.DataFrame, out: Path, header: str, floor: float, tol: float) -> str:
    """Writes convergence.csv, convergence.png and convergence.log to out and returns the log text.
    header: first log line (run settings)."""
    spread = convergence(results, floor)
    summary = summary_table(results, spread, good_fraction(results, floor, tol))
    summary.to_csv(out / "convergence.csv", index=False)
    plot_convergence(results, spread, tol, out / "convergence.png")

    log = "\n".join([
        header,
        f"spread across trials (decades, log10(max/min), values below floor={floor} m count as equal); "
        f"good trials: spot_size and centroid both within {tol} decades of the best trial:",
        summary.to_string(index=False),
        f"converged (spot_size and centroid < {tol} decades) from epochs = {converged_epochs(spread, tol)}",
    ])
    (out / "convergence.log").write_text(log + "\n")
    return log


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=".", help="path to output results")
    ap.add_argument("--distgen", default=DISTGEN_PATH, help="path to distgen input file")
    ap.add_argument("--epochs", type=int, nargs="+", default=[10, 30, 100, 300, 1000, 3000],
                    help="epoch counts to sweep the optimizer over")
    ap.add_argument("--optimizer", choices=("bounded", "adam"), default="bounded",
                    help="bounded: L-BFGS inside the physical bounds (BoundedOptimization) | adam: GradientOptimization")
    ap.add_argument("--restarts", type=int, default=1, help="starting lattices per trial; the best one is kept")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate (adam only)")
    ap.add_argument("--num-trials", type=int, default=20, help="number of evaluations for each genome")
    ap.add_argument("--max-lattice-length", type=float, default=10.0, help="maximum allowed lattice length")
    ap.add_argument("--min-drift-length", type=float, default=0.05, help="minimum length of every drift (m)")
    ap.add_argument("--max-beam-size", type=float, default=5e-3,
                    help="limit (m) on the rms beam distance from the axis at every element exit; 0 for no limit")
    ap.add_argument("--floor", type=float, default=1e-6,
                    help="values below this (m) count as zero when computing the spread across trials")
    ap.add_argument("--tol", type=float, default=1.0, help="max spread across trials (decades) to count as converged")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    beam = _input_beam(args.distgen)
    results, settings = evaluate_test_genomes(
        beam,
        TEST_GENOMES,
        args.max_lattice_length,
        args.min_drift_length,
        args.epochs,
        args.num_trials,
        args.lr,
        args.optimizer,
        args.max_beam_size or None,
        args.restarts,
    )
    results.to_csv(out / "optim_values.csv", index=False, float_format="%.4e")
    settings.to_csv(out / "lattice_settings.csv", index=False, float_format="%.4e")

    # record log file with results
    header = (f"optimizer={args.optimizer}  restarts={args.restarts}  lr={args.lr}  max_beam_size={args.max_beam_size}  num_trials={args.num_trials}  min_drift_length={args.min_drift_length}  "
              f"max_lattice_length={args.max_lattice_length}  epochs={args.epochs}")
    log = report(results, out, header, args.floor, args.tol)

    print(log)
    print(f"Wrote optim_values.csv, lattice_settings.csv, convergence.csv, convergence.png, convergence.log to {out}")
