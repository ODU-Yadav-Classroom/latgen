"""run the latgen GA (custom crossover/mutation operators) and analyze the results.

Analysis (written to <output_dir>/report/):
    - convergence, objective trade-off, hypervolume, gene composition, and diversity plots
    - pareto.csv: final non-dominated candidates
    - the beam tracked through the best lattices (best spot size, best centroid):
      beam plots, exit beam vs. the GA's recorded objectives, and the element settings (json)

usage:
    python scripts/ga_run_analyze.py <distgen_input.yaml> <output_dir> [options]
    python scripts/ga_run_analyze.py <distgen_input.yaml> <output_dir> --analyze-only

    --analyze-only re-runs the analysis on an existing output_dir. Use the same distgen input as
    the run: the best lattices are rebuilt from the saved element settings, but the beam is not
    saved. A mismatch warning is printed if the tracked beam disagrees with the GA's record.
"""

import argparse
import json
import os

import cheetah
import matplotlib
import numpy as np
import torch
from distgen import Generator

matplotlib.use("Agg")  # no display needed (ie: batch jobs)

from latgen.optim.bounded import BoundedOptimization, max_beam_size
from latgen.optim.gradient import BEAM_OBSERVABLES, GradientOptimization
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.genes import Element
from latgen.ga.lattice import MIN_DRIFT_LENGTH
from latgen.ga.xopt import OBJECTIVES, SPOT_CENTROID_OBJECTIVES, LatgenXoptGeneticAlgorithm
from latgen.ga.custom_nsga2 import TwoPointCrossover, CategoricalMutation
from latgen.ga.analysis import GARun, genome_labels, lattice_from_row, plot_candidate, save_report

ALLOWED_GENES = [Element.C, Element.Q]  # drifts are placed after every element
OBJECTIVE_SETS = {
    "beam": OBJECTIVES,                        # mu_x, sigma_x, mu_y, sigma_y
    "spot-centroid": SPOT_CENTROID_OBJECTIVES, # sqrt(sigma_x^2 + sigma_y^2), sqrt(mu_x^2 + mu_y^2)
}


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
        optimizer: str,
        optim_iterations: int,
        optim_epochs: int,
        optim_lr: float,
        restarts: int,
        input_beam: cheetah.ParticleBeam,
        output_dir: str,
        max_lattice_length: float,
        min_lattice_length: float,
        min_drift_length: float,
        max_beam_size: float | None,
        lattice_seed: int | None,
        mutation_probability: float | None=None,
        objectives: dict[str, str] = OBJECTIVES,
    ) -> LatgenXoptGeneticAlgorithm:
    genome_config = LatgenGenomeConfig(
        genome_length=genome_length,
        allowed_genes=ALLOWED_GENES,
        max_lattice_length=max_lattice_length,
        min_lattice_length=min_lattice_length,
        min_drift_length=min_drift_length,
        max_beam_size=max_beam_size,
        input_beam=input_beam,
        lattice_seed=lattice_seed,
    )

    if optimizer == "bounded":
        optim = BoundedOptimization(iterations=optim_iterations)
    else:
        optim = GradientOptimization(epochs=optim_epochs, lr=optim_lr)

    crossover = TwoPointCrossover()
    mutation = CategoricalMutation(pm=mutation_probability, allowed_genes=genome_config.allowed_genes)

    return LatgenXoptGeneticAlgorithm(
        epochs=generations,
        genome_config=genome_config,
        optimizer=optim,
        crossover=crossover,
        mutation=mutation,
        output_dir=output_dir,
        population_size=population_size,
        objectives=objectives,
        restarts=restarts,
    )


def lattice_settings(lattice: cheetah.Segment) -> list[dict]:
    """element-by-element description of a lattice (json serializable)."""
    return [
        {
            "name": ele.name,
            "type": type(ele).__name__,
            "length": ele.length.item(),
            **{param: p.item() for param, p in ele.named_parameters(recurse=False)},
        }
        for ele in lattice.elements
    ]


def track_best_lattice(
        run: GARun,
        label: str,
        score: np.ndarray,
        genome_config: LatgenGenomeConfig,
        beam: cheetah.ParticleBeam,
        report_dir: str,
    ) -> dict:
    """rebuild the best (lowest score) candidate's optimized lattice, track the beam through it,
    and save its beam plot + settings."""
    data = run.valid_data
    row = data.loc[score.loc[data.index].idxmin()]
    lattice = lattice_from_row(row, genome_config)

    with torch.no_grad():
        out = lattice.track(beam)

    tracked = {name: float(abs(getattr(out, name))) for name in BEAM_OBSERVABLES}
    recorded = {name: float(row[name]) for name in BEAM_OBSERVABLES}
    genome = genome_labels(run, row.to_frame().T).iloc[0]

    summary = {
        "label": label,
        "xopt_candidate_idx": int(row["xopt_candidate_idx"]),
        "genome": genome,
        "total_length_m": lattice.length.item(),
        "spot_size_m": float(np.hypot(tracked["sigma_x"], tracked["sigma_y"])),
        "centroid_m": float(np.hypot(tracked["mu_x"], tracked["mu_y"])),
        "max_beam_size_m": max_beam_size(lattice, beam),
        "entrance_beam": {name: float(getattr(beam, name)) for name in BEAM_OBSERVABLES},
        "exit_beam_tracked": tracked,
        "exit_beam_recorded_by_ga": recorded,
        # if this is not ~0, the rebuilt lattice is not the one the GA scored
        "max_rel_mismatch": max(abs(tracked[k] - recorded[k]) / max(abs(recorded[k]), 1e-30) for k in tracked),
        "elements": lattice_settings(lattice),
    }

    with open(os.path.join(report_dir, f"{label}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    fig = plot_candidate(
        lattice, beam,
        title=f"{label}: {genome}  spot={summary['spot_size_m']:.2e} m  centroid={summary['centroid_m']:.2e} m",
    )
    fig.savefig(os.path.join(report_dir, f"{label}_beam.png"), dpi=150, bbox_inches="tight")

    return summary


def analyze(output_dir: str, genome_config: LatgenGenomeConfig, beam: cheetah.ParticleBeam) -> None:
    # decode onto this run's genes (the default decoder snaps onto every known gene ID)
    run = GARun.from_output_dir(output_dir, decode=genome_config.decode_gene)
    report_dir = os.path.join(output_dir, "report")

    pareto = save_report(run, report_dir, genome_config=genome_config, beam=beam)

    data = run.data
    best = [
        track_best_lattice(run, "best_spot_size", np.hypot(data["sigma_x"], data["sigma_y"]),
                           genome_config, beam, report_dir),
        track_best_lattice(run, "best_centroid", np.hypot(data["mu_x"], data["mu_y"]),
                           genome_config, beam, report_dir),
    ]

    n_err = int(data["xopt_error"].astype(bool).sum())
    n_feasible = int(run.feasible(data).sum())
    print(f"\n=== {output_dir}: {run.n_generations} generations, {len(data)} evaluations "
          f"({n_err} errors, {n_feasible} feasible)")
    for name, (op, value) in run.constraints.items():
        print(f"    constraint: {name} {op} {value:g}")
    print("\nfinal non-dominated candidates:")
    print(pareto.to_string(float_format=lambda x: f"{x:.3e}"))

    for s in best:
        print(f"\n--- {s['label']}: {s['genome']}  (candidate {s['xopt_candidate_idx']}, {s['total_length_m']:.3f} m)")
        print(f"    {'':8s} {'entrance':>11s} {'exit':>11s}")
        for name in BEAM_OBSERVABLES:
            print(f"    {name:8s} {s['entrance_beam'][name]:11.3e} {s['exit_beam_tracked'][name]:11.3e}")
        print(f"    spot size {s['spot_size_m']:.3e} m, centroid {s['centroid_m']:.3e} m, "
              f"largest beam size inside {s['max_beam_size_m']:.3e} m")
        if s["max_rel_mismatch"] > 1e-3:
            print(f"    WARNING: tracked beam differs from the GA's record by {s['max_rel_mismatch']:.1%}"
                  " (different distgen input than the run?)")

    print(f"\nreport written to {report_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("distgen_input", help="distgen yaml for the input beam")
    parser.add_argument("output_dir", help="Xopt output directory (renamed by Xopt if it already has files)")
    parser.add_argument("--analyze-only", action="store_true", help="skip the GA, analyze an existing output_dir")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--genome-length", type=int, default=10)
    parser.add_argument("--population-size", type=int, default=15)
    parser.add_argument("--mutation-probability", type=float, default=0.1)
    parser.add_argument("--optimizer", choices=("bounded", "adam"), default="bounded",
                        help="bounded: L-BFGS inside the physical bounds (BoundedOptimization) | "
                             "adam: projected Adam (GradientOptimization, uses --optim-epochs/--optim-lr)")
    parser.add_argument("--optim-iterations", type=int, default=300, help="L-BFGS iterations (bounded)")
    parser.add_argument("--restarts", type=int, default=4,
                        help="starting points optimized per genome, the best one is its fitness")
    parser.add_argument("--optim-epochs", type=int, default=30)
    # Adam moves each parameter ~lr per epoch; k1 spans +-50 1/m^2, so 1e-3 barely leaves the
    # random start. Swept on distgen30MeV (30 epochs): gains plateau around 0.5, but that is
    # far wider than the corrector range (+-5 mrad), which then sits at its limits.
    parser.add_argument("--optim-lr", type=float, default=0.1)
    parser.add_argument("--max-lattice-length", type=float, default=20.0, help="m")
    # free by default: with --max-beam-size, a fixed 20 m has to hold the beam in for its whole
    # length, which leaves the quads little room to focus (spot ~5x larger on distgen30MeV)
    parser.add_argument("--min-lattice-length", type=float, default=0.0,
                        help="m; drifts stretch to reach it (set to --max-lattice-length to fix "
                             "the lattice end point)")
    parser.add_argument("--min-drift-length", type=float, default=MIN_DRIFT_LENGTH,
                        help="m; every element is followed by a drift at least this long")
    parser.add_argument("--max-beam-size", type=float, default=5e-3,
                        help="m; limit on the rms beam distance from the axis, sqrt(mu^2 + sigma^2), "
                             "at every element exit (ie: 3 sigma inside a 15 mm bore radius); "
                             "0 for no limit")
    parser.add_argument("--lattice-seed", type=int, default=0, help="base seed for initial element values")
    parser.add_argument("--no-deduplicate", action="store_true", help="allow re-evaluating seen genomes")
    # spot-centroid by default: with 4 objectives, most of a 15-genome population is
    # non-dominated, so selection barely favours a small spot (ie: fronts keep 0.6 mm spots)
    parser.add_argument("--objectives", choices=OBJECTIVE_SETS, default="spot-centroid",
                        help="beam: mu_x, sigma_x, mu_y, sigma_y | spot-centroid: spot size and centroid")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    beam = input_beam(args.distgen_input)

    if args.analyze_only:
        with open(os.path.join(args.output_dir, "vocs.txt")) as f:
            genome_length = len(json.load(f)["variables"])
        genome_config = LatgenGenomeConfig(
            genome_length=genome_length,
            allowed_genes=ALLOWED_GENES,
            max_lattice_length=args.max_lattice_length,
            min_drift_length=args.min_drift_length,
            max_beam_size=args.max_beam_size or None,
            input_beam=beam,
            lattice_seed=args.lattice_seed,
        )
        analyze(args.output_dir, genome_config, beam)

    else:
        latgen_ga = ga_configure(
            generations=args.generations,
            genome_length=args.genome_length,
            population_size=args.population_size,
            mutation_probability=args.mutation_probability,
            optimizer=args.optimizer,
            optim_iterations=args.optim_iterations,
            optim_epochs=args.optim_epochs,
            optim_lr=args.optim_lr,
            restarts=args.restarts,
            objectives=OBJECTIVE_SETS[args.objectives],
            input_beam=beam,
            output_dir=args.output_dir,
            max_lattice_length=args.max_lattice_length,
            min_lattice_length=args.min_lattice_length,
            min_drift_length=args.min_drift_length,
            max_beam_size=args.max_beam_size or None,
            lattice_seed=args.lattice_seed,
        )
        X = latgen_ga.run_ga(checkpoint_freq=1, deduplicate_output=not args.no_deduplicate)

        # Xopt appends a number to output_dir to avoid overwriting an earlier run, and leaves
        # output_dir as given: the path actually written to is output_dir_resolved
        analyze(X.generator.output_dir_resolved, latgen_ga.genome_config, beam)
