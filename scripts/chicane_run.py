"""Run (or resume) the chicane problem: NSGA-II / NSGA-III over layouts with a bunch-compression objective.

Same flow and outputs as scripts/moo_run.py, except with the chicane classes. 
Also writes report/best_sigma_tau.json and _beam.png.
Outputs in <out-root>/<run_name> (default .local/chicane_runs/<run_name>).

A cheap local check:
    python scripts/chicane_run.py templates/distgen30MeV_chirped.yaml smoke --n-genes 6 --pop-size 8 --n-gen 3 --restarts 1 --optim-iterations 50 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
from pymoo.termination.max_gen import MaximumGenerationTermination

matplotlib.use("Agg") # no display needed (ie: batch jobs)
import matplotlib.pyplot as plt

from moo_run import evaluator_pool # scripts/moo_run.py: process pool over genomes
from latgen.ga.moo.analysis import (
    best_candidate, evaluations, parse_genome, plot_candidate, plot_generations, populations, run_settings, save_report,
)
from latgen.ga.moo.chicane import (
    CHICANE_OBJECTIVES, CHICANE_OBSERVABLES, ChicaneEvaluator, ChicaneGenerationLog, ChicaneOptimization,
    ChicaneProblem, chirped_beam,
)
from latgen.ga.moo.consts import MIN_DRIFT_LENGTH
from latgen.ga.moo.genes import Gene
from latgen.ga.moo.nsga2 import load_checkpoint, run_nsga2, setup_nsga2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("distgen_input", help="distgen yaml for the (chirped) input beam")
    parser.add_argument("run_name", help="output directory name, inside --out-root")
    parser.add_argument("--out-root", default=".local/chicane_runs")
    parser.add_argument("--resume", action="store_true", help="continue run_name from its checkpoint")
    parser.add_argument("--analyze-only", action="store_true", help="rewrite the outputs from the checkpoint")
    parser.add_argument("--algorithm", choices=("nsga2", "nsga3"), default="nsga2")
    parser.add_argument("--n-gen", type=int, default=30, help="total generations (on --resume: new total)")
    parser.add_argument("--pop-size", type=int, default=60)
    parser.add_argument("--n-genes", type=int, default=8)
    parser.add_argument("--genes", nargs="+", choices=[g.name for g in Gene], default=["B", "Q", "C"])
    parser.add_argument("--objectives", nargs="+", choices=CHICANE_OBSERVABLES, default=list(CHICANE_OBJECTIVES))
    parser.add_argument("--mutation-prob", type=float, default=None, help="per-gene change probability, default 1/n-genes")
    parser.add_argument("--optim-iterations", type=int, default=300)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--max-lattice-length", type=float, default=20.0, help="m")
    parser.add_argument("--min-drift-length", type=float, default=MIN_DRIFT_LENGTH, help="m")
    parser.add_argument("--max-beam-size", type=float, default=5e-3, help="m")
    parser.add_argument("--max-net-bend", type=float, default=1e-3, help="rad, |summed dipole angles| (straight line)")
    parser.add_argument("--max-dispersion", type=float, default=None,
                        help="limit on |R16| (m) and |R26| (rad) in the inner loss, default none")
    parser.add_argument("--bend-weight", type=float, default=0.0,
                        help="weight (m) of bend_strength in the inner log loss (prefer small bends), default 0")
    parser.add_argument("--seed", type=int, default=0, help="seeds the evaluator, and the GA unless --ga-seed is given")
    parser.add_argument("--ga-seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = os.path.join(args.out_root, args.run_name)
    if os.path.isdir(output_dir) and os.listdir(output_dir) and not (args.resume or args.analyze_only):
        raise SystemExit(f"{output_dir} already has a run: use --resume, --analyze-only or another run_name.")
    os.makedirs(output_dir, exist_ok=True)
    checkpoint = os.path.join(output_dir, "checkpoint.pkl")

    if args.resume or args.analyze_only:
        algorithm = load_checkpoint(checkpoint)
        if args.resume:
            algorithm.termination = MaximumGenerationTermination(args.n_gen)
    else:
        evaluator = ChicaneEvaluator(
            beam=chirped_beam(args.distgen_input),
            optimizer=ChicaneOptimization(
                iterations=args.optim_iterations, max_net_bend=args.max_net_bend,
                max_dispersion=args.max_dispersion, bend_weight=args.bend_weight,
            ),
            max_lattice_length=args.max_lattice_length,
            min_drift_length=args.min_drift_length,
            max_beam_size=args.max_beam_size,
            max_net_bend=args.max_net_bend,
            restarts=args.restarts,
            seed=args.seed,
        )
        problem = ChicaneProblem(args.n_genes, [Gene[name] for name in args.genes], evaluator, args.objectives)
        algorithm = setup_nsga2(problem, args.pop_size, args.n_gen, args.mutation_prob, seed=args.ga_seed,
                                algorithm=args.algorithm)
        algorithm.callback = ChicaneGenerationLog() # the GA sees log10 objectives; the log keeps metres

    beam = algorithm.problem.evaluator.beam
    settings = run_settings(algorithm) | {
        "distgen_input": args.distgen_input,
        "sigma_tau_in_m": beam.sigma_tau.item(),
        "chirp_1_per_m": beam.cov_taup.item() / beam.sigma_tau.item() ** 2,
        "ga_objectives": "log10",
        "max_dispersion": algorithm.problem.evaluator.optimizer.max_dispersion,
        "bend_weight": algorithm.problem.evaluator.optimizer.bend_weight,
    }
    with open(os.path.join(output_dir, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)

    if not args.analyze_only:
        with evaluator_pool(algorithm.problem.evaluator, args.workers) as map_fn:
            run_nsga2(algorithm, checkpoint, map_fn=map_fn)

    problem, log = algorithm.problem, algorithm.callback
    evaluations(problem, log).to_csv(os.path.join(output_dir, "evaluations.csv"), index=False)
    populations(algorithm).to_csv(os.path.join(output_dir, "populations.csv"), index=False)
    plot_generations(log, problem.genes, os.path.join(output_dir, "generations.png"))
    report_dir = os.path.join(output_dir, "report")
    pareto = save_report(algorithm, report_dir)

    # the shortest bunch found (save_report covers spot size and centroid)
    best = best_candidate(algorithm, "sigma_tau")
    if best is not None:
        lattice = problem.evaluations[parse_genome(best["genome"])]["lattice"]
        best["sigma_tau_m"] = problem.evaluations[parse_genome(best["genome"])]["sigma_tau"]
        with open(os.path.join(report_dir, "best_sigma_tau.json"), "w") as f:
            json.dump(best, f, indent=2)
        fig = plot_candidate(lattice, beam, title=f"best_sigma_tau: {best['genome']}  sigma_tau={best['sigma_tau_m']:.2e} m")
        fig.savefig(os.path.join(report_dir, "best_sigma_tau_beam.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"\n=== {output_dir}: {len(log.data['X'])} generations, {len(problem.evaluations)} genomes evaluated")
    columns = dict.fromkeys(["candidate_idx", "genome", *problem.objectives, "net_bend", "bend_strength", "dispersion_x", "dispersion_px", "total_length"])
    print(pareto.sort_values("sigma_tau")[list(columns)].to_string(float_format=lambda x: f"{x:.3e}"))
    print(f"\nreport written to {report_dir}")
