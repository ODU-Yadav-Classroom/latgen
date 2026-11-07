"""Run (or resume) the pymoo NSGA-II lattice search and write its outputs.

Outputs in <out-root>/<run_name> (default .local/moo_runs/<run_name>). An existing run is never
overwritten: a run name that already has outputs needs --resume or --analyze-only.
    settings.json     the run's settings (see analysis.run_settings), written before the GA starts
    checkpoint.pkl    algorithm after the last finished generation (resume with --resume)
    evaluations.csv   every evaluated genome: generation, exit beam values, constraints, optimized settings
    populations.csv   the surviving population after every generation
    generations.png   front size, new genomes, hypervolume, feasible share and gene share per generation
    report/           the same report as scripts/ga_run_analyze.py (see analysis.save_report): plots,
                      pareto.csv, best_spot_size.json / best_centroid.json and beam plots

--analyze-only rewrites the outputs from an existing run's checkpoint, without running the GA.

Defaults are the full run. A cheap local check:
    python scripts/moo_run.py templates/distgen30MeV.yaml smoke --pop-size 8 --n-gen 5 --restarts 1 --optim-iterations 50

Benchmarks: --lookup <enumeration.pkl> (from scripts/moo_enumerate.py) takes every fitness from an
enumeration instead of optimizing, so the run takes seconds. Fitness is deterministic, so the GA visits
exactly the genomes it would have optimized, and n_evaluated counts only those.

See latgen/ga/moo/README.md for the design.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import cheetah
import matplotlib
import torch
from distgen import Generator
from pymoo.termination.max_gen import MaximumGenerationTermination

matplotlib.use("Agg") # no display needed (ie: batch jobs)

from latgen.ga.moo.analysis import evaluations, plot_generations, populations, run_settings, save_report
from latgen.ga.moo.consts import MIN_DRIFT_LENGTH, OBSERVABLES
from latgen.ga.moo.genes import Gene
from latgen.ga.moo.nsga2 import load_checkpoint, run_nsga2, setup_nsga2
from latgen.ga.moo.problem import DEFAULT_OBJECTIVES, LatticeEvaluator, LatticeProblem
from latgen.optim.bounded import BoundedOptimization

# drifts are placed after every element. B is included on purpose: with --max-net-bend the GA should learn to avoid it.
GENES = [Gene.B, Gene.C, Gene.Q]


_worker_evaluator: LatticeEvaluator | None = None


def _init_worker(evaluator: LatticeEvaluator) -> None:
    global _worker_evaluator
    torch.set_num_threads(1) # otherwise workers x torch's default threads oversubscribe the CPUs
    _worker_evaluator = evaluator


def _evaluate_pickled(genome) -> bytes:
    return pickle.dumps(_worker_evaluator(genome))


@contextmanager
def evaluator_pool(evaluator: LatticeEvaluator, workers: int):
    """map_fn for LatticeProblem that evaluates genomes on `workers` processes.

    Each worker gets the evaluator once, at start, and returns its results as plain pickle bytes.
    Through a plain pool.map, torch would share every tensor of every task and result by its own
    shared-memory mapping; a few thousand lattices exceed the per-process mapping limit
    ("unable to mmap ... Cannot allocate memory"). Plain pickle copies the tensors instead.
    """
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(evaluator,)) as pool:
        yield lambda _, genomes: [pickle.loads(b) for b in pool.map(_evaluate_pickled, genomes)]


def input_beam(input_path: str) -> cheetah.ParticleBeam:
    gen = Generator(input_path)
    gen.run()
    pg = gen.particles
    return cheetah.ParticleBeam.from_openpmd_particlegroup(
        pg, energy=torch.tensor(pg["mean_energy"], dtype=torch.float64), dtype=torch.float64,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("distgen_input", help="distgen yaml for the input beam")
    parser.add_argument("run_name", help="output directory name, inside --out-root")
    parser.add_argument("--out-root", default=".local/moo_runs")
    parser.add_argument("--lookup", default=None,
                        help="enumeration.pkl to look fitness up in; its problem settings are used, except --objectives")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the run's checkpoint.pkl (problem settings come from the checkpoint)")
    parser.add_argument("--analyze-only", action="store_true",
                        help="skip the GA, rewrite the outputs and report/ from the run's checkpoint.pkl")
    parser.add_argument("--algorithm", choices=("nsga2", "nsga3"), default="nsga2",
                        help="nsga3: same operators, survival by reference directions (see nsga2.setup_nsga2)")
    parser.add_argument("--n-gen", type=int, default=100, help="total generations (on --resume: new total)")
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--n-genes", type=int, default=10, help="number of genes in a single genome lattice")
    parser.add_argument("--genes", nargs="+", choices=[g.name for g in Gene], default=[g.name for g in GENES],
                        help="allowed genes, ie: --genes C Q")
    parser.add_argument("--objectives", nargs="+", choices=OBSERVABLES, default=list(DEFAULT_OBJECTIVES),
                        help="ie: --objectives sigma_x sigma_y centroid")
    parser.add_argument("--mutation-prob", type=float, default=None, help="per-gene change probability, default 1/genome-length")
    parser.add_argument("--optim-iterations", type=int, default=300, help="L-BFGS iterations per restart")
    parser.add_argument("--restarts", type=int, default=8, help="starting points per genome, the best one is its fitness")
    parser.add_argument("--max-lattice-length", type=float, default=20.0, help="m")
    parser.add_argument("--min-lattice-length", type=float, default=0.0, help="m")
    parser.add_argument("--min-drift-length", type=float, default=MIN_DRIFT_LENGTH, help="m")
    parser.add_argument("--max-beam-size", type=float, default=5e-3, help="m, 0 for no limit")
    parser.add_argument("--max-net-bend", type=float, default=0.0,
                        help="rad, optional limit on |summed dipole angles| (straight beamline), ie: 1e-3. 0 for no limit")
    parser.add_argument("--seed", type=int, default=0, help="seeds the evaluator, and the GA unless --ga-seed is given")
    parser.add_argument("--ga-seed", type=int, default=None, help="GA seed, default --seed")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = os.path.join(args.out_root, args.run_name)
    if os.path.isdir(output_dir) and os.listdir(output_dir) and not (args.resume or args.analyze_only):
        raise SystemExit(f"{output_dir} already has a run: use --resume, --analyze-only or another run_name.")
    os.makedirs(output_dir, exist_ok=True)
    checkpoint = os.path.join(output_dir, "checkpoint.pkl")

    if args.lookup:
        with open(args.lookup, "rb") as f:
            enumeration = pickle.load(f)

    if args.resume or args.analyze_only:
        algorithm = load_checkpoint(checkpoint)
        if args.resume:
            algorithm.termination = MaximumGenerationTermination(args.n_gen) # update termination
    elif args.lookup:
        problem = LatticeProblem(enumeration.n_var, enumeration.genes, enumeration.evaluator, args.objectives)
        algorithm = setup_nsga2(problem, args.pop_size, args.n_gen, args.mutation_prob, seed=args.ga_seed,
                                algorithm=args.algorithm)
    else:
        evaluator = LatticeEvaluator(
            beam=input_beam(args.distgen_input),
            optimizer=BoundedOptimization(iterations=args.optim_iterations),
            max_lattice_length=args.max_lattice_length,
            min_lattice_length=args.min_lattice_length,
            min_drift_length=args.min_drift_length,
            max_beam_size=args.max_beam_size or None,
            max_net_bend=args.max_net_bend or None,
            restarts=args.restarts,
            seed=args.seed,
        )
        problem = LatticeProblem(
            n_genes=args.n_genes, 
            genes=[Gene[name] for name in args.genes],
            evaluator=evaluator, 
            objectives=args.objectives
        )
        algorithm = setup_nsga2(problem, args.pop_size, args.n_gen, args.mutation_prob, seed=args.ga_seed,
                                algorithm=args.algorithm)

    with open(os.path.join(output_dir, "settings.json"), "w") as f:
        json.dump(run_settings(algorithm), f, indent=2)

    if args.lookup and not args.analyze_only:
        run_nsga2(algorithm, checkpoint, map_fn=lambda _, genomes: [enumeration.evaluations[g] for g in genomes])
    elif not args.analyze_only:
        with evaluator_pool(algorithm.problem.evaluator, args.workers) as map_fn:
            run_nsga2(algorithm, checkpoint, map_fn=map_fn)

    problem, log = algorithm.problem, algorithm.callback
    evaluations(problem, log).to_csv(os.path.join(output_dir, "evaluations.csv"), index=False)
    populations(algorithm).to_csv(os.path.join(output_dir, "populations.csv"), index=False)
    plot_generations(log, problem.genes, os.path.join(output_dir, "generations.png"))
    pareto = save_report(algorithm, os.path.join(output_dir, "report"))

    print(f"\n=== {output_dir}: {len(log.data['X'])} generations, {len(problem.evaluations)} genomes evaluated")
    print("final non-dominated candidates:")
    columns = dict.fromkeys(["candidate_idx", "genome", *problem.objectives, "spot_size", "centroid", "total_length"])
    print(pareto[list(columns)]
          .to_string(float_format=lambda x: f"{x:.3e}"))
    print(f"\nreport written to {os.path.join(output_dir, 'report')}")
