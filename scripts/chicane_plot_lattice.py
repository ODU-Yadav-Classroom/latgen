""" **AI scripted**
Plot a GA chicane lattice next to the hand-built one, cheetah's plot_overview + bunch length.

Picks the closed compressor (|R16|, |R26| <= --closed) within 1 % of the shortest bunch over
the given runs, with the smallest bend_strength. --genome lets you choose a specific genome

    python scripts/chicane_plot_lattice.py .local/11232026/chicane/closed_bend_ga* --out chicane_vs_reference.png
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle

import cheetah
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from latgen.ga.moo.analysis import is_feasible
from latgen.ga.moo.chicane import bend_strength
from latgen.ga.moo.problem import _net_bend


def dispersion(lattice: cheetah.Segment, beam: cheetah.Beam) -> tuple[float, float, float]:
    """|R16| (m), |R26| (rad), R56 (m)"""
    with torch.no_grad():
        R = lattice.first_order_transfer_map(beam.energy, beam.species)
    return abs(R[0, 5].item()), abs(R[1, 5].item()), R[4, 5].item()


def pick(runs: list[str], genome: str | None, closed: float) -> tuple[str, cheetah.Segment, cheetah.Beam, str]:
    """(genome, lattice, beam, run name) of the chosen GA lattice."""
    candidates = []
    for d in runs:
        with open(os.path.join(d, "checkpoint.pkl"), "rb") as f:
            run = pickle.load(f)
        beam = run.problem.evaluator.beam
        for g, r in run.problem.evaluations.items():
            name = "-".join(gene.name for gene in g)
            if genome is not None and name != genome:
                continue
            if not is_feasible(run.problem, r):
                continue
            r16, r26, _ = dispersion(r["lattice"], beam)
            if genome is None and max(r16, r26) > closed:
                continue
            candidates.append((r["sigma_tau"], r["bend_strength"], name, r["lattice"], beam, os.path.basename(d)))
    if not candidates:
        raise SystemExit("no feasible (closed) genome found" + (f" for {genome}" if genome else ""))
    shortest = min(c[0] for c in candidates)
    _, _, name, lattice, beam, run_name = min((c for c in candidates if c[0] <= 1.01 * shortest), key=lambda c: c[1])
    return name, lattice, beam, run_name


def summary(lattice: cheetah.Segment, beam: cheetah.Beam) -> str:
    with torch.no_grad():
        out = lattice.track(beam)
    r16, r26, r56 = dispersion(lattice, beam)
    angles = [round(e.angle.item(), 3) for e in lattice.elements if isinstance(e, cheetah.Dipole)]
    k1 = [round(e.k1.item(), 3) for e in lattice.elements if isinstance(e, cheetah.Quadrupole)]
    kicks = [(f"{e.horizontal_angle.item():.0e}", f"{e.vertical_angle.item():.0e}")
             for e in lattice.elements if isinstance(e, cheetah.CombinedCorrector)]
    return (f"L = {lattice.length.item():.2f} m, net bend {_net_bend(lattice):.1e} rad\n"
            f"sigma_tau {beam.sigma_tau.item() * 1e6:.1f} -> {out.sigma_tau.abs().item() * 1e6:.1f} um, "
            f"R56 = {r56:+.4f} m\n|R16| = {r16:.1e} m, |R26| = {r26:.1e}, bend_strength {bend_strength(lattice):.2f} /m\n"
            f"exit sigma_x {out.sigma_x.item():.1e}, sigma_y {out.sigma_y.item():.1e} m\nangles {angles} rad\nquad k1 {k1} 1/m^2\ncorrector kicks (x, y) {kicks} rad")


def bunch_length_along_s(lattice: cheetah.Segment, beam: cheetah.Beam) -> tuple[list[float], list[float]]:
    """sigma_tau (um) at s = 0 and every element exit (moments; tracking is linear so they are exact)."""
    out, s, ss, taus = beam.as_parameter_beam() if isinstance(beam, cheetah.ParticleBeam) else beam, 0.0, [0.0], []
    taus.append(out.sigma_tau.abs().item() * 1e6)
    with torch.no_grad():
        for ele in lattice.elements:
            out = ele.track(out)
            s += ele.length.item()
            ss.append(s)
            taus.append(out.sigma_tau.abs().item() * 1e6)
    return ss, taus


def plot_comparison(lattices: dict[str, cheetah.Segment], beam: cheetah.Beam) -> plt.Figure:
    """plot_overview of each lattice ({"<label>: <detail>": lattice}) in its own column, with a summary under
    each, and the bunch length along s of all of them below (the last lattice in black)."""
    # cheetah's plotting calls .numpy() on element attributes, which fails on nn.Parameters
    lattices = {title: copy.deepcopy(lattice).requires_grad_(False) for title, lattice in lattices.items()}
    fig = plt.figure(figsize=(7.5 * len(lattices), 14.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[4.8, 1.2])
    columns = top.subfigures(1, len(lattices))
    for col, (title, lattice) in zip(columns, lattices.items()):
        lattice.plot_overview(incoming=beam, fig=col)
        col.suptitle(title, fontsize=11)
        col.axes[2].text(0.0, -0.45, summary(lattice, beam), transform=col.axes[2].transAxes, va="top", fontsize=8)
    # same scales for the beam plots, so the two columns compare directly
    for row in (0, 1):
        lo = min(c.axes[row].get_ylim()[0] for c in columns)
        hi = max(c.axes[row].get_ylim()[1] for c in columns)
        for c in columns:
            c.axes[row].set_ylim(lo, hi)

    ax = bottom.subplots()
    styles = [(f"C{i}", ("-", "--", ":")[i % 3]) for i in range(len(lattices) - 1)] + [("k", "-")]
    for (title, lattice), (color, ls) in zip(lattices.items(), styles):
        ax.plot(*bunch_length_along_s(lattice, beam), marker=".", ls=ls, color=color, label=title)
    ax.set(xlabel="s (m)", ylabel="sigma_tau at element exits (um)")
    ax.legend(fontsize=8)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="chicane run directories (with checkpoint.pkl)")
    parser.add_argument("--genome", default=None, help="ie: Q-Q-Q-C-B-B-C-B, default: see above")
    parser.add_argument("--closed", type=float, default=1.05e-3, help="|R16| (m), |R26| (rad) counted as closed")
    parser.add_argument("--reference", default="templates/chicane_reference.json")
    parser.add_argument("--out", default="chicane_vs_reference.png")
    args = parser.parse_args()

    genome, ga_lattice, beam, run_name = pick(args.runs, args.genome, args.closed)
    reference = cheetah.Segment.from_lattice_json(args.reference, dtype=torch.float64)
    fig = plot_comparison({f"GA ({run_name}): {genome}": ga_lattice, "hand-built: chicane_reference.json": reference}, beam)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"{genome} from {run_name}\n{summary(ga_lattice, beam)}\nwritten: {args.out}")
