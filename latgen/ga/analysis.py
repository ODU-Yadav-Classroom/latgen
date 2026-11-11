"""Tools to load, plot, and examine the results of a latgen GA run

Works from either a finished output_dir (data.csv / populations.csv / vocs.txt written by
Xopt's NSGA2Generator) or a live Xopt object, so the same plots work in a notebook right
after LatgenXoptGeneticAlgorithm.run_ga() or later on a cluster run's outputs.

Attributes:
    GARun: container for a run's evaluated candidates, per-generation populations, and VOCS
    genome_labels: readable genome strings, ie: "D-Q-D-B"
    pareto_table: non-dominated candidates of a generation as a summary DataFrame
    lattice_from_row: rebuild a candidate's optimized cheetah lattice from a data row
    plot_*: matplotlib figures for convergence, trade-offs, hypervolume, genes, diversity
    save_report: write all of the above to a directory

Example:
    run = GARun.from_output_dir("output_3")
    print(pareto_table(run))
    save_report(run, "output_3/report", genome_config=genome_config, beam=beam)
"""

from __future__ import annotations

import ast
import copy
import json
import os
from dataclasses import dataclass
from typing import Callable, Sequence

import cheetah  # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from latgen.ga.genes import Element
from latgen.ga.genome import LatgenGenomeConfig
from latgen.ga.lattice import (
    FIXED_CORRECTOR_LENGTH,
    FIXED_DIPOLE_LENGTH,
    FIXED_QUAD_LENGTH,
    apply_element_settings,
    lattice_genes,
)
from latgen.ga.xopt import non_dominated_mask

GENE_LABELS: dict[float, str] = {Element.D: "D", Element.Q: "Q", Element.B: "B", Element.C: "C"}
BEAM_COLUMNS = ("mu_x", "sigma_x", "mu_y", "sigma_y", "spot_size", "centroid")
FIXED_LENGTHS: dict[float, float] = {
    Element.D: 0.0,
    Element.Q: FIXED_QUAD_LENGTH,
    Element.B: FIXED_DIPOLE_LENGTH,
    Element.C: FIXED_CORRECTOR_LENGTH,
}


def nearest_gene_decoder(
    genes: Sequence[float] = tuple(GENE_LABELS),
) -> Callable[[float], float]:
    """Decoder matching LatgenGenomeConfig.decode_gene (current runs)."""
    arr = np.asarray(genes, dtype=float)
    return lambda x: float(arr[np.argmin(np.abs(arr - x))])


def legacy_int_decoder(x: float) -> float:
    """Decoder for runs made before nearest-gene decoding (bounds [min, max+1], int() truncation)."""
    return float(int(x))


@dataclass
class GARun:
    """A GA run's results.

    data: every evaluated candidate (Xopt's data). xopt_parent_generation = generation it was bred from.
    populations: the surviving population after each generation, xopt_generation = 1, 2, ...
    vocs: {"variables": {...}, "objectives": {...}, ...}
    """

    data: pd.DataFrame
    populations: pd.DataFrame
    vocs: dict
    decode: Callable[[float], float] = nearest_gene_decoder()

    def __post_init__(self):
        # populations.csv only keeps VOCS columns: pull the beam observables back in from
        # data so every objective set can be plotted/compared (ie: sigma_x when the
        # objectives are spot_size / centroid)
        missing = [
            c for c in (*BEAM_COLUMNS, "lattice_length")
            if c in self.data.columns and c not in self.populations.columns
        ]
        if missing:
            self.populations = self.populations.merge(
                self.data[["xopt_candidate_idx", *missing]], on="xopt_candidate_idx", how="left"
            )

        # runs made before spot_size / centroid were evaluated outputs
        for df in (self.data, self.populations):
            if "spot_size" not in df.columns:
                df["spot_size"] = np.hypot(df["sigma_x"], df["sigma_y"])
            if "centroid" not in df.columns:
                df["centroid"] = np.hypot(df["mu_x"], df["mu_y"])

    @classmethod
    def from_output_dir(
        cls,
        output_dir: str | os.PathLike,
        decode: Callable[[float], float] | None = None,
    ) -> GARun:
        data = pd.read_csv(os.path.join(output_dir, "data.csv"))
        populations = pd.read_csv(os.path.join(output_dir, "populations.csv"))
        with open(os.path.join(output_dir, "vocs.txt")) as f:
            vocs = json.load(f)
        return cls(data, populations, vocs, decode or nearest_gene_decoder())

    @classmethod
    def from_xopt(cls, X, decode: Callable[[float], float] | None = None) -> GARun:
        data = X.data.reset_index(drop=True)
        by_idx = data.set_index("xopt_candidate_idx")
        populations = pd.concat(
            [
                by_idx.loc[idx].reset_index().assign(xopt_generation=gen + 1)
                for gen, idx in enumerate(X.generator.history_idx)
            ],
            ignore_index=True,
        )
        return cls(
            data,
            populations,
            json.loads(X.vocs.model_dump_json()),
            decode or nearest_gene_decoder(),
        )

    @property
    def variable_names(self) -> list[str]:
        return sorted(
            self.vocs["variables"]
        )  # Xopt's own ordering (== genome order when zero-padded)

    @property
    def objective_names(self) -> list[str]:
        return list(self.vocs["objectives"])

    @property
    def constraints(self) -> dict[str, tuple[str, float]]:
        """VOCS constraints as {name: ("GREATER_THAN" | "LESS_THAN", value)}.

        Xopt saves them as {"type": "GreaterThanConstraint", "value": ...}; older vocs.txt
        files (and the VOCS input) use ["GREATER_THAN", value].
        """
        parsed = {}
        for name, spec in self.vocs.get("constraints", {}).items():
            if isinstance(spec, dict):
                op = "GREATER_THAN" if spec["type"] == "GreaterThanConstraint" else "LESS_THAN"
                parsed[name] = (op, float(spec["value"]))
            else:
                parsed[name] = (spec[0], float(spec[1]))
        return parsed

    def feasible(self, df: pd.DataFrame) -> pd.Series:
        """Rows that evaluated without error and satisfy every VOCS constraint
        (ie: lattice_length >= min_lattice_length)."""
        mask = ~df["xopt_error"].astype(bool)
        for name, (op, value) in self.constraints.items():
            mask &= df[name] >= value if op == "GREATER_THAN" else df[name] <= value
        return mask

    @property
    def valid_data(self) -> pd.DataFrame:
        """Evaluated candidates that are error-free and feasible."""
        return self.data[self.feasible(self.data)]

    @property
    def valid_populations(self) -> pd.DataFrame:
        """Surviving populations restricted to error-free, feasible individuals."""
        return self.populations[self.feasible(self.populations)]

    @property
    def n_generations(self) -> int:
        return int(self.populations["xopt_generation"].max())

    def generation(self, gen: int | None = None) -> pd.DataFrame:
        """Population after generation `gen` (default: final)."""
        gen = self.n_generations if gen is None else gen
        return self.populations[self.populations["xopt_generation"] == gen]

    def genomes(self, df: pd.DataFrame) -> np.ndarray:
        """Decoded gene IDs, shape (n_rows, genome_length)."""
        return np.vectorize(self.decode)(df[self.variable_names].to_numpy(dtype=float))


def genome_labels(
    run: GARun, df: pd.DataFrame, labels: dict[float, str] = GENE_LABELS
) -> pd.Series:
    """Readable genome per row, ie: "D-Q-D-B"."""
    return pd.Series(
        ["-".join(labels.get(g, str(g)) for g in genome) for genome in run.genomes(df)],
        index=df.index,
    )


def lattice_from_row(
    row: pd.Series, genome_config: LatgenGenomeConfig
) -> cheetah.Segment:
    """Rebuild the optimized lattice of a data.csv / Xopt.data row."""
    genome = genome_config.decode_genome(row)
    lattice = genome_config.to_randomized_lattice(genome)
    return apply_element_settings(copy.deepcopy(lattice), row.to_dict())


def pareto_table(
    run: GARun, gen: int | None = None, labels: dict[float, str] = GENE_LABELS
) -> pd.DataFrame:
    """Feasible, non-dominated candidates of a generation's population (default: final),
    with derived metrics.

    total_length uses the optimized drift lengths when element settings are available in data.
    """
    pop = run.generation(gen)
    pop = pop[run.feasible(pop)]
    front = pop[non_dominated_mask(pop[run.objective_names].to_numpy())]

    table = pd.DataFrame(
        {
            "xopt_candidate_idx": front["xopt_candidate_idx"].to_numpy(),
            "genome": genome_labels(run, front, labels).to_numpy(),
            **{obj: front[obj].to_numpy() for obj in run.objective_names},
            "spot_size": np.sqrt(
                front["sigma_x"] ** 2 + front["sigma_y"] ** 2
            ).to_numpy(),
            "centroid": np.sqrt(front["mu_x"] ** 2 + front["mu_y"] ** 2).to_numpy(),
        }
    )

    # optimized element settings live in data (not populations); join on candidate idx
    settings = run.data.set_index("xopt_candidate_idx").loc[table["xopt_candidate_idx"]]
    table["total_length"] = [
        _total_length(genome, row)
        for genome, (_, row) in zip(run.genomes(front), settings.iterrows())
    ]
    return table.sort_values("spot_size").reset_index(drop=True)


def _total_length(genome: Sequence[float], row: pd.Series) -> float:
    total = 0.0
    for i, gene in enumerate(lattice_genes(genome)):
        total += FIXED_LENGTHS.get(gene, 0.0)
        drift = row.get(f"ele_{i}_Drift")
        if gene == Element.D and isinstance(drift, (str, dict)):
            total += (ast.literal_eval(drift) if isinstance(drift, str) else drift)[
                "length"
            ]
    return total


# ============================== plots ==============================


def plot_objective_progress(run: GARun, log: bool = True) -> plt.Figure:
    """Best / median / worst of each objective in the surviving (feasible) population per generation."""
    objs = run.objective_names
    fig, axes = plt.subplots(1, len(objs), figsize=(4 * len(objs), 3.5), sharex=True)
    grouped = run.valid_populations.groupby("xopt_generation")[objs]
    best, med, worst = grouped.min(), grouped.median(), grouped.max()

    for ax, obj in zip(np.atleast_1d(axes), objs):
        ax.fill_between(
            best.index, best[obj], worst[obj], alpha=0.2, label="population range"
        )
        ax.plot(med.index, med[obj], lw=1, label="median")
        ax.plot(best.index, best[obj], lw=2, label="best")
        ax.set(title=obj, xlabel="generation")
        if log:
            ax.set_yscale("log")
        ax.grid(True, ls="--", alpha=0.5)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Objective convergence of the surviving population")
    fig.tight_layout()
    return fig


def plot_objective_pairs(
    run: GARun, pairs: Sequence[tuple[str, str]] | None = None, log: bool = True
) -> plt.Figure:
    """Every feasible candidate colored by generation; final non-dominated set outlined in red."""
    if pairs is None:
        objs = run.objective_names
        # two objectives: the actual front first, then how it splits into x / y
        pairs = [tuple(objs), ("sigma_x", "sigma_y")] if len(objs) == 2 else [("sigma_x", "sigma_y"), ("mu_x", "mu_y")]
    data = run.valid_data
    final = run.generation()
    final = final[run.feasible(final)]
    final_front = final[non_dominated_mask(final[run.objective_names].to_numpy())]

    fig, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 4.5))
    for ax, (x, y) in zip(np.atleast_1d(axes), pairs):
        sc = ax.scatter(
            data[x],
            data[y],
            c=data["xopt_parent_generation"],
            cmap="viridis",
            s=18,
            alpha=0.8,
            edgecolors="none",
        )
        ax.scatter(
            final_front[x],
            final_front[y],
            s=60,
            facecolors="none",
            edgecolors="red",
            linewidths=1.2,
            label="final non-dominated",
        )
        ax.set(
            xlabel=f"{x} ({run.vocs['objectives'].get(x, 'not an objective')})",
            ylabel=f"{y} ({run.vocs['objectives'].get(y, 'not an objective')})",
        )
        if log:
            ax.set(xscale="log", yscale="log")
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(fontsize=8)
    fig.colorbar(sc, ax=axes, label="parent generation")
    fig.suptitle("Candidates across generations")
    return fig


def hypervolume_history(run: GARun, log: bool = True) -> pd.Series:
    """Hypervolume of each generation's feasible population (0 if none are feasible).

    Objectives are (optionally log10-transformed, since they span orders of magnitude, then)
    normalized to [0, 1] with the ideal/nadir over the whole run; reference point = 1.1.
    Only comparable within a run.
    """
    from pymoo.indicators.hv import Hypervolume

    def transform(F):
        return np.log10(np.clip(F, 1e-30, None)) if log else F

    pops = run.valid_populations
    F_all = transform(pops[run.objective_names].to_numpy(dtype=float))
    ideal, nadir = F_all.min(axis=0), F_all.max(axis=0)
    # norm_ref_point=False: ref_point is already in the normalized [0, 1] space
    hv = Hypervolume(
        ref_point=np.full(F_all.shape[1], 1.1),
        norm_ref_point=False,
        zero_to_one=True,
        ideal=ideal,
        nadir=nadir,
    )

    history = {gen: 0.0 for gen in run.populations["xopt_generation"].unique()}
    for gen, pop in pops.groupby("xopt_generation"):
        history[gen] = hv.do(transform(pop[run.objective_names].to_numpy(dtype=float)))
    return pd.Series(history, name="hypervolume").sort_index()


def plot_hypervolume(run: GARun, log: bool = True) -> plt.Figure:
    hv = hypervolume_history(run, log)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hv.index, hv.to_numpy(), "o-", color="black", ms=4, lw=1)
    ax.set(
        xlabel="generation",
        ylabel="normalized hypervolume",
        title=f"Hypervolume ({'log10 ' if log else ''}objectives, run-normalized)",
    )
    ax.grid(True, ls="--", alpha=0.5)
    fig.tight_layout()
    return fig


def plot_gene_composition(
    run: GARun, labels: dict[float, str] = GENE_LABELS
) -> plt.Figure:
    """Left: element-type share of the population per generation. Right: per-position gene
    frequency in the final population (shows which lattice positions the GA has converged)."""
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.3]}
    )

    gens = sorted(run.populations["xopt_generation"].unique())
    for gene, label in labels.items():
        share = [np.mean(run.genomes(run.generation(g)) == gene) for g in gens]
        ax_l.plot(gens, share, "o-", ms=3, label=label)
    ax_l.set(
        xlabel="generation",
        ylabel="fraction of genes",
        ylim=(0, 1),
        title="Element-type share",
    )
    ax_l.grid(True, ls="--", alpha=0.5)
    ax_l.legend()

    final = run.genomes(run.generation())
    freq = np.array(
        [
            [np.mean(final[:, pos] == gene) for pos in range(final.shape[1])]
            for gene in labels
        ]
    )
    im = ax_r.imshow(freq, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax_r.set(
        yticks=range(len(labels)),
        yticklabels=list(labels.values()),
        xticks=range(final.shape[1]),
        xlabel="genome position",
        title="Final population: gene frequency per position",
    )
    for (i, j), v in np.ndenumerate(freq):
        ax_r.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if v > 0.6 else "black",
        )
    fig.colorbar(im, ax=ax_r)
    fig.tight_layout()
    return fig


def plot_diversity(run: GARun) -> plt.Figure:
    """Unique genomes in each population, the feasible share of each population (low values mean
    constraints such as min_lattice_length are too tight), and how many new children repeat an
    already-evaluated genome (wasted evaluations; high values mean the GA has stalled or mutation
    is too weak)."""
    gens = sorted(run.populations["xopt_generation"].unique())
    pop_unique = [
        len({tuple(g) for g in run.genomes(run.generation(g))}) / len(run.generation(g))
        for g in gens
    ]
    pop_feasible = [run.feasible(run.generation(g)).mean() for g in gens]

    seen: set[tuple] = set()
    parent_gens, repeat_frac = [], []
    for gen, batch in run.data.groupby("xopt_parent_generation"):
        genomes = [tuple(g) for g in run.genomes(batch)]
        repeat_frac.append(np.mean([g in seen for g in genomes]))
        parent_gens.append(gen)
        seen.update(genomes)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(gens, pop_unique, "o-", ms=4, label="unique genomes in population")
    ax.plot(gens, pop_feasible, "^-", ms=4, label="feasible fraction of population")
    ax.plot(
        parent_gens, repeat_frac, "s--", ms=4, label="children repeating a seen genome"
    )
    ax.set(
        xlabel="generation",
        ylabel="fraction",
        ylim=(-0.05, 1.05),
        title="Genome diversity",
    )
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_candidate(
    lattice: cheetah.Segment, beam: cheetah.ParticleBeam, title: str | None = None
) -> plt.Figure:
    """Beam centroid/size along a candidate's (optimized) lattice, with the element layout."""
    # cheetah's plotting calls .numpy() on element attributes, which fails on nn.Parameters
    lattice = copy.deepcopy(lattice).requires_grad_(False)

    fig = plt.figure(figsize=(10, 6))
    lattice.plot_overview(incoming=beam, fig=fig)
    if title:
        fig.suptitle(title)
    return fig


def save_report(
    run: GARun,
    out_dir: str | os.PathLike,
    *,
    genome_config: LatgenGenomeConfig | None = None,
    beam: cheetah.ParticleBeam | None = None,
    n_candidates: int = 3,
) -> pd.DataFrame:
    """Save every plot plus pareto.csv to out_dir. With genome_config and beam, also plots the
    beam through the top `n_candidates` (by spot size) final non-dominated lattices.
    Returns the pareto table."""
    os.makedirs(out_dir, exist_ok=True)

    figures = {
        "objective_progress": plot_objective_progress(run),
        "objective_pairs": plot_objective_pairs(run),
        "hypervolume": plot_hypervolume(run),
        "gene_composition": plot_gene_composition(run),
        "diversity": plot_diversity(run),
    }

    table = pareto_table(run)
    table.to_csv(os.path.join(out_dir, "pareto.csv"), index=False)

    if genome_config is not None and beam is not None:
        rows = run.data.set_index("xopt_candidate_idx")
        for rank, (_, cand) in enumerate(table.head(n_candidates).iterrows()):
            lattice = lattice_from_row(
                rows.loc[cand["xopt_candidate_idx"]], genome_config
            )
            figures[f"candidate_{rank}"] = plot_candidate(
                lattice,
                beam,
                title=f"#{rank} {cand['genome']}  spot={cand['spot_size']:.2e} m",
            )

    for name, fig in figures.items():
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    return table
