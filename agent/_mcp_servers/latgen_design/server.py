"""latgen MCP tools: set up a lattice design for a beam, run it in steps, accept a result

The accept / iterate decision is made by the agent (see .claude/rules/latgen-design.md),
from the StepReport returned after every step. The tools only enforce hard limits:
the generation budget, and no accept without a feasible candidate.

Environment:
    LATGEN_ROOT: latgen repository root, relative distgen paths are resolved against it
    LATGEN_OUTPUT_DIR: where accepted designs are exported (default: ./latgen_designs)
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import matplotlib
from mcp.server.mcpserver import Context, MCPServer  # mcp 2.x (FastMCP in 1.x)

# headless: report plots are drawn in worker threads, where a GUI backend crashes
matplotlib.use("Agg")

from latgen.api import DesignSession, StepReport, describe_beam, load_beam

LATGEN_ROOT = Path(os.environ.get("LATGEN_ROOT", ".")).resolve()
OUTPUT_DIR = Path(os.environ.get("LATGEN_OUTPUT_DIR", "latgen_designs")).resolve()

mcp = MCPServer("latgen")


@dataclass
class _Entry:
    session: DesignSession
    settings: dict
    report: StepReport | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_sessions: dict[str, _Entry] = {}


def _get(session_id: str) -> _Entry:
    if session_id not in _sessions:
        raise ValueError(f"Unknown session '{session_id}'. Known: {sorted(_sessions) or 'none'}.")
    return _sessions[session_id]


def _lines(values: dict) -> str:
    return "\n".join(f"  {key}: {value}" for key, value in values.items())


@mcp.tool()
def create_design_session(
    genome_length: int,
    max_lattice_length: float,
    distgen_input: str = "templates/distgen30MeV.yaml",
    allowed_elements: list[str] | None = None,
    min_lattice_length: float = 0.0,
    max_beam_size: float | None = 5e-3,
    population_size: int = 20,
    restarts: int = 2,
    iterations: int = 300,
    max_generations: int = 30,
) -> str:
    """Set up a lattice design for an input beam. Nothing runs until run_generations.

    The GA searches magnet sequences (each magnet is followed by an optimized drift) and
    optimizes their settings to minimize the exit spot size and centroid.

    Args:
        genome_length: number of magnets in the lattice
        max_lattice_length: maximum total lattice length (m)
        distgen_input: distgen YAML file describing the input beam (relative to the latgen repo)
        allowed_elements: magnet types to use: "Q" quadrupole, "B" dipole, "C" corrector
            (default ["Q", "C"])
        min_lattice_length: minimum total lattice length (m)
        max_beam_size: limit (m) on the rms beam distance from the axis at every element, null for none
        population_size: GA population size
        restarts: starting points optimized per candidate (more = less noisy, slower)
        iterations: L-BFGS iterations per starting point
        max_generations: hard budget on the total number of generations
    """
    path = Path(distgen_input)
    if not path.is_absolute():
        path = LATGEN_ROOT / path
    beam = load_beam(path)

    settings = {
        "distgen_input": str(path),
        "genome_length": genome_length,
        "max_lattice_length": max_lattice_length,
        "allowed_elements": allowed_elements or ["Q", "C"],
        "min_lattice_length": min_lattice_length,
        "max_beam_size": max_beam_size,
        "population_size": population_size,
        "restarts": restarts,
        "iterations": iterations,
        "max_generations": max_generations,
    }
    session = DesignSession(
        beam,
        **{key: value for key, value in settings.items() if key != "distgen_input"},
    )

    session_id = f"s{len(_sessions) + 1}"
    _sessions[session_id] = _Entry(session, settings)

    per_generation = population_size * restarts
    return (
        f"Created session {session_id}.\n"
        f"Input beam:\n{_lines(describe_beam(beam))}\n"
        f"Settings:\n{_lines(settings)}\n"
        f"Cost: {per_generation} inner optimizations per generation, "
        f"at most {per_generation * max_generations} in total."
    )


@mcp.tool()
async def run_generations(session_id: str, n_generations: int, ctx: Context) -> str:
    """Run more GA generations (capped by the session's budget) and return the step report.

    Read the report and decide: accept the design, run more generations, or stop.
    """
    entry = _get(session_id)
    if not entry.lock.acquire(blocking=False):
        return f"Session {session_id} is already running a step."
    try:
        # one generation at a time, with a progress notification after each, so the
        # client knows the server is alive during long steps (and does not time out)
        start = time.perf_counter()
        for i in range(n_generations):
            entry.report = await anyio.to_thread.run_sync(entry.session.run, 1)
            await ctx.report_progress(i + 1, n_generations, f"generation {entry.report.generation}")
            if entry.report.budget_exhausted:
                break
        if entry.report is None:  # n_generations < 1
            return "Nothing ran: n_generations must be at least 1."
        entry.report.elapsed_s = time.perf_counter() - start
    finally:
        entry.lock.release()
    return entry.report.to_text()


@mcp.tool()
def get_report(session_id: str) -> str:
    """The latest step report of a session."""
    entry = _get(session_id)
    if entry.report is None:
        return f"Session {session_id} has not run any generations yet."
    return entry.report.to_text()


@mcp.tool()
def list_sessions() -> str:
    """All design sessions of this server, with their progress."""
    if not _sessions:
        return "No sessions."
    return "\n".join(
        f"{session_id}: {entry.session.generations_run}/{entry.session.max_generations} generations, "
        f"genome_length={entry.settings['genome_length']}, elements={entry.settings['allowed_elements']}"
        for session_id, entry in _sessions.items()
    )


@mcp.tool()
async def accept_design(session_id: str, candidate_idx: int | None = None) -> str:
    """Accept a design and export it: lattice (cheetah JSON), summary, and report plots.

    Args:
        session_id: the session to accept
        candidate_idx: xopt_candidate_idx from the Pareto table, null for the smallest feasible spot size
    """
    entry = _get(session_id)
    if entry.report is None or entry.report.no_feasible:
        return "Cannot accept: there is no feasible candidate yet. Run more generations or stop."

    out_dir = OUTPUT_DIR / session_id
    paths = await anyio.to_thread.run_sync(entry.session.export, out_dir, candidate_idx)
    return "Exported:\n" + _lines(paths)
