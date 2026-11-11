---
summary: Lattice design with latgen, step by step with an accept / iterate decision
description: How to design an accelerator lattice with the latgen MCP tools and judge each step
---

# Lattice Design (latgen)

The `latgen` tools design a beamline lattice for an input beam. A genetic algorithm picks the
magnet sequence (quadrupoles Q, dipoles B, correctors C, each followed by a drift) and an
optimizer sets the magnet strengths and drift lengths. It minimizes the beam's **spot size** and
**centroid** (offset from the axis) at the lattice exit, within the length and beam-size limits.

## Procedure

1. **Set up.** From the user's request, choose the input beam (a distgen YAML file, default
   `templates/distgen30MeV.yaml`), the number of magnets, the allowed magnet types, and the
   length limits. Ask the user if something essential is missing. Call `create_design_session`
   and show the user the beam summary and the cost estimate.
2. **First step.** Call `run_generations` with a small step (3–5 generations).
3. **Judge every report.** The report gives measurements only; judging convergence is your
   job. Read the **Progress** table (per generation: best feasible spot size, and the
   hypervolume change from the previous generation, which measures how much the whole Pareto
   front improved). Compare runs only through this table, not raw hypervolume values from
   earlier reports (they are rescaled every report). Decide one of the following, and state
   the decision with a one-line rationale that cites numbers from the report:
   - **iterate**: the best spot size or the hypervolume is still improving and budget is left.
     Run another 3–5 generations.
   - **accept**: there is a feasible candidate and the run has converged, or the result
     already meets the user's stated goal. As a guideline, the run has converged when the
     best spot size has not improved and the hypervolume changed by less than about 1% per
     generation for the last 3 generations. Weigh this against the cost: with plenty of
     budget and fast steps, a slow but steady gain can be worth more generations; with
     slow steps or little budget left, accept sooner. A single generation with no change
     is not convergence, since GA progress comes in jumps.
     Call `accept_design`, by default for the smallest spot size, or for a Pareto candidate
     that better fits the user's goal (ie: a shorter lattice or a smaller centroid).
   - **stop**: the budget is exhausted. Accept the best feasible candidate if there is one;
     otherwise tell the user no feasible design was found and suggest what to change
     (more magnets, a longer lattice, a looser beam-size limit, a larger budget).
4. **Report.** Give the user the accepted genome, spot size, centroid, lattice length, and the
   exported file paths.

## Hard rules

- Never accept while the report says `no_feasible=True` (the tool refuses anyway).
- Never exceed the session budget. If the user wants more, create a new session and say so.
- Every number you report must come from a tool result.
