"""Osprey-agnostic interface for running latgen step by step

Attributes:
    DesignSession - set up a GA for a beam, run it in steps, and export the result
    StepReport - state of a run after a step, for the accept/iterate decision
    load_beam - distgen input -> cheetah ParticleBeam
    describe_beam - readable summary of a beam
"""

from .beam import describe_beam, load_beam
from .report import StepReport
from .session import DesignSession

__all__ = ["DesignSession", "StepReport", "describe_beam", "load_beam"]
