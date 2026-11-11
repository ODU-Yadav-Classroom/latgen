"""Entry point for ``python -m latgen_design`` (run with the latgen conda env's Python)."""

import os
import sys

# stdout carries the MCP protocol. Give the protocol its own copy of stdout and point
# file descriptor 1 at stderr, so prints from distgen/xopt/torch, including those of the
# GA's worker processes, cannot corrupt it.
_protocol_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = os.fdopen(_protocol_fd, "w")

from latgen_design.server import mcp  # noqa: E402  (after the stdout swap)

if __name__ == "__main__":
    mcp.run()
