# Lattice Generation

## Running Instructions on the ODU HPC
* Load the Python module: ```module load container_env pytorch-gpu/2.8.0```
* Setup environment through the utility script: ```make```
* Access the Conda environment through: ```crun -p ~/envs/latgen ...```

## Osprey Agent Setup
The Osprey app lives in `agent/` and wraps `latgen.api`
Osprey (2026.6.2) runs on Claude Code: Python >= 3.11, [uv](https://docs.astral.sh/uv/), the Claude Code CLI, and an LLM API key are required.

1. Install Osprey as an isolated uv tool, pinned to the current stable release:
   ```bash
   uv tool install osprey-framework==2026.6.2
   osprey --version
   ```
2. Generate the project into `agent/` (from this repo's root):
   ```bash
   osprey build agent --preset hello-world
   cd agent
   ```
3. Set the API key, either in the shell or in the generated env file (never commit `.env`):
   ```bash
   export ANTHROPIC_API_KEY="sk-ant-..."
   ```
   This doesn't seem specifically required if you are just using Claude code
4. Check the provider connection and launch:
   ```bash
   osprey health
   osprey claude chat
   ```

Notes:
* Use `osprey claude chat`, not bare `claude`
* The `agent/` directory has all the setup; this makes this a monorepo
