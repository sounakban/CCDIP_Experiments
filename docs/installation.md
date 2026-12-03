# Installation

The repository is a Python 3.13 project managed with [uv](https://docs.astral.sh/uv/). Every command in these pages is run from the repository root.

```bash
git clone https://github.com/sounakban/CCDIP_Experiments.git
cd CCDIP_Experiments
uv sync                                   # everything in pyproject.toml
uv pip install torch                      # CPU build; see pytorch.org for a CUDA build
uv pip install pufferlib==3.0.0           # optional, Unix only: the vectorized training backend
```

Two packages are installed by hand on purpose:

- **torch** is absent from `pyproject.toml` because the right build (CPU or a specific CUDA version) depends on the machine. Everything in the repository runs on the CPU build; the CUDA build only speeds up training and fitting.
- **pufferlib** is the vectorized-environment backend the trainers use on the cluster. It is only available on Unix. Without it the trainers fall back to Gymnasium's own asynchronous vectorization (`--vectorization_mode async`, the default), which is what the laptop commands in [Getting started](getting_started.md) use.

Anything installed with `uv pip install` sits outside `uv.lock`, so repeat those two lines after any later `uv sync`.

## The human data

An example dataset of human play ships with the repository as a zip. Unzip it once; every fitting script reads the JSON:

```bash
python -c "import zipfile; zipfile.ZipFile('human_modeling/data/exp1_filtered.zip').extractall('human_modeling/data')"
```

The JSON is about 900 MB and is git-ignored. Its layout is described in [Telemetry and data](environment/telemetry.md).

## Check the installation [optional]

```bash
uv run python -m pytest modules/hierarchical_model/SSP/tests human_modeling/inference/tests -q
```

The checkpoint-backed inference tests read the unzipped human data, so unzip it first.

## The browser game

The human experiment's interface needs no installation beyond a desktop browser: open `index.html` at the repository root. The page loads Pyodide (Python compiled to WebAssembly) and runs the same `drive_env` code the trainer uses. This build executes eight games with different routes and records every frame. The number of maps and which ones are played can be changed by using a different list of seeds in `MAP_SEEDS` (`drive_env/core/config.py`); the page plays one game per seed and shuffles their order in every session. The page fetches the Python files, which many browsers refuse to do from a `file://` origin; if it does not start, serve the folder instead:

```bash
python -m http.server 8000      # then open http://localhost:8000/index.html
```
