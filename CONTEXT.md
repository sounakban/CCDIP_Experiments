# CCDIP — repository context

What the repository contains: structure, the data that flows between its parts, and the dependencies. Each package's `CONTEXT.md` describes that package's files. `README.md` has the setup and the smoke-test commands; the cluster job files under `extras/server_instructions/scripts/` reproduce the paper.

## Top level

```
drive_env/                  the driving game, its Gymnasium interface and the browser build
modules/hierarchical_model/SP/  subtask policy (code name LLP): goal-conditioned low-level driving
modules/hierarchical_model/SSP/ subtask-selection policy (code name HLP): goal + scope, conditioned on θ
human_modeling/data/        exp1_filtered.zip -> exp1_filtered.json, the human telemetry
human_modeling/inference/   cognitive-profile inference, model comparison, recovery, validation
extras/server_instructions/ NYU HPC notes and Slurm job files
docs/                       simulator and model documentation (Markdown, GitHub-rendered); docs/media/ holds the README animation
zensical.toml               builds docs/ into a documentation site (Zensical)
.github/workflows/docs.yml  builds that site and publishes it to GitHub Pages
index.html                  browser entry point (Pyodide)
pyproject.toml, uv.lock     dependencies (Python >= 3.13); torch and pufferlib are installed separately
```

`temp/` (gitignored) takes scratch output: smoke runs, and cluster job results before they are copied into the tracked `human_modeling/inference/results/`.

## drive_env/ — the game

The simulator, its Gymnasium wrapper, the browser build and the renderer; described in `drive_env/CONTEXT.md`. The one fact every other package depends on: the observation is 137 rows x 7 features (ego, 96 tile-mesh rows, up to 40 objects), flattened to 959 floats, and a map is fully determined by its construction seed and the generator's arguments (a recorded episode also stores its full map, which is what the inference package uses).

## The hierarchy

The SSP observes the processed state, up to K = 6 car slots, the nearest flag and θ (scaled to -1..1), and emits a goal (lane x forward-distance bin) and a car mask. The SP then drives toward that goal for one sub-episode, seeing only the unmasked cars (masked cars are encoded exactly like absent ones). θ enters the SSP's reward as per-coefficient penalties (collision, attentional cost per attended car per step, goal proximity, goal-flag distance); each coefficient is sampled per episode from a trained range recorded in `hlp_metadata.json`. `hlp_params_tensor` clamps θ given by name to those ranges; θ passed as a raw tensor (the inference fit's gradient path, `hlp_eval`) is not clamped, so those callers stay inside the ranges themselves.

The pair used by every paper result is committed in `human_modeling/inference/checkpoint/`.

## The human data

`exp1_filtered.json`: 230 episodes from 39 participants on 6 distinct routes (241,349 recorded frames), each episode a dict of telemetry frames keyed by simulator step (`telemetry.py` format) with its full map and construction seed. The inference package reads the JSON directly; the zip is the tracked copy.

## Dependencies

`pyproject.toml`: gymnasium, numpy, scipy, statsmodels (participant tests), matplotlib, loguru, tqdm, tyro (trainer CLIs), tensorboard (training curves), pygame and imageio[pyav] (videos), pytest. Installed separately: torch (CPU or CUDA build per machine) and, for cluster training only, pufferlib (vectorised environments). The `docs` dependency group holds zensical, used only to build the documentation site.
