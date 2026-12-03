# CCDIP: Cognition-Conditioned Deep Inverse Planning

This codebase contains code for:
- A 2D driving simulator built for cognitive modeling in driving domains. The simulator can be used to collect human data and perform RL-based planning.
- A deep reinforcement learning model trained on a range of cognitive profiles that was used to model human behavior in the task.
- A Maximum Likelihood Estimation process for inferring human cognitive profiles from behavior


<p align="center">
  <img src="docs/media/construal.gif" alt="A CCDIP agent driving one of the experiment's routes: the participant's view beside the model's construal" width="446">
</p>

*Left: the driving task as a human participant sees it (browser interface). Right: the RL agent's view of the task. The cars it attends to stay solid, the cars it ignores fade, and the green circles are the subgoals it chooses along the way.*

**Documentation:** [docs/index.md](docs/index.md) describes the simulator (observations, actions, rewards, dynamics, maps, telemetry, graphics) and the included model (both policies, inference, and how a different RL model can be plugged in).


## A new task for studying attention-limited behavior

What makes the task usable for cognitive modeling:

- **One simulator everywhere.** The physics is a NumPy script. The same code runs in the browser (through Pyodide) for participants, in Gymnasium for training, and in the inference package for fitting, so a model is scored on exactly the dynamics a person experienced.
- **Reproducible routes.** Every map is generated from a construction seed, and every recorded episode stores its full map, so the road a participant drove can be rebuilt exactly for fitting or for another agent to drive.
- **Discrete, interpretable actions.** Nine actions (accelerate, brake, slide left or right into the adjacent lane, idle, and their combinations) map to WASD or IJKL keys for participants and to one discrete action space for policies.
- **Telemetry built in.** The browser build records every frame (`drive_env/core/telemetry.py`) and downloads each round as compressed text; decoded and gathered into the dataset's structure, these records are what the inference package reads.
  

## Package list

| stage | package | what it does |
|---|---|---|
| environment | `drive_env/` | the driving game: physics, procedural maps, flags, traffic; a Gymnasium interface for training and a Pyodide build for the browser experiment |
| subtask policy (SP) | `modules/hierarchical_model/SP/` | goal-conditioned low-level driving policy, trained with PPO against randomly sampled goals; acts on a *construed* state (masked cars are encoded as absent) |
| subtask-selection policy (SSP) | `modules/hierarchical_model/SSP/` | chooses, once per subtask, a goal (lane + forward distance) and a scope (which cars the SP sees), conditioned on the cognitive-profile vector θ; trained with PPO on top of the frozen SP |
| inference | `human_modeling/inference/` | fits θ and the heuristic weights to each human episode by maximum likelihood with exact gradients, builds a local posterior, compares model variants, validates fitted agents by rollout, and runs a synthetic recovery study |

Two names differ between the paper and the code. The code calls the SP the *LLP* (low-level policy, prefix `llp_`) and the SSP the *HLP* (high-level policy, prefix `hlp_`).

<!-- 
### Layout

| Path | Description |
|---|---|
| drive_env/                      |        the game (core/mdp.py is the simulator; core/maps/ generates roads)
| modules/hierarchical_model/SP/  |   SP training
| modules/hierarchical_model/SSP/ |  SSP training, policy loader, evaluation harness, rollout video, tests
| human_modeling/data/            |        exp1_filtered.zip: human experiment data (230 episodes, 39 participants, 6 routes)
| human_modeling/inference/       |   the inference package, its tests, the checkpoint and the stored results
| docs/                           |                       the simulator and model documentation, and the animation above (docs/media/)
| extras/server_instructions/     | NYU HPC setup notes and the Slurm job files of every cluster run -->


Each package has a `CONTEXT.md` describing its files and the data layouts they share.

## Installation

Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sounakban/CCDIP_Experiments.git
cd CCDIP_Experiments
uv sync                                   # everything in pyproject.toml
uv pip install torch                      # CPU build; see pytorch.org for a CUDA build
uv pip install pufferlib==3.0.0           # optional, Unix only: the vectorized training backend
```

torch is deliberately absent from `pyproject.toml` because the right build depends on the machine. Anything installed with `uv pip install` is outside `uv.lock`, so repeat those two lines after any later `uv sync`.

### Optional

Unzip the human data (only needed for cognitive profile inference):

```bash
python -c "import zipfile; zipfile.ZipFile('human_modeling/data/exp1_filtered.zip').extractall('human_modeling/data')"
```

Run the tests from the repo root (needs human data for inference tests):

```bash
uv run python -m pytest modules/hierarchical_model/SSP/tests human_modeling/inference/tests -q
```

## Quick start guide

This section provides commands for running the training and inference code with the scripts' default parameters. Every stage runs on a CPU at a small size. The commands check that the code works end to end; the trainers' defaults are far too small to train a useful policy, and training configurations that lead to meaningful behavior are provided in the [cluster job files](./extras/server_instructions/scripts/).

1. Training a tiny SP
```bash
uv run python modules/hierarchical_model/SP/train_llp_PPO.py --out_path temp/smoke --exp_name sp_smoke
```

2. Training a tiny SSP on the pre-trained SP provided in the repo
```bash
uv run python modules/hierarchical_model/SSP/train_hlp_PPO.py --llp_checkpoint_dir human_modeling/inference/checkpoint \
    --out_path temp/smoke --exp_name ssp_smoke
```

3. Rolling out the committed checkpoint and rendering it
```bash
uv run python modules/hierarchical_model/SSP/simulate_hlp.py --run-dir human_modeling/inference/checkpoint \
    --max-steps 900 --output-video temp/smoke/rollout.mp4 --output-trace temp/smoke/rollout.jsonl
```

4. Synthetic recovery (estimating cognitive profiles of agents with known ground truth values) at its smallest size, 2 agents x 2 maps
```bash
uv run python -m human_modeling.inference.scripts.run_synthetic_recovery \
    --hlp-checkpoint-dir human_modeling/inference/checkpoint --results-dir temp/smoke/recovery
```

5. Fitting one human episode under the smallest model variant
```bash
uv run python -m human_modeling.inference.scripts.run_human_inference \
    --hlp-checkpoint-dir human_modeling/inference/checkpoint --results-dir temp/smoke/fit \
    --variants C_no_cognitive_cost --max-episodes 1
```

To run the inference code, retraining a policy from scratch is not necessary. The pre-trained (SSP and corresponding SP) policy in [`human_modeling/inference/checkpoint/`](./human_modeling/inference/checkpoint/) can be used: `llp_model_final.pt` + `hrl_llp_metadata.json` (the SP and its training settings) and `hlp_model_final.pt` + `hlp_metadata.json` (the SSP, its settings, and the trained range of each θ coefficient).


## The browser experiment

The human data was collected with the game running in the browser. Open `index.html` in a desktop browser; Pyodide loads the environment. The page fetches the Python files, which many browsers refuse to do from a `file://` origin; if it does not start, serve the folder with `python -m http.server 8000` and open `http://localhost:8000/index.html`. Keys: W/S accelerate and brake, A/D change lane (or I/K/J/L). The page plays the eight seeds in `MAP_SEEDS` (`drive_env/core/config.py`) in random order and downloads each round's per-frame record ([Telemetry and data](docs/environment/telemetry.md)).


## Citation

```bibtex
@inproceedings{banerjee2027ccdip,
  title     = {Inferring Cognitive Profiles with Cognition-Conditioned Deep Inverse Planning},
  author    = {Banerjee, Sounak and Gopinath, Deepak Edakkattil and Yang, Bonnie and Sumner, Emily and Rosman, Guy and Vinitsky, Eugene and Ho, Mark K.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {TODO: replace with the final entry once the proceedings are out}
}
```

## License

See `LICENSE`.
