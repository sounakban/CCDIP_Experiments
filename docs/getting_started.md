# Getting started

Five short exercises, each runnable on a PC after [Installation](installation.md). Commands are run from the repository root. Outputs go to the git-ignored `temp/` folder.

## 1. Step the environment

```python
import gymnasium as gym
import drive_env                      # registers CarDrivingEnv-v0

env = gym.make("CarDrivingEnv-v0", seed=283, training_mode=False)
obs, info = env.reset()
print(obs.shape, env.action_space)    # (959,) Discrete(9): 137 rows x 7 features, nine actions

total = 0.0
for t in range(300):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    total += reward
    if terminated or truncated:
        break

mdp = env.unwrapped.mdp               # the simulator itself
print(t + 1, total, mdp.score, round(mdp.player.y, 1))   # steps, Gymnasium reward, task score, car's position in meters
```

What `total` and `mdp.score` mean:

- `total` is the **Gymnasium reward**, which is sparse: zero on an ordinary step, minus one on a collision, minus one when the step budget runs out. It exists for training and is not the task score. See [Rewards](environment/rewards.md).
- `mdp.score` is the **task score** a participant sees, starting at 500. Inside the Gymnasium wrapper its time penalty is switched off, so it falls only with collisions and missed flags (and jumps by 100 at the finish line); ten seconds of random driving costs it roughly 25 to 40 points.

Three constructor arguments matter for most users. `seed` fixes the sequence of routes: the environment draws a new map from one seeded generator at every reset, so two environments with the same seed see the same roads in the same order (see [Dynamics and maps](environment/dynamics.md) for why this is not the browser's route of the same seed). `training_mode=False` keeps the simulator's `mdp.objects` list in sync with its internal arrays; `observationHuman` and the video renderer read the arrays directly, none of which are necessary for training. So, leave it at the default `True` for training speed. `car_buffer_y_min`/`car_buffer_y_max` randomize traffic density (by modulating distance between cars) per episode, as training does; by default every episode uses the generator's gap of 3 rows.

## 2. Play it yourself

Open `index.html` in a desktop browser (see [Installation](installation.md) if the browser blocks local files). W and S accelerate and brake, A and D change lane; I, K, J and L do the same. The page plays all eight seeds in `MAP_SEEDS` (`drive_env/core/config.py`) in random order. At the end of each round it downloads the recorded episode as gzip-compressed, base64-encoded telemetry: the per-round layout the fitting code reads once decoded and placed in the dataset's export structure ([Telemetry and data](environment/telemetry.md)).

## 3. Roll out trained model

An example trained policy pair ships with the repository in `human_modeling/inference/checkpoint/`. Roll it out for 900 steps and render the rollout:

```bash
uv run python modules/hierarchical_model/SSP/simulate_hlp.py --run-dir human_modeling/inference/checkpoint \
    --max-steps 900 --output-video temp/smoke/rollout.mp4 --output-trace temp/smoke/rollout.jsonl
```

The video dims the cars the model is not attending to and marks its current subgoal, as in the animation on the [front page](index.md). The JSONL trace has one record per step with the chosen goal, the attention mask and the action. `--map-seed` picks the route (42 by default): the rollout drives the first episode after `reset()` of a `CarDrivingEnv` built with that seed. `--seed` seeds torch, which sets the random order in which the six nearest cars are placed into the policy's attention slots ([Subtask-selection policy](model/subtask_selection_policy.md#what-it-sees)); it does not change the route.

## 4. Train a toy policy pair

The two trainers run at toy sizes on a CPU; these commands check that training works, not that it produces a useful policy (the shipped checkpoint's policies were trained on a cluster for 0.8 and 1.5 billion frames, see [Subtask policy](model/subtask_policy.md) and [Subtask-selection policy](model/subtask_selection_policy.md)):

```bash
# a subtask policy
uv run python modules/hierarchical_model/SP/train_llp_PPO.py --out_path temp/smoke --exp_name sp_smoke

# a subtask-selection policy on top of the provided subtask policy
uv run python modules/hierarchical_model/SSP/train_hlp_PPO.py --llp_checkpoint_dir human_modeling/inference/checkpoint \
    --out_path temp/smoke --exp_name ssp_smoke
```

The second trainer has no default for `--llp_checkpoint_dir`: the subtask policy it builds on must always be named. Any directory holding `hrl_llp_metadata.json` and the weights (`model_final.pt` as the trainer writes them, or `llp_model_final.pt` as a run directory and the committed checkpoint carry them) will do.

## 5. Fit one human episode

Fitting recovers a participant's cognitive profile from one recorded episode. This command fits the smallest model variant to one episode:

```bash
uv run python -m human_modeling.inference.scripts.run_human_inference \
    --hlp-checkpoint-dir human_modeling/inference/checkpoint --results-dir temp/smoke/fit \
    --variants C_no_cognitive_cost --max-episodes 1
```

The output is one CSV row per episode and variant: the fitted coefficients, their posterior summaries and the episode log-likelihood. For a complete summary of the output CSV, see [Inference](model/inference.md) page.
