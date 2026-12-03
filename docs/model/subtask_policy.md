# The subtask policy (SP)

The low-level driver. Given a subgoal a few meters ahead and a scene in which the cars it is not attending to have been erased, it picks one of the nine actions every frame. The code calls it the LLP (low-level policy); its package is `modules/hierarchical_model/SP/`.

## What it sees

The SP's input is the environment observation ([Observations](../environment/observations.md)) with six values appended, built by `llp_augment_obs` in `hrl_llp_core.py`:

| values | meaning |
|---|---|
| the 959-value observation | with the ego car's absolute position zeroed; cars the SSP chose to ignore have their rows zeroed, so they look exactly like empty rows |
| `goal_dx`, `goal_dy` | the subgoal's offset from the car, meters |
| `ts_norm` | the fraction of the sub-episode's 100-frame horizon already used |
| `lat_prev`, `lon_prev` | the lateral (-1, 0, 1) and longitudinal (-1, 0, 1) components of the previous action |
| `env_reward_coef` | how much of the Gymnasium reward is blended into its own (see below); an input so one network serves every blend |

`GoalConditionedExtractor` runs the shared observation encoder (`MultiEncoder`: per-entity networks of width 64 for the ego row, 256 for tiles and 256 for objects, max-pooled) and appends the six values, the goal offset scaled by the window size. The actor and the critic are two-layer networks of width 256 on top; the actor outputs nine logits.

When the SSP drives it, the SP acts greedily (the arg-max action). For scoring a human action, the inference package reads the full softmax over the nine actions.

## Subgoals and construals during training

Training has no SSP yet. Every sub-episode the trainer samples a subgoal itself: a random lane center, and a distance ahead drawn uniformly between 0.2 m and 12 m. A sub-episode ends when the car comes within 1 m of the subgoal (reached), passes it (missed), or 100 frames elapse; then a new subgoal is drawn. Construals are not sampled during SP training; the trainer's environments randomize traffic density per episode instead (`car_buffer_y_min` and `car_buffer_y_max`), so the SP has seen sparse and dense roads.

## Reward

Per frame of a sub-episode (the trainer's arguments, recorded in `hrl_llp_metadata.json`):

| term | default (how it is applied) | when |
|---|---|---|
| `llp_reach_reward` | 0 (added) | the subgoal is reached |
| `llp_miss_penalty` | 0.3 (subtracted) | the car passes the subgoal without reaching it; the sub-episode ends |
| `llp_truncation_penalty` | 0 (subtracted, on top of the miss penalty) | the horizon runs out |
| `llp_speed_coef` | 0.005 per frame (subtracted) | every frame, so dawdling costs |
| `llp_action_switch_coef` | 0.007 per unit of change between consecutive actions (subtracted; up to 4 units, e.g. accelerate-left to brake-right) | every frame |
| `env_reward_coef` x Gymnasium reward | coefficient drawn uniformly in [0, 1] per sub-episode | the sparse collision and timeout signal of [Rewards](../environment/rewards.md) |

The timeout half of that signal cannot fire: the step budget is the time to the finish at 30% of the top speed, and the car cannot drop below 50% of it. So the Gymnasium reward's only penalty is -1 per collision, and `env_reward_coef` sets how heavily the SP is penalized for collisions.

The SP therefore learns to reach subgoals briskly and smoothly while avoiding collisions as much as the sampled blend asks it to.

## Training

`train_llp_PPO.py` is a PPO trainer in the cleanRL style with a tyro command line (every field of its `Args` dataclass is a flag; `--help` lists them). Defaults: a laptop smoke size (20,000 frames on 4 environments with 256-frame rollouts), hidden width 256, CUDA when available (`--no-cuda` to force the CPU). The vectorization backend is Gymnasium's asynchronous one by default; `--vectorization_mode puffer` uses pufferlib where it is installed.

The shipped SP (seed 83) was trained for 800 million frames on 432 environments with 256-frame rollouts, by the cluster job `extras/server_instructions/scripts/train_hlr_llp.sbatch`. Given the seed, rerunning that job on the cluster reproduces the committed weights bit for bit.

A laptop-sized check:

```bash
uv run python modules/hierarchical_model/SP/train_llp_PPO.py --out_path temp/smoke --exp_name sp_smoke
```

The run directory `<out_path>/<exp_name>__<date>__<timestamp>/` receives `model_final.pt`, `hrl_llp_metadata.json`, TensorBoard event files of the training curves and, when `--save_frequency` is above 0 (default 0, off; the cluster job uses 600), an intermediate `hrl_llp_step_<global step>.pt` checkpoint every that many iterations. Pass that directory to the SSP trainer as `--llp_checkpoint_dir`.

The SP package has no test suite of its own; its building blocks are exercised by the SSP tests (which drive it inside every rollout) and by the inference tests.
