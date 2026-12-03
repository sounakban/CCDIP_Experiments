# The subtask-selection policy (SSP)

The high-level driver. Once per block it looks at the scene and the cognitive profile θ and chooses a subgoal and a construal; the frozen [subtask policy](subtask_policy.md) then drives the block. The code calls it the HLP (high-level policy); its package is `modules/hierarchical_model/SSP/`.

## What it sees

`build_hlp_input` in `hlp_core.py` assembles a 6,587-value input from the raw observation:

| part | size | content |
|---|---|---|
| processed observation | 137 x 46 = 6,302 | the observation after the shared normalization and one-hot expansion ([Observations](../environment/observations.md)) |
| car slots | 6 x 46 = 276 | the rows of the six nearest cars, one per slot; distance decides which six cars fill the slots, not their order: extraction puts real cars first, in no fixed distance order, then training, `hlp_eval` and `simulate_hlp` shuffle the slots at every decision, while the inference package keeps the extraction order; empty slots are zero |
| nearest flag | 3 | present or not, and its offset from the car |
| θ | 6 | each coefficient rescaled to [-1, 1] over the range it was trained on, so that it is on the same scale as the observation |

Cars beyond the six nearest are not candidates for attention and are hidden from the SP for the block.

## What it decides

A joint action with three parts, drawn from three heads of one network (`HLPAgent`):

| part | choices | head |
|---|---|---|
| lane | 4 | categorical |
| distance ahead | 24 bins of 0.49 m covering 0.2 m to 12 m | categorical |
| construal | one bit per car slot: attend or ignore | six Bernoulli bits |

The subgoal is the chosen lane's center at the chosen distance ahead. The construal head is **permutation-equivariant**: each car is scored against a pooled summary of all six and of the scene, so for a given subgoal the same six cars in a different slot order get the same decision. The subgoal is drawn first and never sees the construal, but the subgoal heads (like the critic) read the whole input, car slots included, through an ordinary MLP, so the order of the cars across the slots can shift the subgoal probabilities. On the committed checkpoint the shift is usually under one percentage point and occasionally changes the greedy distance bin. During a block the construal is held fixed; if a car leaves or enters the six-slot set the mask is re-mapped by car identity rather than re-decided.

A probability for every possible subgoal and construal, not just the sampled one, is what inference needs; `hlp_policy.py` exposes it (`hlp_all_goals_and_mask_logits`).

## The block reward

A block runs until the SP reaches or passes the subgoal or 100 frames elapse. At its close the SSP receives (`hlp_collect_rollout` in `hlp_core.py`):

```
r = - θ_collision  x (collisions in the block)
    - θ_cognitive  x (cars attended) x (frames in the block)
    - θ_proximity  x (1 - d_norm)                 d_norm = distance ahead, scaled to [0, 1] over 0.2..12 m
    - θ_flag_miss  x (flags missed)   + θ_flag_collect x (flags collected)
    - θ_goal_flag  x max(0, distance from the subgoal to the nearest visible flag - 0.5 m)
    + reach_reward x (subgoal reached) + env_reward_coef x (Gymnasium reward in the block)
```

The last line's two coefficients are zero in the shipped checkpoint's training run; its block reward is entirely θ-weighted. The attentional cost is charged per frame, so a longer block costs proportionally more attention, as it also carries proportionally more collision risk; the trade-off between the two therefore does not depend on the chosen subgoal distance. The half-meter hinge on the flag term makes zero attainable when a flag is in view. A fresh θ is drawn for every environment episode, uniformly over each coefficient's range, and the discount across blocks is 0.5.

## θ in the committed checkpoint

`hlp_metadata.json` records the ranges (`hlp_param_config`) in `HLP_PARAM_NAMES` order:

| coefficient | trained range | fitted to people? |
|---|---|---|
| `hlp_collision_penalty` | 0 to 10 | yes |
| `hlp_cognitive_cost_coef` | 0 to 0.15 | yes |
| `hlp_goal_proximity_cost_coef` | 0 to 6 | yes |
| `hlp_flag_miss_penalty` | fixed at 0 | no |
| `hlp_flag_collect_reward` | fixed at 0 | no |
| `hlp_goal_flag_dist_penalty` | 0 to 1.5 | yes |

The trainer's own default ranges differ from the checkpoint's: narrower for collision, attention and proximity, while the flag-miss penalty is free over 0 to 0.5 and the goal-flag penalty is fixed at 0, the reverse of the checkpoint's. The cluster job file carries the checkpoint's ranges. Whatever a checkpoint was trained with, its metadata is the source of truth: `hlp_params_tensor` in `hlp_policy.py` clamps θ given by name to it (with a warning), while θ passed as a raw tensor is used as given.

## Training

`train_hlp_PPO.py` is a PPO trainer with a tyro command line. Its size defaults are a laptop smoke (20,000 frames, 4 environments, 16 blocks per iteration). It must be told which SP to build on; there is no default:

```bash
uv run python modules/hierarchical_model/SSP/train_hlp_PPO.py --llp_checkpoint_dir human_modeling/inference/checkpoint \
    --out_path temp/smoke --exp_name ssp_smoke
```

`--llp_checkpoint_dir` is any directory with `hrl_llp_metadata.json` and the SP weights (`model_final.pt` or `llp_model_final.pt`). The SP-side settings (goal range, horizon, encoder sizes) are read from that metadata, never from the command line. `--num_hlp_steps` is the number of blocks per environment per PPO iteration; `--hlp_num_car_slots` the number of attention slots (6); `--hlp_hidden_size` the actor width.

The shipped SSP (seed 158) was trained for 1.5 billion frames on 432 environments with 200 blocks per iteration, actor width 128 and a critic twice as wide, by `extras/server_instructions/scripts/train_hlr_hlp.sbatch` (`SP_DIR` in the job file names the SP). Given the seed, rerunning the job on the cluster reproduces the committed weights bit for bit.

The run directory receives `hlp_model_final.pt`, `hlp_metadata.json`, copies of the SP's two files, TensorBoard event files of the training curves, intermediate `hlp_step_<N>.pt` checkpoints (every `--save_frequency` iterations) and one rendered rollout of the finished policy (`rollout.mp4` and `rollout_steps.jsonl`).

## Loading and querying a checkpoint

```python
import torch
from modules.hierarchical_model.SSP.hlp_policy import load_hlp_policy, hlp_params_tensor

agent, meta = load_hlp_policy("human_modeling/inference/checkpoint", device="cpu")
theta = hlp_params_tensor(meta, {"hlp_collision_penalty": 4.0, "hlp_cognitive_cost_coef": 0.05},
                          device=torch.device("cpu"))        # unspecified coefficients take their range midpoint
```

`hlp_eval.py` loads the whole hierarchy and rolls it out: `run(run_dir, thetas, ...)` returns per-environment metrics (cars attended per frame, crashes per episode and per 1,000 frames, flags collected and missed, chosen distances) for a batch of profiles, and `sweep(run_dir, name, values, sims)` varies one coefficient across values on identical routes: every value gets the same construction seeds, so roads and traffic do not differ between values. One input is not paired: at every decision `hlp_eval` puts the cars into the slots in a fresh random order, drawn separately for each environment, so the same scene can reach the network with its cars in different slots under two values. Because the subgoal heads read the slots in order (see *What it decides*), this adds a little noise to the differences between values, without biasing them. `plot_cost_performance.py` builds on `sweep`: it varies one coefficient (the attentional cost by default) over its trained range, plots average crashes per episode against the average number of cars attended per step (one point per value, with a band of ±1 standard error), and writes the sweep's metrics to CSV; its `--seed` makes the whole sweep reproducible.

## Rolling out to video

```bash
uv run python modules/hierarchical_model/SSP/simulate_hlp.py --run-dir human_modeling/inference/checkpoint \
    --max-steps 900 --output-video temp/rollout.mp4 --output-trace temp/rollout.jsonl
```

See [Graphics](../environment/graphics.md) for the options.

## Tests

```bash
uv run python -m pytest modules/hierarchical_model/SSP/tests -q
```
