# Using your own model

The task was built to be reused. Four routes in, from the lightest to the deepest.

## 1. A different agent on the task

Treat `CarDrivingEnv` as any Gymnasium environment ([Getting started](../getting_started.md)). Two things make it a psychology task rather than a benchmark:

- **The human routes are available.** Each recorded episode carries its full map, and `FixedMapCarDrivingEnv` (in `human_modeling/inference/estimation/validate.py`) builds an environment on it, so an agent can be driven on exactly the roads the participants drove:

  ```python
  from human_modeling.inference.inputs import load_episode_maps
  from human_modeling.inference.estimation.validate import FixedMapCarDrivingEnv

  maps = load_episode_maps("human_modeling/data/exp1_filtered.json")
  env = FixedMapCarDrivingEnv(fixed_map=maps[0]["map"], training_mode=False)
  obs, info = env.reset()
  ```

- **Behavior can be compared on the same metrics.** `RecordingEnv` in the same file records a rollout under the dataset's frame-spacing rule, and `human_modeling/inference/estimation/markers.py` computes behavioral measures (collisions, lane changes, speed, evasive maneuvers when a car is a threat) from recorded frames, human or simulated alike.

The reward is yours to choose; see [Rewards](../environment/rewards.md) for the three signals already defined and what each omits.

## 2. A different policy pair

Train a subtask policy and a subtask-selection policy of your own and pass the run directory wherever a checkpoint is expected (`--hlp-checkpoint-dir`, `--run-dir`, `--llp_checkpoint_dir`). The inference package will then fit θ under your policies, provided they keep the two interfaces it relies on:

- the SP is an `Agent` from `modules/hierarchical_model/SP/hrl_llp_core.py` whose actor gives nine logits for the augmented observation;
- the SSP is an `HLPAgent` from `modules/hierarchical_model/SSP/hlp_core.py`, loaded by `load_hlp_policy`, and `hlp_all_goals_and_mask_logits` in `hlp_policy.py` returns its subgoal log-probabilities and construal logits for every candidate.

Changing θ's ranges, the number of attention slots or the subgoal grid needs no code change: all three are read from the checkpoint's metadata. Changing the network architecture means changing those two modules and their loaders. After training a new SSP, recalibrate the heuristic bounds (`calibrate_heuristic_bounds`, see [Inference](inference.md)).

## 3. A different likelihood model

If your model is not a policy pair at all, bypass the inference package's model and keep its data path and its statistics:

```python
from human_modeling.inference.inputs import load_pilot_episodes, build_episode_state_action_arrays

for ep in load_pilot_episodes("human_modeling/data/exp1_filtered.json"):
    s, a, a_prev = build_episode_state_action_arrays(ep)   # (N, 959) observations, (N,) actions
    log_likelihood = my_model.score(s, a, ep.map_base)     # your code
```

Write one row per episode with the columns the comparison scripts read by name: `subject_id`, `game_index` (the participant's episodes counted from 1 in file order), `n_free_params`, `n_frames` and `logL_mode`, and save it as `fit_variant_<name>.csv` next to the package's own fits. Both comparison scripts accept only variant names registered in `human_modeling/inference/variants.py`, so first add your model to `VARIANTS` as a `FitVariant` entry (`FIT_ORDER` and `ATTENTION_CHOOSING_VARIANTS` are derived from it); the file then enters `plot_model_comparison` and `participant_bic_tests` like any other variant.

## 4. Different subtasks, construals or heuristics

The model's structure is spread over three modules, each replaceable on its own:

| to change | edit |
|---|---|
| the candidate construals (which cars can be attended, how masks are enumerated) | `model/emission.py`, which builds the emission table per frame and construal |
| the heuristics added to the construal choice, or their bounds | `model/choice.py` (`HEURISTIC_BOUNDS` and the heuristic values) and `likelihood_grad.py` (`heuristic_features`) |
| the model variants compared (which coefficients are free, the nesting order) | `variants.py` (`FitVariant`, `FIT_ORDER`, `NESTED_PAIRS`) |
| when a subtask ends and how live subtasks carry over | `model/kernel.py` |

The test suite under `human_modeling/inference/tests/` checks each of these against the others (for instance that the NumPy and torch likelihoods agree, and that a larger variant never fits worse than the one it contains), so it is the place to start after any change.
