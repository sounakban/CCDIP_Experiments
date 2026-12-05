# Modeling and inference

The repository includes CCDIP (cognition-conditioned deep inverse planning), a model that infers a driver's **cognitive profile** from one recorded episode: a few numbers that capture the driver's risk preferences and attention limitations. This page outlines the model and points to the code that implements it. The method, its motivation and its results are described in the paper, *Inferring cognitive profiles with cognition-conditioned deep inverse planning* (full reference on the [front page](../index.md)).

## The model

A driver cannot watch every car. The model assumes they work in short **subtasks**: pick a point a few meters ahead to drive to (the **subgoal**), choose which nearby cars to keep watching (the **construal**), drive to the point as if the other cars were absent, then choose again.

A two-level hierarchical deep reinforcement learning policy carries this out:

| policy | package | what it does |
|---|---|---|
| subtask policy (SP) | `modules/hierarchical_model/SP/` | drives toward the subgoal, choosing one of the nine actions every frame; cars outside the construal are erased from its input |
| subtask-selection policy (SSP) | `modules/hierarchical_model/SSP/` | given the scene and the cognitive profile θ, chooses the next subgoal (a lane and a distance between 0.2 and 12 m ahead) and which of the six nearest cars to attend to |

The cognitive profile θ is a set of weights in the SSP's reward. Four of them are fitted to people:

| coefficient | code name | what it prices |
|---|---|---|
| collision penalty | `hlp_collision_penalty` | each collision during a subtask |
| attentional cost | `hlp_cognitive_cost_coef` | each attended car, for each frame of the subtask |
| goal-proximity cost | `hlp_goal_proximity_cost_coef` | choosing a near subgoal (safer, but slower progress) |
| goal-flag distance penalty | `hlp_goal_flag_dist_penalty` | each meter between the subgoal and the nearest visible flag, beyond half a meter |

Two further weights in the code, for missed and collected flags, are fixed at zero in the shipped checkpoint.

The SP is trained first, on randomly drawn subgoals, and then frozen. The SSP is trained on top of it, with a fresh θ drawn for every training episode and given to the network as an input, so one network represents a driver for every profile in the trained range. Both trainers (`train_llp_PPO.py` and `train_hlp_PPO.py`) use proximal policy optimization (PPO), a standard reinforcement-learning algorithm; [Getting started](../getting_started.md#4-train-a-toy-policy-pair) runs both at toy size.

## The shipped checkpoint

`human_modeling/inference/checkpoint/` holds a trained policy pair: the SP's weights and settings (`llp_model_final.pt`, `hrl_llp_metadata.json`) and the SSP's (`hlp_model_final.pt`, `hlp_metadata.json`, which also records the range each θ coefficient was trained over). The two policies were trained on a cluster for 0.8 billion (SP) and 1.5 billion (SSP) frames, by the job files under `extras/server_instructions/scripts/`. An SSP training run writes the same four files into its run directory, so that directory can stand in wherever a checkpoint is expected. In Python, `load_hlp_policy` in `modules/hierarchical_model/SSP/hlp_policy.py` loads the SSP with its metadata, and `hlp_params_tensor` in the same file turns θ given by coefficient name into the coefficient vector the policy's input builder expects (clamped to the trained ranges).

## Inference

A person's subtasks are never recorded, only their actions. `human_modeling/inference/` therefore scores an episode under a profile θ by summing over every possible sequence of subtasks: the SP gives the probability of each recorded action under each candidate subtask, and the SSP gives the probability of choosing each subtask (the subtask sequence is the hidden state of a hidden Markov model). The fit climbs this likelihood by gradient ascent to the best-fitting θ within the trained ranges, then describes a posterior distribution around it.

Four optional **heuristic** terms, each with its own fitted weight, can be added to the choice of construal: how threatening the car ahead is (its inverse time to collision), how many cars sit in the subgoal's path, the distance to the closest car, and the mean car distance. The model variants (`variants.py`) differ in which coefficients are free:

| variant | free coefficients |
|---|---|
| `C_no_cognitive_cost` | 3 of θ (attentional cost fixed at 0) |
| `B_no_heuristics` | all 4 of θ |
| `A_no_mean_distance` | 4 of θ and 3 heuristic weights |
| `A_full` | 4 of θ and 4 heuristic weights |
| `C_full_visibility` | those of `C_no_cognitive_cost`, with every car always attended (a sanity check) |

Fit every episode of the example dataset (`--max-episodes N` limits the run for a quick check):

```bash
uv run python -m human_modeling.inference.scripts.run_human_inference \
    --hlp-checkpoint-dir human_modeling/inference/checkpoint --results-dir temp/fit \
    --variants C_no_cognitive_cost B_no_heuristics A_no_mean_distance A_full
```

Each variant writes `fit_variant_<name>.csv`, one row per episode, with `subject_id`, `game_index`, `variant`, `n_free_params`, `n_frames`, the log-likelihood at the posterior mean and at the best fit (`logL_mean`, `logL_mode`), and for each coefficient its posterior mean (under its code name), best-fitting value (`mode_<coef>`), median and 5% and 95% quantiles (`<coef>_q50`, `<coef>_q05`, `<coef>_q95`) and the posterior mass within 5% of a trained bound (`<coef>_edge_mass`), followed by the four heuristic weights (`w_<name>`).

The rest of the pipeline is one module each under `human_modeling.inference` (run with `--help` for the options):

- `scripts.plot_model_comparison` and `scripts.participant_bic_tests` compare the variants by the Bayesian information criterion (BIC: the log-likelihood penalized for the number of free coefficients), per episode and per participant;
- `scripts.parameter_variance` reports how much of each coefficient's variance lies between participants;
- `estimation.validate` drives each fitted agent on its own participant's road and compares its behavior with the person's;
- `scripts.run_synthetic_recovery` and `scripts.analyze_param_recovery` simulate drivers with known profiles, refit them and report how well the profiles are recovered;
- `scripts.calibrate_heuristic_bounds` computes the bounds on the heuristic weights for a new checkpoint; the adopted values are copied into `HEURISTIC_BOUNDS` in `model/choice.py`.

Example results are under `human_modeling/inference/results/`.
