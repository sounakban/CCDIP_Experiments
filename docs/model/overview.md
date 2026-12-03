# The model: cognition-conditioned deep inverse planning

CCDIP is a way of asking "what kind of driver would behave like this?" and getting a quantitative answer: a **cognitive profile**, a handful of numbers that say how much this person minds collisions, how costly attention is for them, and how they trade speed against the flags.

## The story without symbols

A driver cannot watch every car. The model assumes they cope by **subtasking**: again and again they pick a point a few meters ahead to drive to, decide which of the nearby cars they will keep an eye on while getting there, and drive to that point as if the other cars did not exist. When they arrive (or miss, or run out of patience) they pick the next point. The set of cars they chose to watch is their **construal** of the scene; the point is the **subgoal**.

What makes one driver differ from another is the price list they are implicitly using. The model's price list, the cognitive profile θ, has four entries that are fitted to people:

| coefficient | code name | what it prices |
|---|---|---|
| collision penalty | `hlp_collision_penalty` | each collision during a subtask |
| attentional cost | `hlp_cognitive_cost_coef` | each attended car, for each step of the subtask |
| goal-proximity cost | `hlp_goal_proximity_cost_coef` | choosing a near subgoal rather than a far one (a near one is safer but slower progress) |
| goal-flag distance penalty | `hlp_goal_flag_dist_penalty` | each meter between the subgoal and the nearest flag, beyond half a meter |

Two more entries exist in the code (a penalty per missed flag and a reward per collected flag) but are fixed at zero in the shipped checkpoint, so they are not fitted.

Training one policy per candidate profile would be hopeless. CCDIP instead trains **one** subtask-selection policy that takes θ as an input alongside the scene, by sampling a fresh θ for every training episode and paying it out in the reward. The trained network is thus a whole family of drivers at once, and asking "what would a driver with profile θ do here?" is a forward pass. Fitting a person is then an optimization over θ: find the profile under which their recorded actions are most likely. Because the policy is differentiable in θ, the fit uses exact gradients.

## The two policies

| stage | name | code name | package | what it does |
|---|---|---|---|---|
| driving | subtask policy, SP | low-level policy, LLP, prefix `llp_` | `modules/hierarchical_model/SP/` | given a subgoal and a construed scene (ignored cars erased), chooses one of the nine actions per frame |
| subtasking | subtask-selection policy, SSP | high-level policy, HLP, prefix `hlp_` | `modules/hierarchical_model/SSP/` | given the scene and θ, chooses the next subgoal (a lane and a distance ahead) and the construal (which of the six nearest cars to attend to) |

The SP is trained first, against random subgoals on roads whose traffic density is drawn per episode (no cars are hidden from it during its training), and then frozen. The SSP is trained on top of it, with the frozen SP driving inside every rollout. Each SSP decision opens a **block**: the SP drives for up to 100 frames, until it reaches the subgoal or passes it, and the block's reward is the θ-weighted sum of what happened in it.

The policies follow two naming conventions: these pages and the package directories call them SP and SSP, while the modules, functions and metadata keys inside the packages call them LLP and HLP.

## The included checkpoint

`human_modeling/inference/checkpoint/` holds an example trained policy pair shipped with the repository:

| file | content |
|---|---|
| `llp_model_final.pt` | the SP's weights |
| `hrl_llp_metadata.json` | the SP's training settings (goal range, sub-episode horizon, encoder sizes) |
| `hlp_model_final.pt` | the SSP's weights |
| `hlp_metadata.json` | the SSP's training settings, including the range of each θ coefficient it was trained over |

A training run of the SSP writes the same four files into its run directory, so a run directory and the committed checkpoint are interchangeable wherever a checkpoint is expected. θ given to the policy by name (`hlp_params_tensor` in `hlp_policy.py`) is clamped to the checkpoint's trained ranges, with a warning, because the network was never trained outside them; θ passed as a raw tensor (as the inference fit's gradient path and `hlp_eval` do) is not clamped, so those callers keep their values inside the ranges themselves.

## Inference

The inference package (`human_modeling/inference/`) turns the pair into a likelihood of a recorded episode. A person's subtasks are never observed, only their actions, so the package treats the sequence of subtasks as the hidden state of a hidden Markov model whose emissions are the SP's action probabilities and whose transitions are the SSP's subtask probabilities, and sums over every subtask sequence with a forward recursion. On top of that it adds four **heuristic** terms to the SSP's construal choice (how threatening the car ahead is, how many cars sit in the subgoal's path, how close the nearest and the average car are), each with a fitted weight, so the comparison of model variants can ask whether people's attention is explained by the policy alone. [Inference](inference.md) walks through it.

## Reading on

- [Subtask policy](subtask_policy.md): its inputs, reward and training.
- [Subtask-selection policy](subtask_selection_policy.md): its inputs, the block reward, θ, training and the loading API.
- [Inference](inference.md): fitting, variants, validation, recovery.
- [Using your own model](custom_models.md): where a different model plugs in.
