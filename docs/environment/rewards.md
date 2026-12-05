# Rewards

Three different reward signals live in this repository. These are:

| signal | who sees it | where it is defined |
|---|---|---|
| the **task score** | participants (and anyone reading `mdp.score`) | `CarMDP` in `drive_env/core/mdp.py` |
| the **Gymnasium reward** | a policy trained directly on `CarDrivingEnv` | `CarDrivingEnv.reward_sparse1` in `drive_env/interface_gym.py` |
| the **policies' own rewards** | the two policies of the included model, during their training | the two trainers under `modules/hierarchical_model/` |

## The task score

The score starts at 500 (half the map's row count, rounded to the nearest hundred), with the following penalties:

| event | change | simulator detail |
|---|---|---|
| every 2 seconds of driving | -1 | applied on every 60th frame |
| collision with a crashable object (car, deer, landslide) | -10 | the object is removed; a 0.4 s immunity window follows, so one contact is one collision |
| a flag passes the rear of the car uncollected | -1 | the flag is removed and the event is `miss:object_flag` |
| a flag is touched | 0 | the flag is removed and the event is `interact:object_flag` |
| the finish line | 0 in the browser | the Gymnasium wrapper sets a goal reward of 100 on the simulator but does not pass it on, see below |

Every step's change is returned by `CarMDP.step` as its reward and recorded in the telemetry frame; the event name is in the step's `info["event"]`.

## The Gymnasium reward

`CarDrivingEnv.step` does not return the score change. It returns a sparse signal:

| condition | reward |
|---|---|
| the step's event is a collision | -1 |
| the step budget runs out (truncation) | -1 |
| anything else, including reaching the finish line and collecting or missing a flag | 0 |

The wrapper also sets the simulator's time penalty to zero, so `mdp.score` inside a Gymnasium episode falls only with collisions and missed flags, and jumps by 100 at the finish line (the goal reward the wrapper sets on the simulator). A policy trained on this reward alone learns to avoid collisions and to finish; it has no reason to collect flags or to drive fast beyond the truncation deadline. The included model's policies therefore use their own shaped rewards, which are also used to control behavior under various cognitive profiles.

## The policies' rewards

- The **subtask policy** is rewarded for reaching a subgoal along the way, and penalized for missing the subgoal, slow driving, and executing different actions in consecutive timesteps (to prevent jittery behavior), plus a fraction of the Gymnasium reward (which captures the collision penalty). The terms and their defaults are arguments of its trainer, `modules/hierarchical_model/SP/train_llp_PPO.py`; the paper gives the full reward.
- The **subtask-selection policy** is rewarded per subtask with a sum of terms weighted by the cognitive profile: a collision penalty, an attentional cost per attended car per step, a penalty for choosing a near goal and a goal far from a flag. `hlp_collect_rollout` in `modules/hierarchical_model/SSP/hlp_core.py` computes it; the paper gives the full reward.

Neither of these is a property of the environment. A different model is free to train on the task score, on the sparse reward or on anything it computes from the observation.
