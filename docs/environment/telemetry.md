# Telemetry and data

Telemetry is the per-frame record the browser game writes and the fitting code reads. The example dataset shipped with the repository is a collection of such records.

## One recorded round

`drive_env/core/telemetry.py` holds the `Telemetry` class. The browser creates one per round, calls `reset_data(map, seed)` with the generated map and its construction seed, and then, after each simulator step, stores the frame as a pair:

```
data[step] = (observation, action)
```

where `observation` is the human-readable record (a Python dictionary) from `CarMDP.observationHuman` with the following five keys:

| key | type | content |
|---|---|---|
| `player` | dict | the ego car's `x`, `y`, `vx`, `vy` (meters, meters per second) |
| `objects` | list of dicts | one per object in the visible window: `name`, `x`, `y`, `vx`, `vy`, `width`, `length`, `interactable`, `crashable` |
| `reward` | float | the step's score change |
| `info` | dict | the step's event under the key `event` (`"collidable_ahead"`, `"crash:<kind>"`, `"interact:<kind>"`, `"miss:<kind>"` or `"goal"`); empty when there was none |
| `score` | float | the running score |

The observation represents the environment state captured **before** the step, and `action` is the integer action the participant took on it. The frame's `reward` and `info` fields are overwritten with the step's own outcome so that each entry is a self-consistent state, action, outcome triple. The dictionary key is the simulator's step counter.


At the end of an episode, `get_curr_data()` serializes the record as gzip-compressed, base64-encoded JSON with this layout:

```python
{
  "sub_id":   "test",                   # set by the recorder: "test" in this repo's browser build,
                                        # empty in the example dataset (the participant id is the
                                        # export's per-participant "id", see below)
  "map":      {"base": [...], "objects": [...], "plr_x": ..., "plr_y": ...},   # the full map
  "map_seed": 283,                      # the construction seed; None if the round was unseeded
  "config":   {"TILE_SIZE_M": 1.3, "FPS": 30, "FORWARD_RATIO": 0.9,
               "VISIBILITY_HEIGHT": 11, "LANECOUNT": 4, "BOUNDRY_WIDTH": 2},
  "data":     {"2": [observation, action], "5": [...], ...}
}
```

The `config` block records the geometry the round was played with, so a later reader can check it against the simulator it is about to use.

**Frame spacing.** The example dataset keeps every frame whose step produced a simulator event (a non-empty `info`: a crashable object close ahead in the car's lane, a collision, a flag collected or missed) or ended the round, and otherwise every third frame, so the keys run 2, 5, 8, ... with extra entries at events. The `index.html` build in this repository records every frame.

## The example dataset

`human_modeling/data/exp1_filtered.zip` unpacks to `exp1_filtered.json`:

| what | value |
|---|---|
| participants | 39 |
| episodes | 230, each one full route |
| distinct routes | 6 construction seeds: 283, 394, 762, 581, 659, and 264. 36 of the 39 participants drove all six |
| recorded frames | 241,349 (covering 526,187 simulator steps) |

The JSON is a list of participants. Each has an `id` and a `data` block whose `pageData_psych_drive` entry holds the visits; each visit's `data` list contains events, and those with `"event_type": "psychdrive_telemetry"` carry one round under `telemetry_uncompressed` in the layout above (already decoded, not base64).

## Loading episodes in Python

`human_modeling/inference/inputs.py` does the parsing:

```python
from human_modeling.inference.inputs import load_pilot_episodes, build_episode_state_action_arrays

episodes = load_pilot_episodes("human_modeling/data/exp1_filtered.json")   # 230 HumanEpisode
ep = episodes[0]
ep.subject_id, ep.num_steps        # participant id, number of recorded frames
ep.map_base                        # the route's rows
ep.steps[0]                        # one observationHuman frame
ep.actions[:10]                    # the actions, shape (N,)
ep.step_indices[:10]               # the simulator step of each frame

s, a, a_prev = build_episode_state_action_arrays(ep)
s.shape                            # (N, 959): each frame as the policy observation
```

`load_episode_maps` returns each episode's full map for rolling an agent out on the participant's own road. `build_episode_state_action_arrays` converts every frame, rebuilding the observation the policies see, and shifts the actions by one so that `a_prev` is the action of the previous recorded frame (idle before the first; with the dataset's frame spacing that can be up to three simulator steps earlier).

## Recording your own data

The browser build is the reference recorder: it downloads one file per round. In Python, `Telemetry` works the same way with any simulator loop; the validation harness's `RecordingEnv` (`human_modeling/inference/estimation/validate.py`) is an example that records a policy's rollout under the dataset's frame-spacing rule, so that simulated and human episodes can be compared with one metric function.
