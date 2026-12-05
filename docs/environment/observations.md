# Observations

The simulator exposes two views of the same state: a fixed-size numeric array for policies, and a dictionary of named fields for recording and inspection. Both describe only the **visible window**: the eight tile columns of the map and about twelve rows around the ego car, nine ahead and two behind.

## The policy observation: 137 rows x 7 features

`CarDrivingEnv` returns a flat `float32` vector of 959 values. Reshape it to `(137, 7)` and every row is one entity with the same seven features:

| column | feature | meaning |
|---|---|---|
| 0 | `x` | horizontal position, meters; relative to the ego car in every row but the first |
| 1 | `y` | vertical position, meters; relative to the ego car in every row but the first |
| 2 | `vx` | lateral velocity, relative to the ego car's |
| 3 | `vy` | forward speed, relative to the ego car's (positive means faster than the ego car) |
| 4 | `crashable` | 1 if touching the entity costs a collision |
| 5 | `interactable` | 1 if touching it is an interaction (flags) |
| 6 | `kind_id` | integer entity type, see the table below |

The rows are grouped:

| rows | content |
|---|---|
| 0 | the **ego car**: absolute `x`, `y` as a fraction of the map length, its own `vx` and `vy`, then zeros |
| 1 to 96 | the **tile mesh**: a 12-row by 8-column grid of road tiles around the car (nine rows ahead, two behind), each with its offset from the car and its tile type in `kind_id` |
| 97 to 136 | up to **40 objects** inside the visible window: cars, flags, hazards, signs; unused rows are all zero |

Objects fill their rows in the simulator's internal order, which is the order they were placed on the map, so a given car does not keep a fixed row from one step to the next. The Gymnasium `info` dict carries `obs_idx`, the internal object index behind each object row, for code that needs to track identity across steps (the subtask-selection policy does).

The encoder the policies share (`MultiEncoder` in `drive_env/interface_gym.py`) normalizes the array before it reaches any network: positions are divided by the window size in tiles (8 across, 11 up), velocities by the top speed (30 m/s), the ego car's absolute position is zeroed, and `kind_id` is expanded to a 40-way one-hot vector, giving 46 features per row. Each row is then passed through a small per-entity network and max-pooled over the tile rows and over the object rows separately, which makes the encoding independent of row order.

### Entity types

`kind_id` values come from `objectID_dict` in `drive_env/core/maps/objects.py`. The numbers are fixed because each is a one-hot position in the trained networks' input.

| id | entity | id | entity |
|---|---|---|---|
| 0 | the ego car | 19 | deer sign |
| 1 | asphalt road tile | 21 | landslide sign |
| 2 | finish-line tile | 23 | rail sign |
| 3 | boundary tile (also forest boundary) | 25 | slippery-road sign |
| 5, 7, 8 | the three car types | 29, 30 | yellow and green traffic light |
| 14 | landslide | 31 | slippery road tile |
| 15 | railway crossing | 34 to 38 | the other scenery boundaries (green peaks, residence, snowy forest, snowy peaks, intersection) |
| 16, 17 | deer crossing leftwards, rightwards | 39 | flag |

## The human-readable observation

`CarMDP.observationHuman(window)` returns a dictionary with native Python types, ready for JSON. This is the format the browser records and the fitting code reads:

```python
{
  "player":  {"x": 4.55, "y": 1186.93, "vx": 0.0, "vy": 15.34},   # meters, meters per second
  "objects": [ {"name": "car_enemy2", "x": ..., "y": ..., "vx": ..., "vy": ...,
                "width": 0.8, "length": 1.2, "interactable": False, "crashable": True}, ... ],
  "reward":  0.0,            # the task score change this step
  "info":    {},             # the step's event, e.g. {"event": "crash:car_enemy"}
  "score":   477.0           # the running task score
}
```

Positions and velocities here are absolute, in meters. `drive_env/core/data_converter.py` turns such a frame back into the 137 x 7 policy observation (`human_to_rl_observation`), so a recorded human frame can be scored by a policy as a live frame would be, up to the rounding of the recorded values (positions to 4 decimals, velocities to 6).

## Two observations the policies add

The policy pair does not consume the raw array directly:

- The subtask policy appends six values: its subgoal's offset from the car (two values), the share of its 100-frame time limit already used, the two components of its previous action, and how heavily it is penalized for collisions ([Modeling and inference](../model/modeling_and_inference.md)).
- The subtask-selection policy extracts the six nearest cars into dedicated slots, appends the nearest flag and the cognitive profile, and hides cars from the subtask policy by zeroing their rows ([Modeling and inference](../model/modeling_and_inference.md)).
