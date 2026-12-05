# Actions

The action space is `Discrete(9)`. A participant produces the same nine actions from the keyboard, one per frame, so human and policy actions are directly comparable.

| id | name | keys | longitudinal | lateral |
|---|---|---|---|---|
| 0 | `ACCEL` | W or I | accelerate | none |
| 1 | `LEFT` | A or J | none | one lane left |
| 2 | `RIGHT` | D or L | none | one lane right |
| 3 | `BRAKE` | S or K | brake | none |
| 4 | `IDLE` | no key | none | none |
| 5 | `ACCEL_LEFT` | W + A | accelerate | one lane left |
| 6 | `ACCEL_RIGHT` | W + D | accelerate | one lane right |
| 7 | `BRAKE_LEFT` | S + A | brake | one lane left |
| 8 | `BRAKE_RIGHT` | S + D | brake | one lane right |

The constants are attributes of `CarMDP` (`CarMDP.ACCEL` and so on). The subtask policy's code also keeps the two components of every action as vectors, `_ACTION_LAT` and `_ACTION_LON` in `modules/hierarchical_model/SP/hrl_llp_core.py`, which is how "the previous action" enters its observation.

## Action dynamics

**Longitudinal.** Accelerating adds 12 m/s² for one frame, braking subtracts 30 m/s², idling adds nothing; then a drag factor of 0.99 per frame applies and the speed is clamped to the 15 to 30 m/s band. Holding `ACCEL` from the minimum speed reaches the maximum in about three seconds; holding `BRAKE` from the maximum reaches the minimum in about half a second. Idling drifts the car down to the minimum speed in a little over two seconds.

**Lateral.** A lane change is a snap: the car jumps to the center of the adjacent lane on the frame the action is first seen, then ignores lateral input for 0.3 s (10 frames in practice). Any change of action, including `LEFT` to `ACCEL_LEFT`, resets the lockout immediately. If the target tile is not road (the edge of the road, an intersection boundary), nothing happens. There is no continuous sideways motion; the lateral velocity in the observation is ±1.3 m on the frame of a snap and zero otherwise, which is the only lateral-change signal a policy sees.

**On a slippery patch**, steering is overridden: on the frame the car enters the patch it is snapped one lane in a random direction, whatever key is held (when that lane exists; in the leftmost lane half of the draws leave the car in place), and for the following one to two seconds each steering press also snaps in a random direction.

Holding a key repeats its action every frame, so a held `LEFT` produces one lane change every 10 frames (1/3 s) until the car reaches the edge of the road.
