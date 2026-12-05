# Dynamics and maps

Everything on this page except the episode truncation limit for RL training (`drive_env/interface_gym.py`) is implemented in `drive_env/core/`: the simulator (`mdp.py`), the shared environment properties (`config.py`), the map generator (`maps/mapgenerator.py`) and the object registry (`maps/objects.py`). The same files run in the browser through Pyodide, so a model is scored on exactly the dynamics a participant experienced.

## Units and time

| quantity | value |
|---|---|
| frame rate | 30 frames per second; every physical rate is per second and integrated with $\Delta t = 1/30$ s |
| tile | squares with an edge length of 1.3 m; positions are distances (in meters) from the top-left corner of the map (origin) |
| forward direction | decreasing `y`; the car starts near the bottom row and the finish line is near the top |
| map width | 8 tiles: 4 lane and 4 boundary (2 on each side) columns |
| visible window | 8 columns by 11 rows; 90% of the rows are ahead of the ego car |

## The ego car

Implemented in `CarMDP._update_player_physics` (`mdp.py`). The tile properties it reads are in `maps/objects.py`; the frame rate and top speed are in `config.py`.

1. **Forward speed.** The ego's velocity ($v_y$) at any moment is computed as $\operatorname{clamp}\big(0.99\,(v_y + a\,\Delta t),\ 15,\ 30\big)$, where $\operatorname{clamp}(x, l, h)$ limits $x$ to the interval $[l, h]$, and $a$ = 12 m/s² for accelerate, -30 m/s² for brake, 0 for idle. The car's $y$ decreases by $v_y\,\Delta t$.
1. **Steering.** A steering action snaps the car to the center of the adjacent lane (in the direction of steering), then locks steering out for 0.3 s (10 frames) to prevent accidental multi-lane shifts. A held key therefore repeats the change every 10 frames, and because any change of action resets the lockout, alternating presses shift lanes faster still.
1. **Road friction.** The active tile (that the ego car is on at any moment) scales acceleration and braking through its `accel_mult`, with values below 1 weakening both actions. A tile is slippery (laterally) if its flag variable `steer_mult` is **not** set to 1.
1. **Slip conditions.** Driving onto a slippery tile has two effects. First, the car is snapped one lane in a random direction, when that lane exists (in the leftmost lane, half of the draws leave the car in place). Second, a slip window is initiated that causes the car to keep slipping (every steering press snaps the car in a random direction) for the next one to two seconds. All random choices are seeded to keep episodes reproducible.
1. **Road edges.** A road-edge test checks for overlap with boundary tiles 0.65 m (half a tile) to each side of the car's center; if either probe leaves the road the car is pushed back onto the nearest legal tile.
1. **Collisions.** Among the crashable and interactable objects in the car's lane corridor, the first overlapping collision box is resolved. The object applies its reward and disappears. Collisions with crashable objects also cause the ego to bounce away: a side hit pushes the car back to its own side and re-centers it in its lane and a front or rear hit pushes it back along the road and cuts its forward speed to zero (the minimum-speed clamp restores it on the next frame). After a crash, a 0.4 s immunity window is initiated, during which the only effect of a collision is bouncing away from the object.

## Traffic

Implemented in `CarMDP._update_object_physics` (`mdp.py`), which runs right after the ego car's update in every frame. `CarMDP.step` picks the active set described below. Each object's top speed is in `maps/objects.py`.

Other cars drive up the road in their lane. Each has a top speed $v_{\max}$ (up to 65% of the ego car's top speed: 19.5 m/s), which it holds on a free road. Each vehicle also has two personality factors: a speed multiplier that determines its individual top speed (with a base value of 19.5 m/s); a gap multiplier that determines the maximum following distance $D$ (with a base value of 20 m). The two factors are not random: they are assigned by the object's position in the map's object list (every object counts, not only cars), the speed factor cycling through 85, 90, 95 and 100% and the gap factor through 80, 90, 100, 110 and 120%. Removing an object (a collision, or a flag collected or passed) moves every object after it up one position in the list, so a car's personality factors can change during an episode. When a car detects a crashable object (which includes the ego car) ahead in its lane, it updates its speed $v$ in three steps. It first computes its target velocity ($v_{\text{target}}$) based on its current distance ($d$) from the crashable object ahead ($d = \infty$ if there are none):

$$
v_{\text{target}} = v_{\max}\,\operatorname{clamp}\!\left(\frac{d - 5}{D - 5},\ 0,\ 1\right)
$$

$v_{\text{target}}$ is the speed the car aims for, which is $v_{\max}$ as long as the gap is at least $D$ ($d \ge D$), falling linearly to zero as the gap closes from $D$ to 5 m (minimum allowed following distance). With the target velocity computed, we then compute the maximum allowed braking ($b$) as a clamped hyperbolic function of the distance $d$, to ensure a natural braking behavior:

$$
b = 12\,\operatorname{clamp}\!\left(\frac{D - 5}{\max(d,\ 5.1) - 5},\ 1,\ 8\right)
$$

$b$ is the hardest the car may brake at any point in time, which is 12 m/s² when the car's distance from the object ahead is the maximum following distance ($d = D$), growing in inverse proportion to the gap left above 5 m, up to 96 m/s². The 5.1 in the denominator is used to prevent negative values and keep the fraction finite. The car's velocity at each frame is then:

$$
v \leftarrow \operatorname{clamp}\!\big(v + \operatorname{clamp}(v_{\text{target}} - v,\ -b\,\Delta t,\ 1.5\,\Delta t),\ 0,\ v_{\max}\big)
$$

The new speed moves toward $v_{\text{target}}$, rising by at most 1.5 m/s² and falling by at most $b$, and stays between 0 and $v_{\max}$. The car's $y$ then decreases by $v\,\Delta t$. Cars never change lane.

Only objects within 100 m of the ego car are simulated (active set), and only they can appear in the observation. The active set is refreshed every half second. Cars are placed at rest and start accelerating when they join the active set, about 85 m before they can come into the 13 m of visible road ahead. A car coming into view is therefore already moving.

Deer walk across the road at under one meter per second and wrap around to the other side once they leave the map's width, so a deer keeps crossing until it is hit or left behind.

## Signs

A sign is pinned about three meters ahead of the ego car from the moment the car is within 12 m of it until the car is 26 m past the sign's original position, which is where the hazard it announces appears (20 rows ahead). A sign therefore stands still for a few seconds instead of scrolling past, which gives participants time to perceive the content of the sign.

## Maps

A map is a dictionary with four keys, with only list, string, and integer type values. So it saves directly as a JSON object; a recorded episode stores it under `map`. The saved copy differs in one detail: JSON does not support tuples, so an object entry such as `("TrafficlightYellow", {"x": 5, "y": 988})` is saved as the list `["TrafficlightYellow", {"x": 5, "y": 988}]`. The simulator reads both forms the same way. Each map contains the following four keys:

- `base`: The tile layout; a string of characters per row representing the tile configuration for that row. Row 0 is the far end of the road and the last row lies just behind the start. Each character is a tile type from `TILE_TYPES` in `maps/objects.py`: `.` is normal road and `x` is the finish line; impassable roadside tiles include `#` (plain), `F` (forest), `G` (green peaks), etc.
- `objects`: The placed objects; each entry a pair of a name from `OBJECTS` in `maps/objects.py` (such as `"Flag"`, `"EnemyCar1"` or `"SignDeer"`) and a dictionary with its tile column `x` and row `y`. Cars also carry their starting velocity `vx`, `vy`, which the generator sets to zero, so they start at rest. Everything else about an object (size, whether it crashes, reward, top speed) comes from its `OBJECTS` entry. Each object starts at the center of its tile.
- `plr_x`, `plr_y`: the ego car's start column and row. The generator picks a random lane and row 1,030, the fourth row from the bottom.

`MapGenerator(seed=...).generate_map()` builds a map deterministically from an integer seed. The following code can be used to generate and inspect a sample map:

```python
from drive_env.core.maps.mapgenerator import MapGenerator
from drive_env.core.config import SECTION_LENGTH, SECTION_COUNT, LANECOUNT, BOUNDRY_WIDTH

m = MapGenerator(section_length=SECTION_LENGTH, section_count=SECTION_COUNT,
                 lanecount=LANECOUNT, boundry_width=BOUNDRY_WIDTH, seed=283).generate_map()
m["base"][500]        # one row: "FF....FF", forest boundary around four lanes of asphalt
m["objects"][:3]      # [(object name, {"x": column, "y": row, ...}), ...]
m["plr_x"], m["plr_y"]  # the start tile
```

`CarDrivingEnv` builds one `MapGenerator` from its `seed` and draws a fresh map from it on every reset, so a seed fixes a reproducible *sequence* of routes, the same for every environment built with that seed.

## Episode length

The ego car starts at row 1,030 and the finish line is at row 15, so a drive covers about 1,320 m (1,015 tiles of 1.3 m). The Gymnasium wrapper truncates an episode after the frames a car would need at 30% of top speed, 4,466 frames or about 149 s; a car at the minimum speed finishes in 88 s. So, the truncation logic never fires under the 15 m/s minimum speed.
