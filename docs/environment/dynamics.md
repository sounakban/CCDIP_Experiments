# Dynamics and maps

Everything on this page except the Gymnasium episode budget (`drive_env/interface_gym.py`) is implemented in NumPy in `drive_env/core/`: the simulator (`mdp.py`), the shared constants (`config.py`), the map generator (`maps/mapgenerator.py`) and the object registry (`maps/objects.py`). The same files run in the browser through Pyodide, so a model is scored on exactly the dynamics a participant experienced.

## Units and time

| quantity | value |
|---|---|
| frame rate | 30 frames per second; every physical rate is per second and integrated with dt = 1/30 s |
| tile | 1.3 m square; positions are meters with the origin at the top-left of the map |
| forward direction | decreasing `y`; the car starts near the bottom row and the finish line is near the top |
| map width | 8 tiles: 2 boundary columns, 4 lanes, 2 boundary columns |
| visible window | 8 columns by 11 rows, 90% of it ahead of the ego car |

## The ego car

Per frame, in this order:

1. **Surface.** The tile under the car scales acceleration (`accel_mult`, 1 on asphalt, 0 on the finish line) and flags a slippery surface (`steer_mult` not equal to 1).
2. **Slip window.** Driving onto a slippery tile starts a slip window of one to two seconds (seeded, so reproducible) and, on that first frame, snaps the car one lane in a random direction whatever key is held. During the window every steering press also snaps in a random direction.
3. **Lane snap.** A steering action snaps the car to the center of the adjacent lane if that tile is road, then locks steering out for 0.3 s (10 frames in practice); any change of action clears the lockout.
4. **Forward speed.** `vy <- clamp((vy + a * dt) * 0.99, 15, 30)` with `a` = 12 m/s² for accelerate, -30 m/s² for brake, 0 for idle. The car's `y` decreases by `vy * dt`.
5. **Road edges.** The road-edge test probes half a tile (0.65 m) to each side of the car's center; if either probe leaves the road the car is pushed back onto the nearest legal tile.
6. **Collisions.** Among the crashable and interactable objects in the car's lane corridor, the first overlapping box is resolved. For a crashable object, a side hit pushes the car back to its own side and re-centers it in its lane; a front or rear hit pushes it back along the road and cuts its forward speed to zero (the minimum-speed clamp restores it on the next frame). The object then applies its reward and disappears, except that a crashable object hit during the 0.4 s immunity after a collision does neither. The collision box of the ego car is 0.94 m by 1.2 m.

## Traffic

Other cars drive up the road in their lane. Each has a target speed of 65% of the ego car's top speed (19.5 m/s) times a personality factor between 85% and 100%, and a following distance of 20 m times a factor between 80% and 120%. Each frame a car looks for the nearest crashable object or the ego car ahead in its corridor (within 0.6 m laterally), scales its target speed down linearly as the gap closes from its following distance to 5 m, accelerates gently (1.5 m/s²) and brakes harder the closer the obstruction is (12 to 96 m/s²). A car that would end a frame overlapping the ego car is moved back a frame. Cars never change lane.

Only objects within 100 m of the ego car are simulated (and only they can appear in the observation); the active set is refreshed every half second. Cars are placed at rest and start accelerating when they join the active set, about 85 m before they can come into the 13 m of road visible ahead. A car coming into view is therefore already moving, but rarely at its target speed: in test drives on three of the routes (random keys, and holding the accelerator), most cars entered the view at a fifth to a half of it, a few percent were still at rest and almost none had reached it.

Deer walk across the road at under one meter per second and wrap around to the other side once they leave the map's width, so a deer keeps crossing until it is hit or left behind.

## Signs

A sign is pinned about three meters ahead of the ego car from the moment the car is within 12 m of it until the car is 26 m past the sign's original position, which is where the hazard it announces appears (20 rows on). On screen and in the observation a sign therefore stands still for a few seconds instead of scrolling past, which gives the announcement time to be read.

## Maps

A map is a list of 1,034 text rows, eight characters each, plus a list of placed objects. `MapGenerator(seed=...).generate_map()` builds one deterministically from an integer:

```python
from drive_env.core.maps.mapgenerator import MapGenerator
from drive_env.core.config import SECTION_LENGTH, SECTION_COUNT, LANECOUNT, BOUNDRY_WIDTH

m = MapGenerator(section_length=SECTION_LENGTH, section_count=SECTION_COUNT,
                 lanecount=LANECOUNT, boundry_width=BOUNDRY_WIDTH, seed=283).generate_map()
m["base"][500]        # one row: "FF....FF", forest boundary around four lanes of asphalt
m["objects"][:3]      # [(object name, {"x": column, "y": row, ...}), ...]
m["plr_x"], m["plr_y"]  # the start tile
```

Generation, row by row from the far end of the map:

1. **Sections.** Five terrains (green peaks, snowy peaks, forest, snowy forest, residence) are shuffled into five 200-row sections; 17 buffer rows are added at each end so the scenery continues past the start and the finish.
2. **Intersections.** Ten draws per section, each a 30% chance of a two-row crossing at a random row, with a traffic light placed 20 rows before it.
3. **Contexts.** Each section gets up to four hazard announcements 40 rows apart, each sign drawn with terrain-specific weights (in forest, deer signs and slippery-road signs in the ratio 1 to 0.8; in green peaks, landslide and deer signs 0.9 to 0.6; in snowy peaks, landslide and slippery-road signs 0.9 to 0.8). Each sign then spawns its hazard 20 rows further on (a landslide 22) with its own probability: deer at the roadside, a landslide across all lanes but the leftmost (90%), a three-row slippery patch on all lanes but the rightmost (90%). Some signs are bluffs by design: a deer sign in snowy forest and a slippery-road sign in forest announce nothing.
4. **Rail signs.** Candidate rows at least 40 rows apart each get a rail sign with probability one half; every rail sign is followed by a line of rails 20 rows on.
5. **Cars.** Each section receives an equal share of the car quota (500 per route in `CarDrivingEnv`, 142 with the generator's default, which the browser uses), placed in random lanes with a bias toward the start of the section and a reserved gap of `car_buffer_y` rows above and below each car (3 by default). At the default gap placement saturates below either quota, at about 130 cars per route; at a gap of 1 it reaches about 270 under `CarDrivingEnv`'s quota of 500, while the default quota caps it at 142. The trainers sample the gap per episode (`car_buffer_y_min`, `car_buffer_y_max`) so the policies see a range of densities.
6. **Finish line** across the four lanes, 15 rows from the top.
7. **Flags**, in a random lane whose five rows before and seven rows after are free of static objects, and never within a landslide's zone. Each flag goes on the first row from 10 rows past the previous one that has such a lane, so flags are usually exactly 10 rows apart; when rows 10 to 12 have none, the search skips 12 rows, leaving an occasional gap of 22 rows or more.

`CarDrivingEnv` builds one `MapGenerator` from its `seed` and draws a fresh map from it on every reset, so a seed fixes a reproducible *sequence* of routes, the same for every environment built with that seed; `hlp_eval.py` relies on this to put several agents on identical roads. The browser builds its route from the same seed, yet `CarDrivingEnv(seed=283)` does not give the browser's seed-283 route, for two reasons. First, the car quota is an input to generation: the environment asks for 500 cars and the browser for the generator's default of 142, and the generator's random draws diverge once the two quotas make it act differently, so even the environment's first map usually differs (of the first six seeds in `MAP_SEEDS`, five differ in 24 to 60 of the 1,034 tile rows and in most car positions; seed 394 happens to match). Second, the constructor draws that first map and every `reset()` draws the next one, so the first episode after `reset()` is the generator's second map, which shares little with the browser's route. A recorded episode carries its full map, so it is rebuilt from that map rather than from its seed (`FixedMapCarDrivingEnv` in `human_modeling/inference/estimation/validate.py`).

## Episode length

The ego car starts at row 1,030 and the finish line is at row 15, so a drive covers about 1,320 m. The Gymnasium wrapper truncates an episode after the frames a car would need at 30% of top speed, 4,466 frames or about 149 s; a car at the minimum speed finishes in 88 s.
