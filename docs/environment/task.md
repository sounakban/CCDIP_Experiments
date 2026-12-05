# The task

This page describes the game as a participant experiences it. The pages that follow give the same facts from a policy's side: [Observations](observations.md), [Actions](actions.md), [Rewards](rewards.md) and [Dynamics and maps](dynamics.md).

## Terms used throughout these pages

| term | meaning |
|---|---|
| ego car | the car the participant or policy controls |
| route, map | one generated road, fixed by an integer construction seed |
| tile | the map's unit square, 1.3 m on a side; the road is a grid of tiles |
| row | one tile-high slice across the road; the car drives "up" the map, toward row 0 |
| lane | one of the four tile columns of road; the two columns on each side are impassable boundary |
| frame, step | one simulator tick, 1/30 s; the browser and the trainer both run at 30 frames per second |
| episode, round | one drive from the start row to the finish line |
| flag | a collectable marker placed in a lane; passing it without touching it costs a point |
| score | the task's running point total, shown to the participant |

## What the participant sees

The screen shows a vertical strip of road: four lanes wide, about eleven rows tall, with the ego car near the bottom so that about ten rows of road are visible ahead and one behind. The scenery alongside the road changes every 200 rows (five terrains per route: green peaks, snowy peaks, forest, snowy forest, a residential stretch, in a random order), and the terrain hints at what may appear on the road. Other cars drive in the same direction: each starts moving when the ego car comes within 100 m, well before the car is in view, and accelerates gently toward 55 to 65% of the ego car's top speed, so it usually comes into view already moving, but well below that speed. It keeps its distance from whatever is in front of it. Flags sit in the lanes, usually ten rows apart. Road signs stand beside the road (the traffic light announcing an intersection stands in the rightmost lane); some of them announce a hazard a short distance ahead.

Most environment dynamics discussed above are customizable. The map generator (`drive_env/core/maps/mapgenerator.py`) sets the terrains and their order, the flag spacing, and which signs and hazards appear and how often, and takes the number of lanes and the number and length of terrains as arguments (see [Maps](dynamics.md#maps)). The browser fills those arguments from `LANECOUNT`, `SECTION_COUNT` and `SECTION_LENGTH` in `drive_env/core/config.py`; the Gymnasium environment takes `LANECOUNT` from there but sets its own five terrains of 200 rows (`drive_env/interface_gym.py`). `config.py` also sets the visible window (`VISIBILITY_HEIGHT`, `FORWARD_RATIO`); the trained policies assume its lane count and window size, so changing either makes them incompatible. The distance at which other cars start moving is `_active_buffer` in `drive_env/core/mdp.py`, and their speed is `max_v` in `drive_env/core/maps/objects.py`, scaled per car in `mdp.py`.

A score counter and a speed bar are the only instruments.

## The rules

| rule | value |
|---|---|
| starting score | 500 points |
| time | minus 1 point every 2 seconds |
| collision with a car, a deer or a landslide | minus 10 points; the obstacle disappears and the ego car is pushed back or sideways |
| flag passed without being collected | minus 1 point |
| flag collected | 0 points (the only reward for flags is the penalty avoided) |
| speed | between 15 and 30 meters per second; the car never stops |
| lane changes | one lane per key press; a held key repeats the change every third of a second |
| end of the round | crossing the finish line at the top of the map |

The minimum speed is what makes the task a probe of limited attention: a participant cannot pause to inspect the scene, so every lane change and every braking decision is made under time pressure with whatever they have managed to attend to.

## Hazards

| hazard | announced by | what it does |
|---|---|---|
| another car | nothing | a collision costs 10 points |
| deer | a deer sign, in forest, residential or green-peaks terrain (in snowy forest the sign is a bluff) | walks across the road from one side; a collision costs 10 points |
| landslide | a landslide sign, in mountain terrain | blocks every lane but the leftmost; driving into it costs 10 points |
| slippery road | a slippery-road sign, in snowy terrain (in forest the sign is a bluff) | a patch three rows long on all but the rightmost lane; entering it shoves the car one lane in a random direction, and for the next one to two seconds steering goes in a random direction |
| railway crossing | a rail sign, anywhere | distractor: a line of rails across the road with no effect on the car |
| intersection | traffic lights | distractor: two rows of crossing road with no effect |

Signs stay fixed on screen for the length of their hazard window, so a participant has time to read them.

## Length of a round

A route is 1,034 rows long, of which the car drives about 1,015 (the rest is scenery beyond the start and the finish for continuity). At 1.3 m per row that is about 1,320 m: 44 seconds at the top speed, 88 seconds at the minimum speed.

## The browser and the trainer differ in two places

Both run the same simulator code, but two wrappers around it behave differently:

- **Episode end.** In the browser a round ends only at the finish line. In the Gymnasium environment an episode is also truncated after a fixed step budget, set to the time a car would need at 30% of its top speed (4,466 steps, about 149 s), so a stalled policy does not run forever.
- **Reward.** The browser shows the task score. The Gymnasium environment returns a sparse training reward instead and switches the score's time penalty off, though `mdp.score` is still maintained. See [Rewards](rewards.md).
