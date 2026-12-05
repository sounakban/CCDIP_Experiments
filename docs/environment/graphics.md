# Graphics

The simulator itself never draws anything. Two renderers sit beside it, both reading the same sprite set in `drive_env/core/assets/` and the same world-to-screen arithmetic in `drive_env/interface_web.py`.

## The browser

`index.html` loads Pyodide and `drive_env/interface_web.py`. The page draws the visible window on a canvas each frame: the road tiles, then the objects sorted so that cars are drawn last, then the ego car with a speed bar under it; the score sits in a status element. Key state (tracks human key presses) is polled every frame and turned into one of the nine actions ([Actions](actions.md)). The loop sleeps 1/30 s with `asyncio.sleep` after each frame's work (so the wall-clock rate is at most 30 frames per second; simulated time always advances 1/30 s per frame), steps the simulator once per frame and records the frame ([Telemetry and data](telemetry.md)).


## Rendering logic for videos and figures

`drive_env/video_generator.py` renders a frame of a `CarDrivingEnv` to an RGB array with Pygame:

```python
from drive_env.video_generator import render_frame
frame = render_frame(env, W=720, H=1200)          # numpy (H, W, 3), uint8
```

It accepts a set of object indices to draw dimmed (`construal_obj_ids`, with `dim_alpha`), which is how the rollout script shows what the model is ignoring, and optional reward and action values for a small heads-up display.

The rollout script wraps this for the included model:

```bash
uv run python modules/hierarchical_model/SSP/simulate_hlp.py --run-dir human_modeling/inference/checkpoint \
    --max-steps 900 --seed 1 --output-video temp/rollout.mp4 --output-trace temp/rollout.jsonl
```

Options: `--width`/`--height` (720 x 1200 by default), `--fps`, `--frame-skip`, `--mask-alpha` (opacity of the ignored cars, 70 of 255 by default), `--map-seed` (the route: the first episode after `reset()` of a `CarDrivingEnv` built with this construction seed, 42 by default) and `--seed` (seeds torch, which sets the random order in which the six nearest cars are placed into the policy's attention slots, see [Modeling and inference](../model/modeling_and_inference.md); it does not change the route). The video is written with imageio; the trace is one JSON record per step.
