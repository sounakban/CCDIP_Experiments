# drive_env — the driving game

The simulator the whole project runs on: the same NumPy code steps the browser experiment (through Pyodide), the Gymnasium environment the policies train in, and the per-frame scoring in the inference package. A full description for users is in `docs/environment/`.

## Files

```
drive_env/
├── __init__.py             registers CarDrivingEnv-v0 with Gymnasium on import
├── interface_gym.py        CarDrivingEnv (the Gymnasium wrapper: reset, step, sparse reward, truncation),
│                           preprocess_obs and MultiEncoder (the observation normalisation and encoder
│                           the policies share), register_envs
├── interface_web.py        world-to-screen arithmetic shared with the renderer, and the browser game
│                           loop (keys -> actions, canvas drawing, telemetry recording; Pyodide only)
├── video_generator.py      render_frame: headless Pygame rendering of an env state to an RGB array,
│                           with optional dimming of cars outside a construal
└── core/
    ├── config.py           shared constants: frame rate, tile size, lanes, visible window, speeds, map layout
    ├── mdp.py              CarMDP: physics, traffic, collisions, score, observationRL / observationHuman;
    │                       no rendering dependency
    ├── utils.py            process_map, initialize_world, the observation-window helpers
    ├── telemetry.py        Telemetry: the per-frame record the browser stores (gzip + base64 JSON)
    ├── data_converter.py   human_to_rl_observation: a recorded frame -> the 137 x 7 policy observation
    ├── assets/             PNG sprites
    └── maps/
        ├── mapgenerator.py MapGenerator: procedural road generation from a construction seed
        └── objects.py      tile and object registry (sizes, speeds, crash and reward flags, sprites,
                            the fixed kind ids the networks' one-hot input depends on)
```

## Interfaces the other packages rely on

- **Observation**: 137 rows x 7 features `(x, y, vx, vy, crashable, interactable, kind_id)`, flattened to 959 floats: the ego row, 96 tile-mesh rows, up to 40 object rows, non-ego rows relative to the ego car. `CarMDP.OBS_SIZE`, `MAX_OBJECTS` and `objectID_dict` fix this layout; the trained checkpoints break if any of them changes.
- **Actions**: `Discrete(9)`, constants on `CarMDP` (`ACCEL`, `LEFT`, ... `BRAKE_RIGHT`).
- **Maps**: a map is fully determined by its construction seed and the generator's arguments; `MapGenerator` built with the `config.py` size constants (`SECTION_LENGTH`, `SECTION_COUNT`, `LANECOUNT`, `BOUNDRY_WIDTH`) and its default car quota gives the browser's (and the dataset's) routes; the generator's own size defaults build a different, smaller map. `CarDrivingEnv` builds one generator from its `seed` (with a larger car quota) and draws a fresh map from it at every reset, so a seed fixes a reproducible sequence of routes; that is how the evaluation harness pairs maps across conditions. A recorded episode carries its full map dict, which is what the inference package rebuilds a human's route from.
- **Telemetry**: `observationHuman()` frames keyed by simulator step; `data_converter.py` inverts them to the policy observation, up to the recorded rounding (positions to 4 decimals, velocities to 6).
- **Gymnasium wrapper**: `training_mode=False` keeps `mdp.objects` in sync with the internal arrays (only code reading that list needs it; `observationHuman` and the video renderer read the arrays); `car_buffer_y_min/max` randomise traffic density per episode (training only); `info` carries `is_collision`, `is_flag_miss`, `is_flag_collect` and `obs_idx` (object identity behind each observation row) for the SSP's block reward and mask re-mapping.

No tests live in this package; the policy and inference suites exercise it.
