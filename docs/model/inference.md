# Inference

`human_modeling/inference/` fits the cognitive profile θ, and four heuristic weights, to each recorded episode; compares model variants; validates fitted agents by rolling them out; and checks that the whole procedure recovers known profiles from synthetic drivers. Every script that loads the models (fitting, validation, recovery and its read-out, bound calibration, the slot-order check) reads the committed checkpoint through `--hlp-checkpoint-dir`, or a run directory of your own in its place; the comparison read-outs take only CSVs.

## Scoring one episode

A person's subtasks are hidden; only their frames and actions are recorded. The package computes the probability of the action sequence by summing over every subtask sequence:

1. **Inputs.** The episode's tile map is read as stored in its telemetry and every recorded frame is converted to the policy observation (`inputs.py`, [Telemetry and data](../environment/telemetry.md)).
2. **Emissions.** For every frame, every candidate subgoal (96 = 4 lanes x 24 distances) and every candidate construal, the SP's probability of the action the person took (`model/emission.py`). The observation encoder runs once per frame and construal and is shared across the 96 subgoals.
3. **Subtask choice.** The SSP's probability of each subgoal and construal at θ, plus four heuristic terms added to the construal choice with fitted weights (`model/choice.py`): the inverse time-to-collision with the car ahead, the number of cars in the subgoal's path, the distance to the closest car and the mean car distance. Their weights are bounded by `HEURISTIC_BOUNDS`, calibrated once per checkpoint.
4. **Kernel.** Which subtasks are live at each frame, which end there, and how the rest carry over (`model/kernel.py`).
5. **Forward recursion** over this hidden Markov model gives the episode log-likelihood (`inference.py` in NumPy, `inference_torch.py` bit-matched in torch).
6. **Gradient.** `likelihood_grad.py` wraps the above into one differentiable function of the fitted vector: 4 values (θ alone) or 8 (θ and the weights).
7. **Fit.** `fit_gradient.py` climbs to the peak by projected Adam inside the trained box, then tabulates a lattice of 3 points per free θ around the peak (81 points for the variants with four free θ, 27 for the two C variants), sized by the curvature there, and reports the posterior mean, median, interval and the edge mass (the posterior mass within 5% of a trained bound).

## Model variants

`variants.py` names which coefficients are free:

| variant | free coefficients | question it answers |
|---|---|---|
| `C_no_cognitive_cost` | 3 of θ (attentional cost pinned at 0) | is an attentional cost needed at all? |
| `B_no_heuristics` | all 4 of θ | does the policy explain attention without heuristics? |
| `A_no_mean_distance` | 4 of θ + 3 weights | |
| `A_full` | 4 of θ + 4 weights | the full model |
| `C_full_visibility` | C's coefficients, every car always attended | a sanity check outside the chain |

The first four are nested and fitted smallest first; each warm-starts from the one it contains, so a larger model never fits worse.

## Commands

| step | command | output |
|---|---|---|
| fit every episode | `uv run python -m human_modeling.inference.scripts.run_human_inference --hlp-checkpoint-dir <ckpt> --results-dir <dir> --variants C_no_cognitive_cost B_no_heuristics A_no_mean_distance A_full` | `fit_variant_<name>.csv`, one row per episode; resumable; `--max-episodes N` for a check, `--chunk-index/--n-chunks` for a job array |
| compare variants | `... scripts.plot_model_comparison --results-dir <dir>` | per-episode BIC, best-fit counts, figures |
| participant-level tests | `... scripts.participant_bic_tests --results-dir <dir> --variants ...` | Wilcoxon signed-rank test per pair of variants, Holm-adjusted |
| between-person variance | `... scripts.parameter_variance --fit-csv <dir>/fit_variant_A_full.csv --out-dir <dir>` | the share of each coefficient's variance that is between participants (ICC) |
| validate by rollout | `uv run python -m human_modeling.inference.estimation.validate --hlp-checkpoint-dir <ckpt> --fit-csv <dir>/fit_variant_A_full.csv --results-dir <dir>` | each fitted agent driven on its own participant's road (`--n-rollouts` per episode, `--workers` in parallel), behavioral metrics regressed on the person's |
| synthetic recovery | `... scripts.run_synthetic_recovery --hlp-checkpoint-dir <ckpt> --results-dir <dir>` | agents with known profiles simulated and refitted under `--variant` (the full model by default); `--n-agents`, `--n-maps` set the size (2 x 2 by default) |
| recovery read-out | `... scripts.analyze_param_recovery --recovery-csv <dir>/recovery_rows_mean.csv --hlp-checkpoint-dir <ckpt> --out-dir <dir>` | correlation, error and bias per coefficient |
| heuristic bounds | `... scripts.calibrate_heuristic_bounds --hlp-checkpoint-dir <ckpt> --output-json <path>` | the weight bounds for a new checkpoint |

Each fit row carries `subject_id`, `game_index`, `variant`, `n_free_params`, `n_frames`, the log-likelihood at the posterior mean and at the peak (`logL_mean`, `logL_mode`), the fitted value of every coefficient at the mean and the peak (`mode_<coef>`), its median, 5% and 95% quantiles and edge mass, and the four weights (`w_<name>`).

The settings behind the example results shipped with the repository are in the cluster job files under `extras/server_instructions/scripts/`; the results themselves are under `human_modeling/inference/results/`.

## Tests

```bash
uv run python -m pytest human_modeling/inference/tests -q
```

The checkpoint-backed tests read the unzipped human data.
