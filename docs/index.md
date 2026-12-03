# PsychDrive: the CCDIP driving task

A driving task built for cognitive modeling, and a hierarchical deep RL model trained to produce varying behavior under distinct cognitive profiles (implemented as model parameters). The same simulator is used for online behavioral data collection (through a browser interface), train a deep a reinforcement-learning agent (through an OpenAI gymnasium interface).

<p align="center">
  <img src="media/construal.gif" alt="A CCDIP agent driving: the participant's view beside the model's construal" width="446">
</p>

*Left: the task, as a human participant sees it. Right: simulated rollout of a fitted hierarchical policy on the same map; cars it attends to stay solid, cars it ignores fade, and the green circle is the subgoal it chose along the way.*

These pages document the simulator for people who want to use the task with their own models, and the included model for people who want to reproduce results dicussed in Banerjee, S., Gopinath, D. E., Yang, B., Sumner, E., Rosman, G., Vinitsky, E., & Ho, M. K. (2026). *Inferring cognitive profiles with cognition-conditioned deep inverse planning* [Manuscript submitted for publication].

## The task

A participant drives a car up a four-lane road as fast as possible. Every round starts with 500 points. Driving costs one point every two seconds, each collision costs ten, and each flag the car fails to collect costs one. The car cannot drop below a minimum speed, so there is never time to stop and think. The task allows nine discrete actions (accelerate, brake, change lane left or right, idle, and combinations of lateral and longitudinal actions). Every route is generated from an integer seed, and a recorded episode stores its full map, so the participant's road can be rebuilt exactly and the episode fitted or the road handed to a new agent. The RL policies execute the same task, with the exception of the reward structure, which can be varied to produce different behaviors.

To step the environment in Python, see [Getting started](getting_started.md#1-step-the-environment).

## Where to go next

| page | what it answers |
|---|---|
| [Installation](installation.md) | setting up Python, the data and the optional training backend |
| [Getting started](getting_started.md) | stepping the environment, playing it yourself, running the trained model, fitting one human episode |
| [The task](environment/task.md) | the rules as a participant experiences them |
| [Observations](environment/observations.md) | what a policy sees: the 137 x 7 observation and the human-readable frame |
| [Actions](environment/actions.md) | the nine actions and what each does to the car |
| [Rewards](environment/rewards.md) | the task score, the Gymnasium reward, and where the policies' own rewards live |
| [Dynamics and maps](environment/dynamics.md) | the physics, traffic, hazards and procedural road generation |
| [Telemetry and data](environment/telemetry.md) | the recorded frame format, the example dataset and how to load it |
| [Graphics](environment/graphics.md) | the browser renderer and the headless video renderer |
| [The model](model/overview.md) | how CCDIP turns a cognitive profile into action likelihoods |
| [Subtask policy](model/subtask_policy.md) | the low-level driving policy and its training |
| [Subtask-selection policy](model/subtask_selection_policy.md) | the profile-conditioned high-level policy, its training and the committed checkpoint |
| [Inference](model/inference.md) | fitting a profile to a human episode, comparing model variants, validating by rollout |
| [Using your own model](model/custom_models.md) | the entry points for a different agent, a different policy pair or a different likelihood |


## Citation

```bibtex
@inproceedings{banerjee2027ccdip,
  title     = {Inferring Cognitive Profiles with Cognition-Conditioned Deep Inverse Planning},
  author    = {Banerjee, Sounak and Gopinath, Deepak Edakkattil and Yang, Bonnie and Sumner, Emily and Rosman, Guy and Vinitsky, Eugene and Ho, Mark K.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {TODO: replace with the final entry once the proceedings are out}
}
```
