# Can planned actions improve a visual forecast of quadruped motion?

**Yes, for a short forecast in this simulator.** On 16 unseen Unitree Go1 trajectories, adding planned joystick commands to a predictor that already had the current video representation and robot state reduced future-latent MSE from **0.13308 to 0.07712**, a **42.1% reduction**. All 16 trajectories improved. Giving the same trained predictor commands from other trajectories increased MSE to **0.16838**. [Measurements](results/metrics.json) · [Per-trajectory scores](results/by_trajectory.csv)

## Experiment

We asked whether the next 0.4 seconds of commanded motion carry information about what a frozen V-JEPA 2 encoder will see. The visual model was Meta’s official `facebook/vjepa2-vitl-fpc64-256` checkpoint. We kept all 303,885,312 encoder parameters frozen. The custom lightweight predictor is inspired by V-JEPA 2-AC. It was trained here from random initialization and uses **zero weights from Meta’s original pretrained action-conditioned predictor**. [Meta implementation](https://github.com/facebookresearch/vjepa2) · [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/vjepa2)

**Motion data.** We ran the published MuJoCo Playground Go1 joystick controller on its flat, feet-only contact model using Menagerie meshes. The first 20 trajectories were expanded to 80 before inspecting predictor scores. Each seed randomized the starting position, heading, joint angles, velocity and command sequence. Commands included forward and backward motion, lateral motion, turns, stops and ramps. Bounds were ±0.9 m/s forward, ±0.5 m/s lateral and ±1.6 rad/s yaw. A 50 Hz feedback controller drove 250 Hz physics. We recorded 256 × 256 RGB, state and timestamps at 10 Hz, plus all applied joint targets. [Go1 controller](https://github.com/google-deepmind/mujoco_playground/blob/07cd7c56cfca1fe807072f8a0f2ca42bda1988d4/rss2025/mujoco_playground/experimental/sim2sim/play_go1_joystick.py) · [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)

The data show **stable simulated locomotion** under these conditions. Across 17,280 sampled frames, the lowest torso height was 0.225 m and the greatest trunk tilt was 7.92°. Over 21.5 seconds of recorded motion per trajectory, median horizontal path length was 6.32 m, with a range of 3.90–8.26 m. The demonstration is the first held-out trajectory. [Simulation MP4](data/simulation.mp4) · [Verification measurements](results/verification.json)

**Forecast construction.** Relative to the prediction time, the input frames were at −0.1 and 0.0 s. The target frames were at +0.3 and +0.4 s. Each pair occupied a separate six-frame block. Two distinct frames fill one native temporal tubelet, the shortest clip here that uses real motion. The checkpoint’s model card illustrates 64-frame video inference. We verified the short configuration on the L4. Its official processor and BF16 encoder produced 256 spatial tokens × 1,024 channels per clip. Averaging all tokens in float32 gave one 1,024-dimensional vector. We cached 5,888 encoded clips including the paired-turn evaluation. [Checkpoint card](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) · [Extraction measurements](results/extraction.json)

**Predictors.** Both MLPs map the current latent to 64 features, combine them with 37 current position and velocity values, use two 128-unit hidden stages and predict a residual added to the current latent. The conditioned version also projects four consecutive three-axis commands into the first hidden stage. Both use GELU. The conditioned model has 228,928 trainable parameters and the independent model has 227,392, a 0.68% difference. The complete command tape was generated before the rollout. Later feedback-controller joint targets depend on later sensor readings, so only the preplanned commands enter the forecast.

**Split and training.** We assigned entire independently seeded trajectories to train, validation and test sets (56 / 8 / 16), giving 2,016 / 288 / 576 disjoint examples. All input scalers and the scalar residual-loss scale were fitted on training trajectories. Each MLP used AdamW, learning rate 0.001, weight decay 0.001 and batches of 64. Training minimized scaled latent MSE, with a 60-epoch cap and patience of eight validation epochs. Both heads used identical minibatch order per seed and the same checkpoint-selection rule. Seed 17 was designated primary before evaluation. Seeds 29 and 43 repeated the fit on the same split.

## Held-out results

| Predictor | MSE ↓ | Cosine similarity ↑ | Median head latency, ms |
|---|---:|---:|---:|
| Persistence | 0.21045 | 0.96179 | 0.005 |
| Visual latent and state | 0.13308 | 0.97572 | 0.141 |
| Visual latent, state and correct commands | **0.07712** | **0.98598** | 0.178 |
| Same conditioned model, shuffled commands | 0.16838 | 0.96934 | 0.178¹ |

¹ The shuffled evaluation uses the same head. Its scores average 32 permutations of complete command sequences across distinct test trajectories. Every reassigned sequence differed from the original. The latency column measures single-example inference from GPU-resident features and excludes permutation setup. Persistence returns the cached input, so its timing chiefly measures host and synchronization overhead.

The paired 95% bootstrap interval for relative MSE reduction was **39.8–44.3%**, resampling whole test trajectories 10,000 times. This interval describes variability across trajectories for the primary fitted model. The two repeat fits reduced MSE by 40.4% and 41.1%. High persistence cosine similarity reflects how much the scene remains visually similar over 0.4 s. MSE and the shuffled-command test better resolve the effect of the planned motion here. [Model comparison graph](results/model_comparison.png)

| Primary model | Selected epoch | Train MSE | Validation MSE |
|---|---:|---:|---:|
| Action-independent | 5 | 0.12011 | 0.12831 |
| Action-conditioned | 31 | 0.04239 | 0.07650 |

The conditioned model’s training loss continued to fall beyond the selected epoch, while its validation loss plateaued. Feature extraction took 43.1 s end to end. Preprocessing, encoding, pooling and transfer averaged 5.34 ms per clip with batches up to 16. Starting with a real two-frame RGB clip already in host memory, a full warmed forecast took **28.1 ms median, 29.0 ms p95**. This excludes image acquisition, rendering and disk I/O. Re-encoding the entire test set one clip at a time gave a 42.0% MSE reduction. [Training curves](results/training_loss.png) · [Epoch history](results/losses.csv) · [Latency and replay checks](results/verification.json)

## Same state, opposite turns

At four predetermined times on each held-out trajectory, we copied the simulator state and the controller’s previous action. Both branches received the same forward command, 0.55 m/s, with opposite yaw commands, ±1.3 rad/s. Both predictions used the same actual past clip and current state. For **62 of 64 pairs**, matching the two predictions to their own simulated targets gave lower total squared error than swapping the targets. The predicted left-minus-right difference had mean cosine 0.473 with the observed difference. Its RMS magnitude was 0.215, compared with 0.351 in the simulator. The model usually identified the direction of change and underestimated its size. An action-independent predictor gives identical forecasts for the two commands from a shared state. [Paired example](results/paired_turns.png) · [All 64 pairs](results/forks.csv)

## Interpretation and next steps

This result supports short-horizon prediction of the **visual consequences of a high-level command** for a particular quadruped and fixed locomotion policy. The experiment used one flat world, one tracking-camera setup, privileged simulator state and one prediction horizon. Robot heading, floor texture and moving shadows can all affect a pooled visual target. Foot placement, contact accuracy, robustness to falls and long-horizon behavior remain unmeasured.

The previously trained locomotion policy supplied behavior. The new forecast heads learned by supervised regression on recorded transitions. A model-based RL or planning system could score candidate command sequences with such a predictor. Its control value still requires a closed-loop test with a task reward and measured outcomes.

The next experiment should hold out terrain and camera conditions and score heading, contact and body-velocity errors alongside latent MSE. If the action benefit persists, compare against an action-and-state model without vision, then use the same-state branching setup to test whether a planner selects better commands over longer horizons.

The original 90-minute clock started at 02:34:53 UTC. Measurements, verification and reporting finished in 18.6 minutes of wall time, including the interruption. [Run timeline](results/run.json)
