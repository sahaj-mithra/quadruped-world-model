# Quadruped Motion Prediction using V-JEPA 2

The idea behind this project is to explore how a world model could be used for quadruped motion planning. Before attempting actual control or planning, I wanted to address a simpler question: can knowing what action the robot is going to take help predict its future visual state?

The current experiment uses a simulated Unitree Go1, a frozen V-JEPA 2 encoder and a small action-conditioned prediction network. The prediction horizon is 0.4 seconds.

On 16 unseen trajectories, adding planned motion commands reduced the latent prediction MSE from **0.13308 to 0.07712**, an improvement of **42.1%**. When the correct commands were replaced with commands from other trajectories, the error increased to 0.16838.


## Model architecture

Instead of training a visual model from scratch, the project uses Meta's pretrained **V-JEPA 2 ViT-L** as a feature extractor. All 303,885,312 parameters of the encoder are kept frozen.

Two consecutive RGB frames are passed through the encoder, producing a 16 × 16 grid of patch features. These features are averaged to obtain a 1,024-dimensional latent vector representing the current visual observation.

A lightweight residual MLP then predicts how this vector will change based on the robot's current state and its planned actions. The approach is inspired by V-JEPA 2-AC, but the MLP is trained from scratch and does not use Meta's pretrained action-conditioned predictor weights.

The overall architecture is shown below.

```mermaid
flowchart TD
    past["Past RGB at −0.1 and 0.0 s"] --> enc["Frozen V-JEPA 2 ViT-L and mean pooling"]
    enc --> z["Current visual vector · 1,024 values"]
    z --> head["Trainable residual MLP"]
    state["Robot state at 0.0 s · 37 values"] --> head
    commands["Four planned commands · forward, lateral, yaw"] --> head
    head --> delta["Predicted change"]
    delta --> sum["Add to current vector"]
    z --> sum
    sum --> pred["Predicted future visual vector"]
    future["Target RGB at +0.3 and +0.4 s"] --> target["Same frozen encoder and pooling"]
    pred --> loss["Latent MSE during training"]
    target --> loss
```

For comparison, there are two versions of the predictor:

- **Action-independent:** receives the current visual latent and robot state (227,392 trainable parameters).
- **Action-conditioned:** receives the same inputs along with the upcoming motion commands (228,928 trainable parameters).

Both models predict the change in the latent vector rather than predicting the entire future vector directly. The predicted change is added to the current latent to obtain the forecast.

[Training and predictor implementation](src/train.py)

## Experimental setup

### 1. Generating simulation data

The Unitree Go1 is simulated in MuJoCo using the existing Go1 joystick locomotion policy. The controller operates at 50 Hz, physics runs at 250 Hz, and RGB frames and robot states are recorded at 10 Hz. Joint targets are recorded as well.

A total of 80 independently seeded trajectories were generated on flat ground. They include forward, backward and sideways movement, turns, stops and gradual changes in velocity.

The median distance travelled in 21.5 seconds was 6.32 m, and the maximum recorded body tilt was 7.92°.

[Simulation code](src/simulate.py) | [Locomotion measurements](results/verification.json)

### 2. Preparing the prediction inputs

Each six-frame block provides one non-overlapping pair of past and future clips. The input consists of the current visual latent and 37 robot state values, taken at the end of the past clip.

The action-conditioned model also receives four preplanned velocity commands covering the 0.4-second prediction horizon. Each command contains forward velocity, lateral velocity and yaw rate. Future outputs of the feedback controller are not given to the predictor, since those would not be available at prediction time.

[Feature extraction code](src/extract.py)

### 3. Training

The dataset is split by entire trajectories so that the model is evaluated on motion sequences it has not seen during training.

| Split | Trajectories | Samples |
|---|---:|---:|
| Training | 56 | 2,016 |
| Validation | 8 | 288 |
| Test | 16 | 576 |

Normalization statistics are calculated using only the training data. Training runs for a maximum of 60 epochs, with early stopping after eight epochs without validation improvement. Seed 17 is the primary run, and seeds 29 and 43 are used to check whether the result is consistent.

[Training history](results/losses.csv) | [Evaluation code](src/evaluate.py)

## Results

| Predictor | Latent MSE ↓ | Cosine similarity ↑ |
|---|---:|---:|
| Persistence | 0.21045 | 0.96179 |
| Current visual vector and state | 0.13308 | 0.97572 |
| Current visual vector, state and correct commands | **0.07712** | **0.98598** |
| Same conditioned head, shuffled commands | 0.16838 | 0.96934 |

The action-conditioned model performs better on all 16 test trajectories. The 95% paired bootstrap confidence interval for the relative MSE reduction is 39.8–44.3%, based on resampling entire trajectories. The two additional training runs give improvements of 40.4% and 41.1%.

The shuffled-command result is particularly useful because it shows that the correct action information matters to the prediction.

A complete forecast takes a median of 28.1 ms on an NVIDIA L4 GPU when the two RGB frames are already available in host memory. This excludes rendering, image acquisition and disk I/O.

[Detailed metrics](results/metrics.json) | [Per-trajectory results](results/by_trajectory.csv)

![Held-out MSE and cosine for four predictors, with one line per trajectory](results/model_comparison.png)

![Training and validation MSE by epoch, with selected checkpoints marked](results/training_loss.png)

### Predicting different actions from the same state

Another question is whether the model can distinguish between two possible actions when the robot starts from exactly the same state.

For this experiment, the simulator is branched from 64 shared starting states, with one branch receiving a left-turn command and the other receiving a right-turn command.

The model matched its predictions to the correct simulated outcomes in **62 out of 64 cases**. However, it underestimated the magnitude of the difference between the two outcomes (predicted RMS separation of 0.215 compared to an observed 0.351).

This is a useful initial result for exploring action selection in a future planning system. The images below show the actual simulated outcomes, not images generated by the model. The predictor works in latent space.

[Paired-turn results](results/forks.csv)

![Shared starting frame and the two simulated turn outcomes](results/paired_turns.png)