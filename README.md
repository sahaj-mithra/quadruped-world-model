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

## Running the project

### 1. Check the reported improvement

The following command calculates the MSE improvement directly from the saved results. It only requires Python 3 and can be run from the repository root.

```bash
python3 - <<'PY'
import csv
from statistics import mean
with open("results/by_trajectory.csv", newline="") as f:
    rows = [row for row in csv.DictReader(f) if row["seed"] == "17"]
def mse(model):
    return mean(float(row["mse"]) for row in rows if row["model"] == model)
print(f'{100 * (1 - mse("conditioned") / mse("independent")):.4f}%')
PY
```

### 2. Set up the environment

The experiment was run on Ubuntu 22.04.5 with Python 3.10.12 and an NVIDIA L4 GPU (23,034 MiB VRAM, driver 580.196.07). The main dependencies are PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.3, MuJoCo 3.4.0 and ONNX Runtime 1.23.2. NVIDIA EGL is used for headless rendering.

The dependency versions are saved in [requirements.lock](requirements.lock). [Run metadata](results/run.json) is also available for reference.

```bash
mkdir -p .tools
curl -fsSL https://github.com/astral-sh/uv/releases/download/0.9.18/uv-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C .tools --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
.tools/uv venv --python /usr/bin/python3 .venv
export UV_CACHE_DIR="$PWD/.cache/uv"
.tools/uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
.tools/uv pip install --python .venv/bin/python -r requirements.lock
.tools/uv pip check --python .venv/bin/python
```

### 3. Evaluate the saved models

The repository includes all six trained prediction heads, normalization buffers, metrics, plots and the simulation video. The full experiment ZIP on the research VM additionally contains the raw recordings and cached visual features.

If the ZIP is available, set its path below to evaluate the saved weights without overwriting the existing results.

```bash
archive=/path/to/go1-vjepa2-experiment.zip
replay=$(mktemp -d)
python3 - "$archive" "$replay" <<'PYTHON'
from sys import argv
from zipfile import ZipFile
with ZipFile(argv[1]) as bundle:
    for name in ("results/embeddings.npz", "results/fork_embeddings.npz"):
        bundle.extract(name, argv[2])
PYTHON
cp -r results/weights "$replay/results/"
.venv/bin/python src/evaluate.py --dir "$replay/results"
```

### 4. Run the complete pipeline

To reproduce the experiment from the beginning, use the following commands in a fresh checkout. They download the required assets, check the encoder on CUDA, generate the simulation data, extract visual features, train the predictors and evaluate the results.

Note that running the full pipeline generates new data and replaces existing result files in that checkout.

[Asset downloader](scripts/fetch_assets.py) | [Saved model weights](results/weights)

```bash
export MUJOCO_GL=egl
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python src/vision.py
.venv/bin/python src/simulate.py --start 0 --stop 20
.venv/bin/python src/simulate.py --start 20 --stop 80
.venv/bin/python src/extract.py --batch-size 16
.venv/bin/python src/train.py
.venv/bin/python src/evaluate.py
.venv/bin/python src/plots.py
.venv/bin/python src/verify.py
```

All six saved checkpoints were evaluated again and all 5,888 clips were re-encoded on the original VM using the same batch shapes.