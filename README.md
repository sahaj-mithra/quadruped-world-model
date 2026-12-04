# Forecasting quadruped motion with V-JEPA 2

Does the next joystick command help predict what a moving quadruped will look like 0.4 seconds later? On 16 held-out Unitree Go1 trajectories, giving a small predictor the planned commands reduced future visual-feature MSE from **0.13308 to 0.07712**, a **42.1% reduction**. Giving the same predictor another trajectory’s commands raised MSE to **0.16838**. [Research report](REPORT.md) · [Scientific audit](audit/verification.txt) · [Simulation video](data/simulation.mp4)

## Model

Meta’s pretrained **V-JEPA 2 ViT-L** maps each two-frame RGB clip to a 16 × 16 grid of patch features. Spatial averaging yields a 1,024-dimensional vector. All 303,885,312 encoder parameters stay frozen. The **action-conditioned predictor** is a custom residual MLP inspired by V-JEPA 2-AC, initialized from scratch for this experiment. It uses zero weights from Meta’s original pretrained action-conditioned predictor.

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

The action-independent head uses the same current latent and state. The two heads have 227,392 and 228,928 trainable parameters respectively. Only the conditioned head receives the command sequence. Both predict a residual in the original latent space. [Predictor and training code](src/train.py)

## Experiment

- **Motion.** A released Go1 joystick policy drove MuJoCo at 50 Hz with 250 Hz physics. The simulator sampled RGB and state at 10 Hz and logged joint targets. Eighty independently seeded trajectories covered forward, backward and sideways movement, turns, stops and ramps on flat ground. Median path length was 6.32 m in 21.5 s. Maximum sampled trunk tilt was 7.92°. [Trajectory generator](src/simulate.py) · [Locomotion measurements](results/verification.json)
- **Forecasts.** Each six-frame block supplied one disjoint past–future pair. The current state came from the end of the past clip. Four preplanned velocity commands spanned the forecast horizon. Later feedback-controller outputs stayed outside the predictor inputs. [Feature extraction](src/extract.py)
- **Splits.** The train, validation and test sets contained 56, 8 and 16 complete trajectories, giving 2,016, 288 and 576 examples. Normalization used training data. Validation MSE selected checkpoints, with eight epochs of patience and a 60-epoch cap. Seed 17 was the primary fit. Seeds 29 and 43 repeated training on the same split. [Loss history](results/losses.csv) · [Evaluation code](src/evaluate.py)

## Held-out results

| Predictor | Latent MSE ↓ | Cosine similarity ↑ |
|---|---:|---:|
| Persistence | 0.21045 | 0.96179 |
| Current visual vector and state | 0.13308 | 0.97572 |
| Current visual vector, state and correct commands | **0.07712** | **0.98598** |
| Same conditioned head, shuffled commands | 0.16838 | 0.96934 |

All 16 test trajectories improved. The paired 95% bootstrap interval for relative MSE reduction was **39.8–44.3%**, resampling complete trajectories. Repeat fits yielded reductions of 40.4% and 41.1%. A single forecast from two RGB frames already in host memory took **28.1 ms median** on an NVIDIA L4, excluding rendering, image acquisition and disk I/O. [Metrics JSON](results/metrics.json) · [Per-trajectory scores](results/by_trajectory.csv)

![Held-out MSE and cosine for four predictors, with one line per trajectory](results/model_comparison.png)

![Training and validation MSE by epoch, with selected checkpoints marked](results/training_loss.png)

In a separate check, the simulator branched from 64 shared starting states under opposite yaw commands. The predictor matched each pair of forecasts to the corresponding simulated outcomes in **62 of 64 pairs**. It underestimated the size of the change, with predicted versus observed RMS separation of 0.215 versus 0.351. The images below are simulator renders. The model outputs visual vectors. [Paired-turn measurements](results/forks.csv)

![Shared starting frame and the two simulated turn outcomes](results/paired_turns.png)

## Reproduce the results

**Read the published result on any machine with Python 3.** This computes the primary improvement from the per-trajectory table using the standard library. Run commands from the repository root.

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

**Set up GPU inference.** The experiment used Ubuntu 22.04.5, Python 3.10.12, an NVIDIA L4 with 23,034 MiB VRAM, driver 580.196.07, PyTorch 2.8.0 with the CUDA 12.8 runtime, Transformers 4.57.3, MuJoCo 3.4.0 and ONNX Runtime 1.23.2. Headless rendering uses NVIDIA EGL. The lock file pins the environment. [Dependencies](requirements.lock) · [Recorded environment and timeline](results/run.json)

```bash
mkdir -p .tools
curl -fsSL https://github.com/astral-sh/uv/releases/download/0.9.18/uv-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C .tools --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
.tools/uv venv --python /usr/bin/python3 .venv
export UV_CACHE_DIR="$PWD/.cache/uv"
.tools/uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
.tools/uv pip install --python .venv/bin/python -r requirements.lock
.tools/uv pip check --python .venv/bin/python
```

**Replay the saved heads.** Git contains the six trained heads, their normalization buffers, the metrics, figures and demonstration video. The full experiment ZIP on the research VM also contains the raw recordings and original feature caches. With that ZIP available, set its path below. Evaluation writes into a temporary directory so the published measurements remain available for comparison.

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

**Run the pipeline from the simulator.** In a fresh checkout, the following commands download the pinned upstream assets, check the encoder on CUDA, collect 20 trajectories and extend to 80, then extract, train and evaluate. These commands write generated data and replace the result files in that checkout. [Asset downloader](scripts/fetch_assets.py) · [Predictor weights](results/weights)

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

The scientific audit replayed all six checkpoints and re-encoded all 5,888 main and branch clips exactly on the original VM using the original batch shapes. The audit records the checksum of the original experiment ZIP. This repository includes publication-specific documentation and ignore rules. [Scientific audit](audit/verification.txt)

## Interpretation and limitations

This experiment measures the value of planned high-level commands for one controller, one tracking camera and a single 0.4-second horizon. Simulator state supplies information that would require estimation on hardware. Body orientation, ground texture and shadows can contribute to the pooled visual target. The three training seeds share one split, and the 64 branch pairs come from 16 test trajectories.

An action-and-state-only baseline would help isolate the value of the pretrained vision features. Contact prediction, rough terrain, longer rollouts and closed-loop control are open questions. The released policy supplied the locomotion behavior. Supervised regression trained the forecast heads. Using those heads to select actions in model-based reinforcement learning would require a separate test with task-level outcomes.

## Upstream work

Meta supplied the frozen V-JEPA 2 encoder and Hugging Face Transformers supplied its implementation and video processor. [V-JEPA 2](https://github.com/facebookresearch/vjepa2) · [Checkpoint](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) · [Transformers documentation](https://huggingface.co/docs/transformers/model_doc/vjepa2)

Google DeepMind’s MuJoCo Playground supplied the Go1 joystick policy and simulator configuration. MuJoCo Menagerie supplied the Go1 meshes derived from Unitree Robotics’ robot description. The asset downloader records the revisions used. [Playground controller](https://github.com/google-deepmind/mujoco_playground/blob/07cd7c56cfca1fe807072f8a0f2ca42bda1988d4/rss2025/mujoco_playground/experimental/sim2sim/play_go1_joystick.py) · [Menagerie Go1 model and credits](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_go1) · [Go1 asset license](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/unitree_go1/LICENSE)
