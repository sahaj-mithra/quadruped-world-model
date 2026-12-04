"""Fetch immutable public assets. Run from the project root."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess

MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
HF_REV = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
PLAY_REV = "07cd7c56cfca1fe807072f8a0f2ca42bda1988d4"
MEN_REV = "526cc497b73413ecd990200b926be9357c6e6b26"
PLAY = f"https://raw.githubusercontent.com/google-deepmind/mujoco_playground/{PLAY_REV}/rss2025/mujoco_playground"
MEN = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{MEN_REV}/unitree_go1"
HF = f"https://huggingface.co/{MODEL_ID}/resolve/{HF_REV}"
BASE = Path(".cache")
items = [(f"{HF}/{n}?download=true", BASE / "model" / n)
         for n in ("config.json", "video_preprocessor_config.json", "model.safetensors")]
items += [(f"{PLAY}/_src/locomotion/go1/xmls/{n}", BASE / "go1" / n) for n in
          ("go1_mjx_feetonly.xml", "scene_mjx_feetonly_flat_terrain.xml", "sensor_feet.xml")]
items += [(f"{MEN}/assets/{n}.stl", BASE / "go1" / f"{n}.stl")
          for n in ("trunk", "hip", "thigh", "calf", "thigh_mirror")]
items.append((f"{PLAY}/experimental/sim2sim/onnx/go1_policy.onnx", BASE / "go1/go1_policy.onnx"))

def fetch(item):
    url, path = item
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(part), url], check=True)
        part.replace(path)

if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, items))
    sha = hashlib.sha256()
    with (BASE / "model/model.safetensors").open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            sha.update(buf)
    assert sha.hexdigest() == "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b"
    print("Checkpoint verified. Go1 assets available.")
