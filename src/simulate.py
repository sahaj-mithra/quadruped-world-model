"""Collect headless Go1 trajectories under an existing joystick locomotion policy."""
import argparse
import copy
import json
import os
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort

ASSETS = Path(".cache/go1")
ROOT = Path("data")
BLOCK = 6
FRAMES = 36 * BLOCK
LIMIT = np.array([0.9, 0.50, 1.6], np.float32)
BRANCH_IDS = (5, 13, 21, 29)

def split(i):
    r = i % 10
    return "test" if r < 2 else "val" if r == 2 else "train"

def load_model():
    # Place upstream XMLs and meshes in one in-memory MuJoCo asset directory.
    robot = ET.parse(ASSETS / "go1_mjx_feetonly.xml").getroot()
    robot.find("compiler").attrib.pop("meshdir")
    for mesh in robot.findall("asset/mesh"):
        mesh.set("file", Path(mesh.get("file")).name)
    assets = {p.name: p.read_bytes() for p in ASSETS.glob("*.stl")}
    assets["go1_mjx_feetonly.xml"] = ET.tostring(robot)
    assets["sensor_feet.xml"] = (ASSETS / "sensor_feet.xml").read_bytes()
    scene = ET.parse(ASSETS / "scene_mjx_feetonly_flat_terrain.xml").getroot()
    scene.find("visual/quality").set("shadowsize", "1024")
    texture = scene.find("asset/texture[@name='groundplane']")
    texture.set("rgb1", "0.58 0.61 0.60")
    texture.set("rgb2", "0.68 0.70 0.68")
    texture.set("markrgb", "0.43 0.46 0.46")
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=assets)
    assert model.nu == 12 and np.isclose(model.opt.timestep, 0.004)
    return model

class Simulator:
    def __init__(self):
        self.model = load_model()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.policy = ort.InferenceSession(str(ASSETS / "go1_policy.onnx"), opt,
                                           providers=["CPUExecutionProvider"])
        self.home = self.model.keyframe("home").qpos[7:].copy()
        self.renderer = mujoco.Renderer(self.model, 256, 256)
        self.camera = mujoco.MjvCamera()
        self.camera.distance = 1.28
        self.camera.azimuth = 116
        self.camera.elevation = -17

    def advance(self, data, last_action, command):
        # 100 ms per RGB interval, 5 feedback updates, 5 physics steps per update.
        targets = []
        for _ in range(5):
            gravity = -data.site("imu").xmat.reshape(3, 3)[2]
            obs = np.concatenate((data.sensor("local_linvel").data, data.sensor("gyro").data,
                                  gravity, data.qpos[7:] - self.home, data.qvel[6:],
                                  last_action, command)).astype(np.float32)
            last_action = self.policy.run(["continuous_actions"], {"obs": obs[None]})[0][0]
            target = self.home + 0.5 * last_action
            data.ctrl[:] = np.clip(target, *self.model.actuator_ctrlrange.T)
            targets.append(data.ctrl.copy())
            mujoco.mj_step(self.model, data, nstep=5)
            mujoco.mj_forward(self.model, data)  # align sensors/visual geometry with qpos
        return last_action, targets

    def render(self, data):
        self.camera.lookat[:] = [*data.qpos[:2], 0.21]
        self.renderer.update_scene(data, camera=self.camera)
        return self.renderer.render()

    def reset(self, rng):
        d = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, d, 0)
        yaw = rng.uniform(-np.pi, np.pi)
        d.qpos[:2] = rng.uniform(-0.25, 0.25, 2)
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[7:] += rng.normal(0, 0.025, 12)
        d.qvel[:] = rng.normal(0, 0.025, self.model.nv)
        mujoco.mj_forward(self.model, d)
        last = np.zeros(12, np.float32)
        for _ in range(5):
            last, _ = self.advance(d, last, np.zeros(3))
        return d, last

def plan(rng, nframes):
    """Draw the entire command tape before simulation, independent of future states."""
    tape = np.zeros((nframes - 1, 3), np.float32)
    last = np.zeros(3, np.float32)
    for t in range(1, nframes - 1, BLOCK):
        dest = rng.uniform(-LIMIT, LIMIT)
        mode = rng.choice(["mixed", "shuffle", "turn", "forward", "halt", "ramp"],
                          p=[.30, .12, .16, .18, .08, .16])
        if mode == "turn":
            dest[:2] *= .15
        elif mode == "forward":
            dest[1:] *= .12
        elif mode == "halt":
            dest[:] = 0
        elif mode == "shuffle":
            dest[::2] *= .15
        length = min(BLOCK, len(tape) - t)
        if mode == "ramp":
            tape[t:t+length] = np.linspace(last, dest, length + 1)[1:]
        else:
            tape[t:t+length] = dest
        last = tape[t+length-1]
    assert np.all(np.abs(tape) <= LIMIT + 1e-6)
    return tape

def fork(sim, d, last, idx, block, out):
    """Simulate both turn directions from bitwise-identical integration/controller state."""
    frames, final_states, actions = [], [], []
    for yaw in (1.3, -1.3):
        branch = copy.copy(d)
        la = last.copy()
        assert np.array_equal(branch.qpos, d.qpos) and np.array_equal(branch.qvel, d.qvel)
        cmd = np.array([0.55, 0.0, yaw], np.float32)
        tape = np.tile(cmd, (4, 1))
        rgb = []
        for k, c in enumerate(tape):
            la, _ = sim.advance(branch, la, c)
            if k >= 2:
                rgb.append(sim.render(branch))
        frames.append(rgb)
        final_states.append(np.r_[branch.qpos, branch.qvel])
        actions.append(tape)
    np.savez_compressed(out / f"fork_{idx:03}_{block:02}.npz", rgb=np.array(frames),
                        actions=actions, final_states=final_states, trajectory=idx,
                        block=block, origin_state=np.r_[d.qpos, d.qvel], origin_time=d.time)

def collect(sim, idx, blocks, out):
    rng = np.random.default_rng(1000 + idx)
    d, last = sim.reset(rng)
    n = blocks * BLOCK
    commands = plan(rng, n)
    rgb, states, times, targets, up = [], [], [], [], []
    for frame in range(n):
        rgb.append(sim.render(d))
        states.append(np.r_[d.qpos, d.qvel])
        times.append(d.time)
        up.append(d.site("imu").xmat.reshape(3, 3)[2, 2])
        if split(idx) == "test" and frame % BLOCK == 1 and frame // BLOCK in BRANCH_IDS:
            fork(sim, d, last, idx, frame // BLOCK, out / "branches")
        if frame < n - 1:
            last, target = sim.advance(d, last, commands[frame])
            targets.append(target)
    states = np.asarray(states)
    assert np.isfinite(states).all() and np.allclose(np.diff(times), .1)
    np.savez_compressed(out / f"trajectory_{idx:03}.npz", rgb=np.array(rgb),
                        states=states, times=times, commands=commands,
                        joint_targets=np.array(targets, np.float32), torso_up=up,
                        trajectory=idx, seed=1000+idx, split=split(idx))
    if idx == 0:
        imageio.mimwrite(out / "simulation.mp4", rgb, fps=10, codec="libx264",
                         pixelformat="yuv420p", quality=8)
    return dict(id=idx, split=split(idx), min_height=float(states[:, 2].min()),
                min_up=float(np.min(up)), path_m=float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=20)
    p.add_argument("--blocks", type=int, default=36)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    (args.out / "branches").mkdir(parents=True, exist_ok=True)
    sim = Simulator()
    try:
        for i in range(args.start, args.stop):
            t = perf_counter()
            print(json.dumps({**collect(sim, i, args.blocks, args.out),
                              "seconds": round(perf_counter()-t, 2)}), flush=True)
    finally:
        sim.renderer.close()
