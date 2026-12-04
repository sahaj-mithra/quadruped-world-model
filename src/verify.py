"""Verify raw/cached alignment, saved weights and video, and benchmark the full forecast."""
import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import latency
from train import load_head
from vision import FrozenVision

RAW, OUT = Path("data"), Path("results")

@torch.inference_mode()
def main():
    metrics = json.loads((OUT / "metrics.json").read_text())
    seed = metrics["primary_seed"]
    with np.load(OUT / "embeddings.npz") as cached:
        x = {k:cached[k] for k in cached.files}
    files = sorted(RAW.glob("trajectory_*.npz"))
    paths, heights, ups, frame_count = [], [], [], 0
    ref = None
    test_clips = []
    controls = []
    for path in files:
        with np.load(path) as f:
            i = int(f["trajectory"])
            rows = np.flatnonzero(x["trajectory"]==i)
            starts = x["start_frame"][rows]
            rgb, state, times, cmd = f["rgb"], f["states"], f["times"], f["commands"]
            assert rgb.shape==(216,256,256,3) and rgb.dtype==np.uint8
            assert np.isfinite(rgb).all() and np.isfinite(state).all()
            joint_targets = f["joint_targets"]
            assert joint_targets.shape==(215,5,12) and np.isfinite(joint_targets).all()
            assert len(starts)==36 and np.all(np.diff(starts)==6)
            assert str(f["split"]) in metrics["split_trajectory_ids"]
            assert i in metrics["split_trajectory_ids"][str(f["split"])]
            assert np.array_equal(state[starts+1].astype(np.float32),x["state"][rows])
            assert np.array_equal(cmd[starts[:,None]+[1,2,3,4]], x["action"][rows])
            assert np.allclose(np.diff(times),.1) and np.isclose(times[0],.5)
            controls.append(np.abs(cmd).max(0))
            paths.append(np.linalg.norm(np.diff(state[:,:2],axis=0),axis=1).sum())
            heights.extend(state[:,2])
            ups.extend(f["torso_up"])
            frame_count += len(rgb)
            if str(f["split"]) == "test":
                indices = starts[:, None] + [0, 1, 4, 5]
                clips = rgb[indices].reshape(-1, 2, 256, 256, 3)
                test_clips.append(clips)
                if i == 0:
                    ref = (rows[:8], clips[:16])
    with imageio.get_reader(RAW / "simulation.mp4", "ffmpeg") as video:
        meta = video.get_meta_data()
        decoded = sum(1 for frame in video if frame.shape == (256,256,3))
    assert decoded==216 and meta["fps"]==10

    head, _ = load_head(OUT / "weights" / f"conditioned_{seed}.pt", "cuda")
    mask = x["split"]=="test"
    tensor = lambda arr: torch.as_tensor(arr, device="cuda")
    pred = head(tensor(x["z"][mask]),tensor(x["state"][mask]),tensor(x["action"][mask]))
    mse = (pred-tensor(x["y"][mask])).square().mean().item()
    assert np.isclose(mse,metrics["seeds"][str(seed)]["test"]["conditioned"]["mse"])
    with (OUT/"losses.csv").open() as stream:
        logs=list(csv.DictReader(stream))
    for sid, stats in metrics["seeds"].items():
        for kind, fit in stats["fit"].items():
            selected = min((r for r in logs if r["seed"]==sid and r["model"]==kind),
                           key=lambda r:float(r["val_mse"]))
            assert int(selected["epoch"])==fit["epoch"] and float(selected["val_mse"])==fit["val_mse"]
    first_rows, first_batch = ref
    row, current_rgb = first_rows[0], first_batch[0]
    vision = FrozenVision()
    reference_batch = np.stack([x["z"][first_rows], x["y"][first_rows]], axis=1).reshape(16, 1024)
    replay_error = float(np.max(np.abs(vision(first_batch)-reference_batch)))
    isolated = vision(np.repeat(first_batch[:1], 16, axis=0))
    peer_error = float(np.max(np.abs(isolated-reference_batch[0])))
    np.testing.assert_allclose([replay_error, peer_error], 0., atol=1e-6)
    # Evaluate the online, single-clip inference path throughout the held-out set.
    single = np.concatenate([vision(c[None]) for episode in test_clips for c in episode])
    past, future = single[::2], single[1::2]
    delta_z = float(np.sqrt(np.mean((past-x["z"][mask])**2)))
    delta_y = float(np.sqrt(np.mean((future-x["y"][mask])**2)))
    online_mse = {}
    for name in ("independent", "conditioned"):
        model, _ = load_head(OUT/"weights"/f"{name}_{seed}.pt", "cuda")
        estimates = model(tensor(past), tensor(x["state"][mask]), tensor(x["action"][mask]))
        online_mse[name] = float((estimates-tensor(future)).square().mean())
    state, act = tensor(x["state"][row:row+1]),tensor(x["action"][row:row+1])
    full_latency=latency(lambda: head(tensor(vision(current_rgb[None])),state,act), repeats=60)
    assert len(files)==80 and frame_count==17280
    with np.load(OUT/"fork_predictions.npz") as pred_file, np.load(OUT/"fork_embeddings.npz") as branch_cache:
        assert pred_file["zhat"].shape == branch_cache["y"].shape == (64,2,1024)
        assert np.array_equal(pred_file["trajectory"], branch_cache["trajectory"])
        assert np.array_equal(pred_file["block"],branch_cache["block"])
        dp = np.diff(pred_file["zhat"],axis=1)
        dy = np.diff(branch_cache["y"],axis=1)
        n_correct = int(((dp*dy).mean(axis=(1,2))>0).sum())
        assert n_correct==metrics["counterfactual"]["paired_matching_correct"]

    r=dict(trajectories=len(files), frames=frame_count, frames_per_trajectory=216,
           physical_duration_per_trajectory_s=21.5, trajectory_path_m_min_median_max=np.percentile(paths,[0,50,100]).tolist(),
           min_torso_height_m=min(heights), min_up_axis_z=min(ups),
           max_tilt_deg=float(np.degrees(np.arccos(np.clip(min(ups),-1,1)))),
           proportion_frames_height_gt_0p20_and_up_gt_0p8=float(np.mean((np.asarray(heights)>.2)&(np.asarray(ups)>.8))),
           observed_max_abs_command=np.max(controls,axis=0).tolist(),
           mp4=dict(codec=meta.get("codec"),fps=meta["fps"],decoded_frames=decoded,size=meta["size"]),
           replayed_test_mse=mse, batch1_vs_cache_rms={"current":delta_z,"future":delta_y},
           matched_batch_max_abs_error=replay_error, replaced_batch_peers_max_abs_error=peer_error,
           batch1_test_mse=online_mse, batch1_relative_mse_reduction_pct=100*(1-online_mse["conditioned"]/online_mse["independent"]),
           rgb_to_conditioned_prediction_ms=full_latency,
           latency_scope="single real RGB clip in host memory, official preprocessing, encoder, float32 pooling and host cache boundary, then warmed CUDA head with resident state/command; excludes rendering, frame acquisition and disk I/O")
    (OUT / "verification.json").write_text(json.dumps(r, indent=2, allow_nan=False)+"\n")
    print(json.dumps(r, indent=2))

if __name__=="__main__":
    main()
