"""Cache aligned past/future embeddings and the exact input slices for all predictors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from vision import FrozenVision

def batch_encode(vision, clips, batch_size, times):
    pieces = []
    for start in range(0, len(clips), batch_size):
        batch = clips[start:start + batch_size]
        t = perf_counter()
        pieces.append(vision(batch))
        times.append((len(batch), perf_counter() - t))
    return np.concatenate(pieces)

def extract(raw, out, batch_size):
    t0 = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    vision = FrozenVision()
    main = defaultdict(list)
    branches = defaultdict(list)
    times = []
    for fp in sorted(raw.glob("trajectory_*.npz")):
        with np.load(fp) as f:
            rgb, states, commands = f["rgb"], f["states"], f["commands"]
            idx, times_s = int(f["trajectory"]), f["times"]
            starts = np.arange(0, len(rgb)-5, 6)
            indices = starts[:, None] + [0, 1, 4, 5]
            assert np.unique(indices).size == indices.size
            clips = rgb[indices].reshape(-1, 2, *rgb.shape[1:])
            zz = batch_encode(vision, clips, batch_size, times).reshape(len(starts), 2, -1)
            assert np.isfinite(zz).all()
            actions = commands[starts[:, None] + [1, 2, 3, 4]]
            assert np.allclose(times_s[starts+5] - times_s[starts+1], .4)
            columns = dict(z=zz[:, 0], y=zz[:, 1], state=states[starts+1].astype(np.float32),
                           action=actions, trajectory=np.full(len(starts), idx),
                           split=np.repeat(f["split"][()], len(starts)), start_frame=starts)
            for key, val in columns.items():
                main[key].append(val)
        for path in sorted((raw / "branches").glob(f"fork_{idx:03}_*.npz")):
            with np.load(path) as b:
                block = int(b["block"])
                assert np.array_equal(b["origin_state"], states[starts[block]+1])
                assert np.isclose(b["origin_time"], times_s[starts[block]+1])
                images = b["rgb"]
                targets = batch_encode(vision, images, batch_size, times)
                for key, val in dict(z=zz[block, 0], state=columns["state"][block],
                                     action=b["actions"], y=targets, trajectory=idx,
                                     block=block).items():
                    branches[key].append(val)
        print(f"trajectory {idx:03} cached in memory", flush=True)
    assert main
    arrays = {k: np.concatenate(v) for k, v in main.items()}
    np.savez_compressed(out / "embeddings.npz", **arrays)
    if branches:
        np.savez_compressed(out / "fork_embeddings.npz", **{k: np.stack(v) for k,v in branches.items()})
    seconds = sum(x[1] for x in times)
    count = sum(x[0] for x in times)
    meta = dict(main_shapes={k:list(v.shape) for k,v in arrays.items()}, raw_rgb_dtype="uint8",
                cached_embedding_dtype=str(arrays["z"].dtype), pooling="float32 mean over all output tokens",
                batch_size_limit=batch_size, total_clips_including_forks=count,
                input_per_clip=[2,3,256,256], tokens_per_clip=[256,1024], pooled_dim=1024,
                elapsed_s=perf_counter()-t0, preprocessing_encoding_pooling_seconds=seconds,
                ms_per_clip_amortized=1000*seconds/count,
                split_counts={s: int(sum(arrays["split"]==s)) for s in np.unique(arrays["split"])})
    (out / "extraction.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    extract(args.raw, args.out, args.batch_size)
