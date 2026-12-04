"""Score the prespecified held-out trajectories, command permutations and paired turns."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

from train import KINDS, PRIMARY_SEED, SEEDS, load_cache, load_head

NAMES = ("persistence", "independent", "conditioned", "shuffled")

def row_metrics(pred, truth):
    return torch.stack([(pred-truth).square().mean(1), F.cosine_similarity(pred, truth)], 1).cpu().numpy()

def permutations(groups, actions, n=32):
    """Permute entire plans across episodes. Every recipient gets a different command tape."""
    rng = np.random.default_rng(923)
    ids = np.unique(groups)
    result = []
    for _ in range(n):
        source_ids = np.roll(ids, rng.integers(1, len(ids)))
        perm = np.empty(len(groups), dtype=int)
        for dest, src in zip(ids, source_ids):
            rows = np.flatnonzero(groups == dest)
            donors = np.flatnonzero(groups == src)
            assert len(rows) == len(donors)
            for retry in range(1000):
                donor_rows = rng.permutation(donors)
                if (actions[donor_rows] != actions[rows]).any(axis=(1,2)).all():
                    break
            else:
                raise RuntimeError("Could not match distinct command tapes")
            perm[rows] = donor_rows
        assert len(np.unique(perm)) == len(groups) and (groups[perm] != groups).all()
        result.append(perm)
    return result

def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def latency(call, repeats=200):
    for _ in range(20):
        call()
    torch.cuda.synchronize()
    ms = []
    for _ in range(repeats):
        t = perf_counter_ns()
        call()
        torch.cuda.synchronize()
        ms.append((perf_counter_ns()-t)*1e-6)
    return dict(p50=float(np.median(ms)), p95=float(np.percentile(ms,95)), repeats=repeats)

def paired_summary(ind, ac):
    # Sixteen trajectories form the inference units. Each contains the same number of samples.
    rng = np.random.default_rng(8042)
    rows = rng.integers(0, len(ind), size=(10000, len(ind)))
    boots = 100 * (1 - ac[rows].mean(1) / ind[rows].mean(1))
    return dict(relative_mse_reduction_pct=float(100 * (1-ac.mean()/ind.mean())),
                trajectory_bootstrap_95pct=np.percentile(boots, [2.5,97.5]).tolist(),
                trajectories_improved=int(sum(ac < ind)), trajectories=len(ind))

@torch.inference_mode()
def forks(head, path, out):
    with np.load(path) as f:
        state, z, action, truth = [torch.from_numpy(f[k]).to("cuda") for k in ("state","z","action","y")]
        n = len(z)
        pred = head(z.repeat_interleave(2, dim=0), state.repeat_interleave(2, dim=0),
                    action.flatten(0,1)).reshape(n,2,-1)
        diff_pred, diff_true = pred[:,0]-pred[:,1], truth[:,0]-truth[:,1]
        dot = (diff_true*diff_pred).mean(1)
        rows = [dict(trajectory=int(f["trajectory"][i]), block=int(f["block"][i]),
                     actual_rms=diff_true[i].square().mean().sqrt().item(),
                     predicted_rms=diff_pred[i].square().mean().sqrt().item(),
                     difference_cosine=F.cosine_similarity(diff_true[i:i+1],diff_pred[i:i+1]).item(),
                     matching_correct=int(dot[i]>0)) for i in range(n)]
        write_rows(out / "forks.csv", rows)
        np.savez_compressed(out / "fork_predictions.npz", zhat=pred.cpu().numpy(),
                            trajectory=f["trajectory"], block=f["block"])
        null = diff_true.square().mean().item()
        return dict(pairs=n, test_trajectories=len(np.unique(f["trajectory"])),
                    paired_matching_correct=int((dot>0).sum()), tied=int((dot==0).sum()),
                    mean_difference_cosine=float(np.mean([r["difference_cosine"] for r in rows])),
                    predicted_difference_rms=diff_pred.square().mean().sqrt().item(),
                    actual_difference_rms=null**0.5, contrast_mse=(diff_pred-diff_true).square().mean().item(),
                    zero_contrast_mse=null, first_pair=rows[0])

@torch.inference_mode()
def evaluate(out):
    batches = load_cache(out / "embeddings.npz", "cuda")
    test = batches["test"]
    z, s, a, y = [test[k] for k in ("z","state","action","y")]
    groups = test["trajectory"]
    perms = [torch.as_tensor(p, device="cuda") for p in permutations(groups, a.cpu().numpy())]
    report = dict(target="frozen V-JEPA 2 ViT-L mean-pooled visual feature", horizon_seconds=0.4,
                  primary_seed=PRIMARY_SEED, shuffle_permutations=len(perms),
                  split_trajectory_ids={k: np.unique(v["trajectory"]).tolist() for k,v in batches.items()},
                  sample_counts={k:len(v["z"]) for k,v in batches.items()}, seeds={})
    rows = []
    for seed in SEEDS:
        metrics = {"persistence": row_metrics(z,y)}
        fits, heads = {}, {}
        for kind in KINDS:
            head, ckpt = load_head(out / "weights" / f"{kind}_{seed}.pt", "cuda")
            heads[kind] = head
            metrics[kind] = row_metrics(head(z,s,a),y)
            fits[kind] = {k:ckpt[k] for k in ("parameters","epoch","val_mse","train_mse")}
        ac = heads["conditioned"]
        metrics["shuffled"] = np.mean([row_metrics(ac(z,s,a[p]),y) for p in perms], axis=0)
        grouped = {kind: np.stack([values[groups==i].mean(0, dtype=np.float64) for i in np.unique(groups)])
                   for kind, values in metrics.items()}
        for kind, pairs in grouped.items():
            for idx,(err,cos) in zip(np.unique(groups), pairs):
                rows.append(dict(seed=seed, model=kind, trajectory=int(idx), mse=err, cosine=cos))
        overall = {kind:dict(zip(("mse","cosine_similarity"), values.mean(0).tolist()))
                   for kind,values in grouped.items()}
        summary = paired_summary(grouped["independent"][:,0],grouped["conditioned"][:,0])
        report["seeds"][str(seed)] = dict(test=overall, fit=fits, paired=summary)
        if seed == PRIMARY_SEED:
            report["counterfactual"] = forks(ac, out/"fork_embeddings.npz", out)
            one_z, one_s, one_a = z[:1], s[:1], a[:1]
            report["head_latency_ms"] = {
                "persistence": latency(lambda: one_z),
                "independent": latency(lambda: heads["independent"](one_z,one_s)),
                "conditioned": latency(lambda: ac(one_z,one_s,one_a))}
    report["latency_method"] = "GPU-resident float32 inputs, batch one, warm-up 20, host wall clock through CUDA synchronization. Persistence returns an existing vector. Shuffled reuses the conditioned head."
    write_rows(out / "by_trajectory.csv", rows)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["seeds"][str(PRIMARY_SEED)], indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("results"))
    args = p.parse_args()
    torch.set_num_threads(2)
    evaluate(args.dir)
