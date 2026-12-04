"""Fit residual MLPs to frozen embeddings with trajectory-level validation."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

PRIMARY_SEED = 17
SEEDS = (PRIMARY_SEED, 29, 43)
KINDS = ("independent", "conditioned")
FEATURES = ("z", "state", "action", "y")

def load_cache(path, device):
    with np.load(path) as f:
        batches = {}
        groups = []
        for split in ("train", "val", "test"):
            mask = f["split"] == split
            assert mask.any()
            ids = set(f["trajectory"][mask])
            assert all(ids.isdisjoint(previous) for previous in groups)
            groups.append(ids)
            batches[split] = {k: torch.as_tensor(f[k][mask], device=device) for k in FEATURES}
            batches[split]["trajectory"] = f["trajectory"][mask]
    return batches

class Predictor(nn.Module):
    def __init__(self, conditioned):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(1024, 64), nn.LayerNorm(64), nn.GELU())
        self.fuse = nn.Linear(64 + 37, 128)
        self.decode = nn.Sequential(nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1024))
        self.plan = nn.Linear(12, 128, bias=False) if conditioned else None
        for name, shape in (("z", 1024), ("state", 37), ("action", 3)):
            self.register_buffer(name+"_mean", torch.zeros(shape))
            self.register_buffer(name+"_scale", torch.ones(shape))
        self.register_buffer("delta_scale", torch.ones(()))

    @torch.no_grad()
    def fit_scalers(self, train):
        for key in ("z", "state", "action"):
            values = train[key].reshape(-1, train[key].size(-1))
            getattr(self, key+"_mean").copy_(values.mean(0))
            getattr(self, key+"_scale").copy_(values.std(0, unbiased=False).clamp_min(1e-5))
        self.delta_scale.copy_((train["y"]-train["z"]).square().mean().sqrt().clamp_min(1e-6))

    def forward(self, z, state, action=None):
        vis = self.visual((z-self.z_mean) / self.z_scale)
        state = (state-self.state_mean) / self.state_scale
        h = self.fuse(torch.cat((vis, state), dim=-1))
        if self.plan is not None:
            plan = ((action-self.action_mean) / self.action_scale).flatten(1)
            h = h + self.plan(plan)
        return z + self.delta_scale * self.decode(h)

def load_head(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    head = Predictor(ckpt["conditioned"]).to(device)
    head.load_state_dict(ckpt["model"])
    return head.eval(), ckpt

def mse(model, data):
    with torch.inference_mode():
        pred = model(data["z"], data["state"], data["action"])
        return (pred-data["y"]).square().mean().item()

def fit(train, val, out, kind, seed):
    torch.manual_seed(seed)
    device = train["z"].device
    model = Predictor(kind == "conditioned").to(device)
    model.fit_scalers(train)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sampler = torch.Generator(device="cpu").manual_seed(2000 + seed)
    best = float("inf")
    history = []
    t0 = perf_counter()
    for epoch in range(1, 61):
        model.train()
        order = torch.randperm(len(train["z"]), generator=sampler).to(device)
        for rows in order.split(64):
            z, state, action, y = (train[k][rows] for k in FEATURES)
            loss = ((model(z, state, action) - y) / model.delta_scale).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        train_loss, val_loss = mse(model, train), mse(model, val)
        history.append(dict(seed=seed, model=kind, epoch=epoch, train_mse=train_loss, val_mse=val_loss))
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save(dict(conditioned=model.plan is not None, model=model.state_dict(), seed=seed,
                            epoch=epoch, val_mse=best, train_mse=train_loss,
                            parameters=sum(p.numel() for p in model.parameters())),
                       out / f"{kind}_{seed}.pt")
        if epoch - best_epoch >= 8:
            break
    print(f"{kind} seed={seed} selected epoch={best_epoch}, val MSE={best:.7f}, "
          f"ran {epoch} epochs in {perf_counter()-t0:.2f}s", flush=True)
    return history

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("results"))
    args = p.parse_args()
    torch.set_num_threads(2)
    batches = load_cache(args.dir / "embeddings.npz", "cuda")
    out = args.dir / "weights"
    out.mkdir(exist_ok=True)
    history = []
    for seed in SEEDS:
        for kind in KINDS:
            history += fit(batches["train"], batches["val"], out, kind, seed)
    with (args.dir / "losses.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
