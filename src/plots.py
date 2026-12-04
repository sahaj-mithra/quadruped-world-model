"""Render comparison and learning curves directly from the recorded measurements."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUT = Path("results")
LABEL = ["Persistence", "No action", "Correct action", "Shuffled action"]
ORDER = ["persistence", "independent", "conditioned", "shuffled"]
PALETTE = ["#677381","#32658b","#b24e26","#82709a"]

def read_csv(filename):
    with (OUT / filename).open() as f:
        return list(csv.DictReader(f))

def comparison(seed):
    rows = [r for r in read_csv("by_trajectory.csv") if int(r["seed"]) == seed]
    fig, axes = plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    for ax, key, title in zip(axes, ["mse","cosine"], ["Latent MSE  ↓","Cosine similarity  ↑"]):
        grouped = np.array([[float(r[key]) for r in rows if r["model"] == k] for k in ORDER])
        ax.plot(np.arange(4), grouped, color="#b7bcc0", alpha=.5, lw=.8)
        for j,color in enumerate(PALETTE):
            ax.scatter(np.full(grouped.shape[1],j),grouped[j],color=color,s=10,alpha=.50)
            ax.scatter(j,grouped[j].mean(), marker="D",s=68,edgecolor="white",linewidth=1,
                       color=color,zorder=5)
        ax.set_xticks(range(4),LABEL,rotation=17,ha="right")
        ax.set_xlim(-.35,3.35)
        ax.set_title(title,loc="left",fontsize=12)
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        ax.grid(axis="y",alpha=.18)
    fig.suptitle("Forecasts on 16 held-out Go1 trajectories",fontsize=15)
    fig.supxlabel("Each line follows one trajectory. Diamonds show the test means.",fontsize=10)
    fig.savefig(OUT / "model_comparison.png",dpi=180)
    plt.close(fig)

def learning(seed, fits):
    rows = [r for r in read_csv("losses.csv") if int(r["seed"]) == seed]
    fig, ax = plt.subplots(figsize=(7.5,4.4), layout="constrained")
    for kind,color,label in zip(ORDER[1:3],PALETTE[1:3],LABEL[1:3]):
        history = [r for r in rows if r["model"]==kind]
        epochs = [int(r["epoch"]) for r in history]
        for key,style,name in (("train_mse","--","train"),("val_mse","-","validation")):
            ax.plot(epochs,[float(r[key]) for r in history],ls=style,color=color,label=f"{label}, {name}")
        fit = fits[kind]
        ax.scatter(fit["epoch"],fit["val_mse"],marker="D",color=color,edgecolor="white",zorder=3)
    ax.set(xlabel="Epoch",ylabel="Raw latent MSE",title="Learning curves · diamonds mark selected validation checkpoints")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False,ncol=2,fontsize=9)
    ax.grid(axis="y",alpha=.2)
    fig.savefig(OUT / "training_loss.png",dpi=180)
    plt.close(fig)

def fork_example(metrics):
    example = metrics["counterfactual"]["first_pair"]
    i,b = example["trajectory"],example["block"]
    with np.load(f"data/trajectory_{i:03}.npz") as traj:
        past = traj["rgb"][6*b+1]
    with np.load(f"data/branches/fork_{i:03}_{b:02}.npz") as branch:
        turns = branch["rgb"][:,1]
    fig,axes = plt.subplots(1,3,figsize=(9.1,3.5),layout="constrained")
    for ax, im, title in zip(axes,[past,*turns],["Shared starting frame","Left turn · +1.3 rad/s","Right turn · −1.3 rad/s"]):
        ax.imshow(im)
        ax.set_title(title,fontsize=11)
        ax.set_axis_off()
    fig.suptitle("Identical state, two 0.4-second command sequences",fontsize=15)
    fig.supxlabel(f"Rendered simulator outcomes. Latent separation (RMS)  ·  measured {example['actual_rms']:.3f}  ·  predicted {example['predicted_rms']:.3f}",fontsize=10)
    fig.savefig(OUT / "paired_turns.png",dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    metrics = json.loads((OUT/"metrics.json").read_text())
    seed = metrics["primary_seed"]
    comparison(seed)
    learning(seed,metrics["seeds"][str(seed)]["fit"])
    fork_example(metrics)
