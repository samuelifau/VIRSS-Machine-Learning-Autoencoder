"""Render the public figures directly from the archived aggregate observations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
TEAL, ORANGE, BLUE = "#187677", "#ae592c", "#315382"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "denpasar", "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.savefig(OUT / (name + ".svg"), bbox_inches="tight", metadata={"Date": None})
    svg = OUT / (name + ".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)

def main():
    hist = pd.read_csv(ROOT / "evidence/history.csv")
    evidence = pd.read_csv(ROOT / "evidence/matched_reconstruction.csv")
    title = {"observed_ae": "Observed-cell AE", "hidden_ae": "Hidden-cell AE", "PCA16": "Window PCA16"}

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained")
    for ax, (method, frame) in zip(axes, hist.groupby("method", sort=False)):
        for field, color in [("train", TEAL), ("validation", ORANGE)]:
            ax.plot(frame.epoch, frame[field], label=field.capitalize(), color=color)
        ax.set(title=title[method], xlabel="Epoch", ylabel="Native objective MSE")
        ax.legend(frameon=False)
    save(fig, "history")

    fig, ax = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    for i, (method, color) in enumerate(zip(title, [BLUE, TEAL, ORANGE])):
        vals = evidence[evidence.method == method].set_index("split").loc[["validation", "test"], "mse"]
        bars = ax.bar(np.arange(2) + (i-1)*.24, vals, width=.22, label=title[method], color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
    ax.set(xticks=[0,1], xticklabels=["2023 validation", "2024 exploratory"], ylabel="Hidden-cell MSE (standardized²)", ylim=(0,3.65))
    ax.legend(ncol=3, frameon=False, loc="upper center")
    save(fig, "matched")

    fig = plt.figure(figsize=(11, 2.5), facecolor="#102c3c")
    fig.text(.045,.72,"VIIRS  /  DENPASAR",color="#7ce0c8",size=14,weight="bold")
    fig.text(.045,.45,"Learning from nighttime light",color="white",size=25,weight="bold")
    fig.text(.045,.24,"Temporal reconstruction   •   2020–2024",color="#d2e4e6",size=13)
    ax=fig.add_axes([.68,.24,.28,.58],facecolor="#102c3c")
    g=hist[hist.method=="observed_ae"]
    ax.plot(g.epoch,g.validation,color="#7ce0c8",lw=2)
    ax.plot(g.epoch,g.train,color="#eda26d",lw=2)
    ax.axis("off")
    fig.text(.68,.16,"Observed-cell AE · recorded MSE",color="white",fontsize=9)
    save(fig,"banner")

    fig,ax=plt.subplots(figsize=(11,2.35))
    ax.set(xlim=(0,10),ylim=(0,2));ax.axis("off")
    for i,(heading,detail) in enumerate([("Screen","Eligible dates\nand QA mask"),("Split","Train / validation /\nexploratory test"),("Standardize","Per-pixel training\nmean and SD"),("Encode","32-date windows\nwith stride 8"),("Evaluate","Shared hidden cells\nand pixel means")]):
        left=.04+2*i
        ax.add_patch(FancyBboxPatch((left,.32),1.73,1.32,boxstyle="round,pad=.02",fc="#ebf5f4",ec="#8eb6b4"))
        ax.text(left+.865,1.25,heading,ha="center",weight="bold",color="#164b52")
        ax.text(left+.865,.77,detail,ha="center",va="center",fontsize=9)
        if i<4:ax.annotate("",(left+1.98,.99),(left+1.76,.99),arrowprops={"arrowstyle":"->","color":"#476672"})
    save(fig,"workflow")

if __name__ == "__main__":
    main()
