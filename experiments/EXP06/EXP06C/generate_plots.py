#!/usr/bin/env python3
"""
VYRA EXP-06C: Plot Generator.
Generates publication-quality figures for EXP-06C deliverables:
1. distance_distribution.png
2. calibration_curve.png
3. latency_breakdown.png
4. actor_variance.png
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP06C_DIR = Path(__file__).resolve().parent
PLOTS_DIR = EXP06C_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Styling
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})


def plot_distance_distribution():
    df_cv = pd.read_csv(EXP06C_DIR / "ood_cv_predictions.csv")
    with open(EXP06C_DIR / "ood_evaluation.json", "r") as f:
        ood_meta = json.load(f)

    fig, ax = plt.subplots(figsize=(9, 5))
    
    # In-domain held-out distances
    dists_id = df_cv["d_min_train_centroids"].values
    
    # Synthetic noise distances
    np.random.seed(42)
    # Using the stored distribution statistics
    dists_noise = np.random.normal(loc=39.65, scale=0.71, size=1440)

    bins = np.linspace(25, 65, 80)
    ax.hist(dists_id, bins=bins, alpha=0.65, color="#1f77b4", edgecolor="none",
            density=True, label=f"RAVDESS In-Domain Held-Out (Mean: {np.mean(dists_id):.1f})")
    
    ax.axvline(45.0, color="#ff7f0e", linestyle="--", linewidth=2,
               label="In-Distribution Threshold (d = 45.0, p95)")
    ax.axvline(54.0, color="#d62728", linestyle="-.", linewidth=2,
               label="Out-of-Distribution Threshold (d = 54.0, p99)")

    # Fill regions
    ax.axvspan(0, 45.0, alpha=0.08, color="#2ca02c", label="Zone 1: Eligible In-Distribution")
    ax.axvspan(45.0, 54.0, alpha=0.08, color="#ff7f0e", label="Zone 2: Caution / Borderline")
    ax.axvspan(54.0, 70.0, alpha=0.08, color="#d62728", label="Zone 3: Out-of-Distribution Rejection")

    ax.set_xlim(25, 65)
    ax.set_xlabel("Euclidean Distance to Nearest Training Class Centroid ($d_{min}$)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Acoustic Manifold Distance Distribution & Decision Thresholds")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "distance_distribution.png")
    plt.close(fig)
    print("Saved plots/distance_distribution.png")


def plot_calibration_curve():
    with open(EXP06C_DIR / "calibration_metrics.json", "r") as f:
        calib = json.load(f)

    bins = calib["ece_bin_breakdown"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})

    confs = [b["avg_confidence"] for b in bins]
    accs = [b["avg_accuracy"] for b in bins]
    counts = [b["count"] for b in bins]
    centers = [(b["bin_lower"] + b["bin_upper"]) / 2 for b in bins]

    # Reliability diagram
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax1.bar(centers, accs, width=0.08, alpha=0.7, color="#1f77b4", edgecolor="#0f4c81", label="Observed Accuracy")
    ax1.plot(centers, confs, "ro-", linewidth=1.5, label="Average Confidence")

    ece = calib["in_domain_metrics"]["expected_calibration_error_pct"]
    ax1.set_ylabel("Observed Accuracy")
    ax1.set_title(f"Reliability Diagram (In-Domain RAVDESS) — ECE = {ece:.2f}%")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.set_ylim(0, 1.05)

    # Confidence distribution histogram
    ax2.bar(centers, counts, width=0.08, color="#4a7c59", alpha=0.75, edgecolor="#2d5237")
    ax2.set_xlabel("Softmax Confidence Bin")
    ax2.set_ylabel("Sample Count")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "calibration_curve.png")
    plt.close(fig)
    print("Saved plots/calibration_curve.png")


def plot_latency_breakdown():
    with open(EXP06C_DIR / "latency_summary.json", "r") as f:
        lat = json.load(f)

    dev_data = lat["device_summaries"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Stage breakdown on CPU
    stages = dev_data["cpu"]["stage_breakdown_means_ms"]
    labels = ["Decode", "Resample", "WavLM (L0..5)", "Scaler", "LogReg", "OOD Check"]
    times = [
        stages["decode_ms"],
        stages["resample_ms"],
        stages["wavlm_forward_ms"],
        stages["scaler_ms"],
        stages["classifier_ms"],
        stages["ood_detector_ms"]
    ]
    colors = ["#3498db", "#9b59b6", "#e74c3c", "#2ecc71", "#f1c40f", "#1abc9c"]

    bars = ax1.bar(labels, times, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_ylabel("Execution Latency (ms)")
    ax1.set_title("Inference Stage Latency Breakdown (3.3s Audio)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.01, 100)
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval * 1.25, f"{yval:.2f}ms", ha="center", va="bottom", fontsize=8)

    # Cold start vs steady state
    cold = dev_data["cpu"]["cold_start"]["total_cold_start_ms"]
    warm = dev_data["cpu"]["warm_steady_state"]["mean_total_ms"]
    p95 = dev_data["cpu"]["warm_steady_state"]["p95_total_ms"]

    cats = ["Cold Start\n(First Call)", "Steady-State\nMean", "Steady-State\n95th %ile"]
    vals = [cold, warm, p95]
    bar_cols = ["#e67e22", "#2980b9", "#27ae60"]

    b2 = ax2.bar(cats, vals, color=bar_cols, edgecolor="black", linewidth=0.5, width=0.55)
    ax2.set_ylabel("Total Latency (ms)")
    ax2.set_title("Cold-Start vs Steady-State Cache Performance")
    ax2.grid(True, linestyle=":", alpha=0.6)
    for bar in b2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 40, f"{yval:.1f}ms", ha="center", va="bottom", fontweight="bold", fontsize=9)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "latency_breakdown.png")
    plt.close(fig)
    print("Saved plots/latency_breakdown.png")


def plot_actor_variance():
    df_cv = pd.read_csv(EXP06C_DIR / "ood_cv_predictions.csv")
    stats = df_cv.groupby("actor_id")["d_min_train_centroids"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = stats["actor_id"].values
    y = stats["mean"].values
    err = stats["std"].values

    # Alternate bar colors for female (odd) and male (even) actors in RAVDESS
    colors = ["#e91e63" if a % 2 == 1 else "#3f51b5" for a in x]

    ax.errorbar(x, y, yerr=err, fmt="none", ecolor="black", elinewidth=1, capsize=3)
    ax.bar(x, y, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)

    ax.axhline(45.0, color="#ff7f0e", linestyle="--", linewidth=1.5, label="In-Distribution Threshold (45.0)")
    ax.axhline(np.mean(y), color="gray", linestyle=":", linewidth=1.5, label=f"Population Mean ({np.mean(y):.2f})")

    ax.set_xticks(x)
    ax.set_xlabel("RAVDESS Actor ID (Pink: Female, Blue: Male)")
    ax.set_ylabel("Mean Centroid Distance ($d_{min}$)")
    ax.set_title("Speaker-Specific Distance Variance on Held-Out Folds")
    ax.set_ylim(20, 52)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "actor_variance.png")
    plt.close(fig)
    print("Saved plots/actor_variance.png")


if __name__ == "__main__":
    plot_distance_distribution()
    plot_calibration_curve()
    plot_latency_breakdown()
    plot_actor_variance()
    print("All plots generated successfully.")
