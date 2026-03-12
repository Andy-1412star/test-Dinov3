# tools/plot_distill_logs.py
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def read_csv(log_path):
    steps = []
    losses = []
    mean_cos = []
    epochs = []
    iters = []
    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            iters.append(int(row["iter"]))
            steps.append(int(row["global_step"]))
            losses.append(float(row["loss"]))
            mean_cos.append(float(row["mean_cos"]))
    return np.array(steps), np.array(epochs), np.array(iters), np.array(losses), np.array(mean_cos)

def smooth(x, k=5):
    if k <= 1:
        return x
    kernel = np.ones(k) / k
    return np.convolve(x, kernel, mode="same")

def plot(log_path, out_png="distill_logs.png", smooth_k=5):
    steps, epochs, iters, losses, mean_cos = read_csv(log_path)
    if len(steps) == 0:
        raise SystemExit("No entries found in log.")
    # smoothing for readability
    s_losses = smooth(losses, smooth_k)
    s_cos = smooth(mean_cos, smooth_k)

    fig, ax1 = plt.subplots(figsize=(9,5))
    ax1.set_xlabel("global_step")
    ax1.set_ylabel("loss")
    ax1.plot(steps, s_losses)
    ax1.tick_params(axis='y')
    ax2 = ax1.twinx()
    ax2.set_ylabel("mean_cos")
    ax2.plot(steps, s_cos)
    ax2.tick_params(axis='y')

    plt.title(f"Distillation logs: {Path(log_path).name}")
    fig.tight_layout()
    plt.savefig(out_png)
    print(f"Saved plot to {out_png}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=str, required=True, help="path to distill_log.csv")
    parser.add_argument("--out", type=str, default="distill_logs.png")
    parser.add_argument("--smooth", type=int, default=5, help="smoothing kernel size")
    args = parser.parse_args()
    plot(args.log, args.out, args.smooth)
