"""
Plot the SUMMED episode return (agent_0 + agent_1) over training.

    python plot_returns.py                                   # results/returns.csv -> results/returns.png
    python plot_returns.py --random-baseline -39.28          # or set the random-policy level by hand
    (by default read from results/eval_summary.json, else results/eval_random.json)

Faint line = raw per-episode return (noisy: random start positions + exploration noise).
Bold line  = moving average, which shows the learning trend.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, BLUE_LIGHT, GRAY, TEXT, TEXT_2 = "#257de0", "#b6d5f8", "#666666", "#191919", "#666666"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/returns.csv")
    p.add_argument("--out", default="results/returns.png")
    p.add_argument("--window", type=int, default=500, help="moving-average window (episodes)")
    p.add_argument("--random-baseline", type=float, default=None,
                   help="mean summed return of a random policy; if omitted, read from "
                        "results/eval_random.json (written by evaluate.py --random)")
    args = p.parse_args()

    if args.random_baseline is None:
        if os.path.exists("results/eval_summary.json"):        # from evaluate.py --compare-random
            with open("results/eval_summary.json") as f:
                args.random_baseline = json.load(f)["random"]["summed_return"]["mean"]
            print(f"random baseline from results/eval_summary.json: {args.random_baseline:.2f}")
        elif os.path.exists("results/eval_random.json"):       # from evaluate.py --random
            with open("results/eval_random.json") as f:
                args.random_baseline = json.load(f)["mean_summed_return"]
            print(f"random baseline from results/eval_random.json: {args.random_baseline:.2f}")

    df = pd.read_csv(args.csv)
    ma = df["summed_return"].rolling(args.window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(df["episode"], df["summed_return"], color=BLUE_LIGHT, lw=0.6, label="per episode")
    ax.plot(df["episode"], ma, color=BLUE, lw=2, label=f"moving average ({args.window} ep)")
    if args.random_baseline is not None:
        ax.axhline(args.random_baseline, color=GRAY, lw=1.2, ls="--")
        ax.text(df["episode"].iloc[-1], args.random_baseline, "  random policy",
                color=TEXT_2, va="bottom", ha="right", fontsize=9)

    ax.set_title("MADDPG on MPE2 Simple Spread (N=2, continuous actions)",
                 color=TEXT, fontsize=12, loc="left")
    ax.set_xlabel("Training episode", color=TEXT_2)
    ax.set_ylabel("Summed episode return (agent_0 + agent_1)\nhigher is better (0 = perfect)",
                  color=TEXT_2)
    # Clip the y-range to the bulk of the data so rare very bad episodes don't squash the curve.
    lo = min(df["summed_return"].quantile(0.005), ma.min())
    ax.set_ylim(lo, max(0, df["summed_return"].max()) + 2)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2)
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
