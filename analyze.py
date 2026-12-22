"""Summarize a results folder: printed tables, summary.csv, and two figures.

    python analyze.py results/pilot
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from precision import MODES

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/pilot")
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    if not runs:
        raise SystemExit(f"no finished runs in {folder}")
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("log", "data", "val_acc")} for r in runs])
    df["unchanged"] = [np.mean([e["unchanged"] for e in r["log"] if e["unchanged"] is not None and r["status"] == "ok"] or [np.nan]) for r in runs]
    df["mode"] = pd.Categorical(df["mode"], [m for m in MODES if m in set(df["mode"])], ordered=True)
    note = "SYNTHETIC smoke-test data, not a result. " if any(r["data"]["synthetic"] for r in runs) else ""
    keys = ["n_train", "lr"]
    summary = df.groupby(keys + ["mode"], observed=True).agg(
        seeds=("seed", "nunique"), diverged=("status", lambda s: (s == "diverged").sum()),
        test_acc=("test_acc", "mean"), sd=("test_acc", "std"), acc_fp32_eval=("test_acc_eval_fp32", "mean"),
        ms_per_step=("ms_per_step", "mean"), peak_gb=("peak_gb", "mean"), unchanged=("unchanged", "mean")).reset_index()
    summary.to_csv(folder / "summary.csv", index=False)
    print(note + "\n" + summary.assign(lr=summary.lr.map("{:g}".format)).round(4).to_string(index=False))

    print("\nDifference from fp32, paired by seed (accuracy points):")
    ok = df[df.status == "ok"]
    for key, g in ok.groupby(keys):
        t = g.pivot(index="seed", columns="mode", values="test_acc")
        for m in [c for c in t.columns if c != "fp32" and "fp32" in t.columns]:
            d = 100 * (t[m] - t["fp32"]).dropna()
            if len(d) > 1:
                half = stats.t.ppf(0.975, len(d) - 1) * d.std() / len(d) ** 0.5
                print(f"  n={key[0]} lr={key[1]:g} {m:12s} {d.mean():+.2f}  95% CI [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]  ({len(d)} seeds)")
            elif len(d):
                print(f"  n={key[0]} lr={key[1]:g} {m:12s} {d.mean():+.2f}  (1 seed, no interval)")

    # figures use the first (n_train, lr) setting
    n, lr = df[keys].drop_duplicates().sort_values(keys).iloc[0]
    sub = [r for r in runs if r["n_train"] == n and r["lr"] == lr]
    modes = [m for m in MODES if any(r["mode"] == m for r in sub)]
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(modes) + 1.5), layout="constrained")
    for y, m in enumerate(modes):
        rs = [r for r in sub if r["mode"] == m]
        acc = [100 * r["test_acc"] for r in rs if r["status"] == "ok"]
        if acc:
            ax.plot([np.mean(acc)] * 2, [y - .28, y + .28], color=INK, lw=2, zorder=2)
            ax.plot(acc, [y] * len(acc), "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{np.mean(acc):.1f}", (max(acc), y), xytext=(9, 0), textcoords="offset points", va="center", color=MUTED)
        if len(acc) < len(rs):   # off the scale on purpose: chance accuracy would squash everything else
            ax.annotate(f"\u00d7 {len(rs) - len(acc)} of {len(rs)} diverged", (0, y), xycoords=("axes fraction", "data"),
                        xytext=(6, 0), textcoords="offset points", va="center", color=MUTED)
    ax.set_yticks(range(len(modes)), modes); ax.set_ylim(len(modes) - .4, -.6); ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.margins(x=.18)
    ax.set_xlabel("Test accuracy (%). Dot = one seed, bar = mean")
    ax.set_title(note + ("\n" if note else "") + "Test accuracy by precision", loc="left", fontsize=11)
    fig.savefig(folder / "accuracy.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    for m, c in (("fp32", BLUE), ("bf16-true", ORANGE), ("bf16-sr", AQUA)):
        rs = [r for r in sub if r["mode"] == m]
        if rs:
            s = pd.concat([pd.Series({e["step"]: 100 * e["unchanged"] for e in r["log"]}) for r in rs]).groupby(level=0).mean()
            ax.plot(s.index, s.values, color=c, lw=2, label=m)
    ax.set_ylim(0, 102); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0); ax.legend(frameon=False)
    ax.set_xlabel("Training step"); ax.set_ylabel("Weights left unchanged by a step (%)")
    ax.set_title(note + ("\n" if note else "") + "Weights left unchanged by each step", loc="left", fontsize=11)
    fig.savefig(folder / "lost_updates.png", dpi=200)
    print("\nwrote summary.csv, accuracy.png, lost_updates.png to", folder)


if __name__ == "__main__":
    main()
