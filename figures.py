"""Report figures and statistics for the full experiment:  python figures.py

Reads results/full (and results/pilot for repeatability); writes figures/*.png, *.pdf and *.csv.
Differences are paired by seed; intervals are 95% t intervals.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"fp32": "#257de0", "bf16-true": "#f47230", "bf16-sr": "#00b894", "bf16-master": "#f2a600",
         "fp16-mixed": "#6a4ce2", "bf16-mixed": "#ee7fac"}
MARK = {"fp32": "o", "bf16-true": "s", "bf16-sr": "^", "bf16-master": "D", "fp16-mixed": "o", "bf16-mixed": "s"}
NAME = {"fp32": "float32", "fp16-mixed": "float16 mixed", "bf16-mixed": "bfloat16 mixed", "bf16-true": "pure bfloat16",
        "bf16-sr": "pure bfloat16 + stochastic rounding", "bf16-master": "pure bfloat16 + float32 copy"}
ARTICLE = 92.15 - 89.92   # float16 mixed minus float32 in Raschka (2023)
LR, N = 5e-5, 10000
OUT = Path("figures")
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def load(folder):
    rows = []
    for p in sorted(Path(folder).glob("*.json")):
        r = json.loads(p.read_text())
        u = [e["unchanged"] for e in r["log"] if e["unchanged"] is not None]
        rows.append({"mode": r["mode"], "seed": r["seed"], "lr": r["lr"], "n": r["n_train"], "status": r["status"],
                     "test": 100 * r["test_acc"], "val": 100 * r["val_acc"][-1], "unchanged": 100 * np.mean(u) if r["status"] == "ok" else np.nan,
                     "end_loss": np.mean([e["loss"] for e in r["log"]][-8:]), "ms": r["ms_per_step"], "gb": r["peak_gb"]})
    return pd.DataFrame(rows)


def paired(df, mode, lr=LR, n=N):
    t = df[(df.lr == lr) & (df.n == n)].pivot(index="seed", columns="mode", values="test")
    d = (t[mode] - t["fp32"]).dropna()
    half = stats.t.ppf(.975, len(d) - 1) * d.std() / len(d) ** .5
    return {"mode": mode, "lr": lr, "n_train": n, "seeds": len(d), "diff": d.mean(), "low": d.mean() - half,
            "high": d.mean() + half, "p": stats.ttest_1samp(d, 0).pvalue, "points": d.to_numpy()}


def holm(p):
    order, out, run = np.argsort(p), np.empty(len(p)), 0
    for rank, i in enumerate(order):
        run = max(run, min(1, p[i] * (len(p) - rank))); out[i] = run
    return out


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def fig_main(rows):
    fig, ax = plt.subplots(figsize=(6.5, 2.9), layout="constrained")
    rng = np.random.default_rng(0)
    for y, r in enumerate(rows):
        c = COLOR[r["mode"]]
        ax.plot(r["points"], y + rng.uniform(-.13, .13, r["seeds"]) , "o", color=c, alpha=.35, ms=4, mew=0)
        ax.plot([r["low"], r["high"]], [y, y], color=INK, lw=2, solid_capstyle="round")
        ax.plot(r["diff"], y, "o", color=c, ms=8, mec=INK, mew=1.2, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(ARTICLE, color=INK, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"tutorial's gain\n(+{ARTICLE:.1f}, float16 mixed)", (ARTICLE, -.45), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(rows)), [NAME[r["mode"]] for r in rows], color=INK)
    ax.set_ylim(len(rows) - .5, -.8); ax.set_xlim(-2.7, 3.5); ax.tick_params(length=0); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True)
    ax.set_xlabel("Test accuracy minus float32, same seed (points)")
    save(fig, "fig1_main_comparison")


def fig_lr(df):
    d = df[(df.n == N) & (df.seed < 5)]   # the same five seeds at every learning rate
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")
    for m in ("fp32", "bf16-master", "bf16-sr", "bf16-true"):
        g = d[d["mode"] == m].groupby("lr")
        for ax, col in zip(axes, ("test", "unchanged")):
            mean, sd = g[col].mean(), g[col].std()
            ax.errorbar(mean.index, mean, yerr=sd if col == "test" else None, color=COLOR[m], marker=MARK[m], ms=6, lw=2, mec="white", mew=.8, label=NAME[m], capsize=0, elinewidth=1.2)
    lrs = sorted(d.lr.unique())
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks(lrs, [f"{x:.0e}".replace("e-0", "e-") for x in lrs]); ax.minorticks_off()
        ax.tick_params(length=0); ax.grid(axis="y", color=GRID, lw=.7); ax.set_xlabel("Learning rate")
    axes[0].axhline(50, color=MUTED, lw=1, ls=(0, (4, 3))); axes[0].annotate("chance", (lrs[-1], 50), xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED, fontsize=8)
    axes[0].set_ylabel("Test accuracy (%)"); axes[0].set_ylim(45, 93)
    axes[1].set_ylabel("Weights unchanged per step (%)"); axes[1].set_ylim(-3, 104)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=2, labelcolor=INK)
    save(fig, "fig2_learning_rate")


def fig_size(rows):
    fig, ax = plt.subplots(figsize=(6.5, 2.7), layout="constrained")
    sizes = sorted({r["n_train"] for r in rows})
    for k, m in enumerate(("fp16-mixed", "bf16-mixed")):
        rs = [r for r in rows if r["mode"] == m]
        x = [sizes.index(r["n_train"]) + (k - .5) * .16 for r in rs]
        ax.vlines(x, [r["low"] for r in rs], [r["high"] for r in rs], color=COLOR[m], lw=2)
        ax.plot(x, [r["diff"] for r in rs], MARK[m], color=COLOR[m], ms=8, mec="white", mew=1, label=NAME[m])
        for xi, r in zip(x, rs):
            ax.annotate(f"{r['diff']:+.1f}", (xi, r["diff"]), xytext=(-8 if k == 0 else 8, 0), textcoords="offset points", ha="right" if k == 0 else "left", va="center", fontsize=8, color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    seeds = {r["n_train"]: r["seeds"] for r in rows}
    ax.set_xticks(range(len(sizes)), [f"{n:,}\n({seeds[n]} seeds)" for n in sizes]); ax.set_xlim(-.5, len(sizes) - .5)
    ax.tick_params(length=0); ax.grid(axis="y", color=GRID, lw=.7); fig.legend(loc="outside upper center", ncols=2, labelcolor=INK)
    ax.set_xlabel("Training reviews"); ax.set_ylabel("Accuracy minus float32 (points)")
    save(fig, "fig3_training_size")


def fig_curves():
    runs = [json.loads(p.read_text()) for p in Path("results/full").glob("*.json")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), layout="constrained", sharey=True)
    for ax, lr in zip(axes, (5e-6, LR)):
        for m in ("fp32", "bf16-sr", "bf16-true"):
            t = pd.DataFrame({r["seed"]: {e["step"]: e["loss"] for e in r["log"]} for r in runs
                              if r["mode"] == m and r["lr"] == lr and r["n_train"] == N and r["seed"] < 5}).sort_index()
            t = t.rolling(4, min_periods=1).mean()
            ax.fill_between(t.index, t.mean(axis=1) - t.std(axis=1), t.mean(axis=1) + t.std(axis=1), color=COLOR[m], alpha=.15, lw=0)
            ax.plot(t.index, t.mean(axis=1), color=COLOR[m], lw=1.8, label=NAME[m])
        ax.axvline(N // 16, color=MUTED, lw=.8, ls=(0, (2, 3)))
        ax.set_title(f"Learning rate {lr:.0e}".replace("e-0", "e-"), fontsize=9, loc="left")
        ax.set_xlabel("Training step"); ax.tick_params(length=0); ax.grid(axis="y", color=GRID, lw=.7); ax.set_ylim(0, .75)
    axes[0].set_ylabel("Training loss")
    axes[0].annotate("epoch 2", (N // 16, .02), xytext=(4, 0), textcoords="offset points", fontsize=8, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3, labelcolor=INK)
    save(fig, "fig4_learning_curves")


def main():
    OUT.mkdir(exist_ok=True)
    df, pilot = load("results/full"), load("results/pilot")
    main_rows = [paired(df, m) for m in ("fp16-mixed", "bf16-mixed", "bf16-true", "bf16-sr", "bf16-master")]
    for r, q in zip(main_rows, holm(np.array([r["p"] for r in main_rows]))):
        r["p_holm"] = q
    size_rows = [paired(df, m, n=n) for n in sorted(df.n.unique()) for m in ("fp16-mixed", "bf16-mixed")]
    lr_rows = [paired(df, m, lr=lr) for lr in sorted(df.lr.unique()) if lr != LR for m in ("bf16-true", "bf16-sr", "bf16-master")]
    fail_rows = [paired(df, m) for m in ("bf16-naive", "fp16-true")]
    fig_main(main_rows); fig_lr(df); fig_size(size_rows); fig_curves()
    show = lambda rows, name: (pd.DataFrame(rows).drop(columns="points").to_csv(OUT / f"{name}.csv", index=False),
                               print(f"\n{name}\n" + pd.DataFrame(rows).drop(columns="points").to_string(index=False, float_format="%.3g")))
    show(main_rows, "table_main"); show(lr_rows, "table_learning_rate"); show(size_rows, "table_training_size"); show(fail_rows, "table_failure_cases")

    s = df[(df.n == N) & (df.lr == LR) & (df.status == "ok")].groupby("mode")[["test", "end_loss", "ms", "gb", "unchanged"]].mean()
    s["speedup"] = s.ms["fp32"] / s.ms
    s.round(3).to_csv(OUT / "table_cost.csv"); print("\ntable_cost\n" + s.round(3).to_string())

    # give each mode its own learning rate, chosen on validation accuracy, and compare on test
    d = df[(df.n == N) & (df.seed < 5)]
    pick = {m: d[d["mode"] == m].groupby("lr").val.mean().idxmax() for m in ("fp32", "bf16-true", "bf16-sr", "bf16-master")}
    acc = {m: d[(d["mode"] == m) & (d.lr == lr)].set_index("seed").test for m, lr in pick.items()}
    print("\nlearning rate chosen on validation:")
    for m, lr in pick.items():
        x = acc[m] - acc["fp32"]; half = stats.t.ppf(.975, 4) * x.std() / 5 ** .5
        print(f"  {m:12s} lr {lr:g}  test {acc[m].mean():.2f}  vs fp32 {x.mean():+.2f} [{x.mean() - half:+.2f}, {x.mean() + half:+.2f}]")
    j = df[(df.status == "ok")].merge(pilot, on=["mode", "seed", "lr", "n"], suffixes=("", "_repeat"))
    gap = (j.test - j.test_repeat).abs()
    print(f"\nsame seed run twice ({len(gap)} pairs): median gap {gap.median():.2f}, largest {gap.max():.2f} points")


if __name__ == "__main__":
    main()
