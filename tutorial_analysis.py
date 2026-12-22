"""Tables and figures for the tutorial replication:  python tutorial_analysis.py [results/tutorial]

Writes figures/fig5_tutorial.{png,pdf}, figures/fig6_tutorial_epochs.{png,pdf} and figures/table_tutorial*.csv.
Differences are paired by seed; intervals are 95% t intervals. Test accuracy is the tutorial's: the first 9,996 test reviews.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from figures import INK, MUTED, GRID, save, holm

# Raschka (2023), README of mixed-precision-experiment: one run each, seed 123, A100 (test %, minutes, GB reserved)
TUTORIAL = {"fp32": (89.92, 21.75, 5.37), "fp16-mixed": (92.15, 7.25, 4.31), "bf16-mixed": (92.61, 7.45, 4.46),
            "fp16-naive": (50.08, 5.23, 2.87), "bf16-naive": (92.69, 5.22, 2.87), "fp64": (92.14, 24.59, 10.42),
            "fp32-tf32": (92.50, 8.11, 5.37)}
ORDER = ["fp32", "fp32-tf32", "fp64", "fp16-mixed", "bf16-mixed", "bf16-naive", "fp16-naive",
         "bf16-true", "bf16-sr", "bf16-master", "fp16-true"]
NAME = {"fp32": "float32", "fp32-tf32": "float32, TF32", "fp64": "float64", "fp16-mixed": "float16 mixed",
        "bf16-mixed": "bfloat16 mixed", "bf16-naive": "naive bfloat16", "fp16-naive": "naive float16",
        "bf16-true": "pure bfloat16", "bf16-sr": "+ stochastic rounding", "bf16-master": "+ float32 copy",
        "fp16-true": "pure float16"}
BLUE, ORANGE = "#257de0", "#f47230"
COLOR = {"fp32": BLUE, "fp16-mixed": "#6a4ce2", "bf16-mixed": "#ee7fac", "bf16-naive": "#008a17", "bf16-sr": "#00b894"}
OUT = Path("figures")


def load(folder):
    rows = []
    for p in sorted(Path(folder).glob("*.json")):
        r = json.loads(p.read_text())
        u = [e["share"] for e in r["unchanged"] if e["share"] is not None]
        rows.append({"mode": r["mode"], "seed": r["seed"], "status": r["status"], "test": 100 * r["test_acc_tutorial"],
                     "test_epoch": [100 * x for x in r["test_acc_epoch"]], "val_epoch": [100 * x for x in r["val_acc"]],
                     "train_epoch": [100 * x for x in r["train_acc"]], "minutes": r["train_min"], "ms": r["ms_per_step"],
                     "gb": r["peak_alloc_gb"], "unchanged": 100 * np.mean(u) if u and r["status"] == "ok" else np.nan,
                     "steps": r["steps"]})
    return pd.DataFrame(rows)


def paired(df, mode):
    t = df.pivot(index="seed", columns="mode", values="test")
    d = (t[mode] - t["fp32"]).dropna()
    if len(d) < 2:
        return dict(mode=mode, seeds=len(d), diff=d.mean() if len(d) else np.nan, low=np.nan, high=np.nan, p=np.nan, points=d.to_numpy())
    half = stats.t.ppf(.975, len(d) - 1) * d.std() / len(d) ** .5
    return dict(mode=mode, seeds=len(d), diff=d.mean(), low=d.mean() - half, high=d.mean() + half,
                p=stats.ttest_1samp(d, 0).pvalue, points=d.to_numpy())


def table(df):
    rows = []
    for m in [m for m in ORDER if m in set(df["mode"])]:
        g = df[df["mode"] == m]
        s123 = g[g.seed == 123]
        tut = TUTORIAL.get(m, (np.nan,) * 3)
        rows.append({"mode": m, "name": NAME[m], "tutorial_test": tut[0], "seed123_test": s123.test.mean() if len(s123) else np.nan,
                     "mean_test": g.test.mean(), "sd_test": g.test.std(), "min_test": g.test.min(), "max_test": g.test.max(),
                     "seeds": len(g), "diverged": int((g.status != "ok").sum()),
                     "tutorial_min": tut[1], "minutes": g.minutes.mean(), "ms_per_step": g.ms.mean(),
                     "tutorial_gb": tut[2], "peak_gb": g.gb.mean(), "unchanged_pct": g.unchanged.mean(),
                     **{k: v for k, v in paired(df, m).items() if k not in ("mode", "points")}})
    t = pd.DataFrame(rows)
    main = t["mode"].isin(["fp16-mixed", "bf16-mixed", "bf16-naive", "fp64", "fp32-tf32"]) & t.p.notna()
    t.loc[main, "p_holm"] = holm(t.loc[main, "p"].to_numpy())
    return t


def fig_replication(df, t):
    modes = [m for m in ORDER if m in set(df["mode"]) and m != "fp16-naive"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, m in enumerate(modes):
        g = df[(df["mode"] == m) & (df.seed != 123)]
        a1.plot(np.full(len(g), i) + np.linspace(-.12, .12, len(g)), g.test, "o", color=BLUE, ms=5, alpha=.85, mec="white", mew=.6,
                label="our runs, other seeds" if i == 0 else None)
        g = df[(df["mode"] == m) & (df.seed == 123)]
        a1.plot(np.full(len(g), i), g.test, "D", color=ORANGE, ms=6, mec="white", mew=.6, label="our run, seed 123" if i == 0 else None)
        if m in TUTORIAL:
            a1.plot(i + .3, TUTORIAL[m][0], "*", color=INK, ms=10, label="tutorial (seed 123)" if i == 0 else None)
    a1.set_xticks(range(len(modes)), [NAME[m] for m in modes], rotation=35, ha="right")
    a1.set_ylabel("Test accuracy (%)"); a1.grid(axis="y", color=GRID, lw=.6)
    a1.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=8, handletextpad=.3)
    rs = [paired(df, m) for m in modes if m != "fp32"]
    for i, r in enumerate(rs):
        a2.vlines(i, r["low"], r["high"], color=BLUE, lw=2)
        a2.plot(i, r["diff"], "o", color=BLUE, ms=7, mec="white", mew=1, label="our mean, 95% CI" if i == 0 else None)
        a2.plot(np.full(len(r["points"]), i) + .22, r["points"], ".", color=MUTED, ms=4, label="single seeds" if i == 0 else None)
        if r["mode"] in TUTORIAL:
            a2.plot(i - .25, TUTORIAL[r["mode"]][0] - TUTORIAL["fp32"][0], "*", color=INK, ms=10, label="tutorial" if i == 0 else None)
    a2.axhline(0, color=MUTED, lw=.8)
    a2.set_xticks(range(len(rs)), [NAME[r["mode"]] for r in rs], rotation=35, ha="right")
    a2.set_ylabel("Difference from float32 (points)"); a2.grid(axis="y", color=GRID, lw=.6)
    a2.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=8, handletextpad=.3)
    fig.tight_layout(); save(fig, "fig5_tutorial")


def fig_epochs(df):
    modes = [m for m in ["fp32", "fp16-mixed", "bf16-mixed", "bf16-naive", "bf16-sr"] if m in set(df["mode"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, m in enumerate(modes):
        g = df[(df["mode"] == m) & (df.status == "ok")]
        test = np.array(g.test_epoch.tolist()); gap = np.array(g.train_epoch.tolist()) - np.array(g.val_epoch.tolist())
        e = np.arange(1, test.shape[1] + 1) + (k - (len(modes) - 1) / 2) * .04   # small offsets keep error bars apart
        for ax, v in ((a1, test), (a2, gap)):
            ax.errorbar(e, v.mean(0), yerr=v.std(0, ddof=1) if len(v) > 1 else None, color=COLOR[m], marker="o", ms=5, lw=2,
                        mec="white", mew=.8, capsize=0, elinewidth=1.2, label=NAME[m])
    a1.set_ylabel("Test accuracy (%)"); a2.set_ylabel("Train minus val. accuracy (points)")
    for ax in (a1, a2):
        ax.set_xlabel("Epoch"); ax.set_xticks([1, 2, 3]); ax.grid(axis="y", color=GRID, lw=.6)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=8, handletextpad=.3)
    fig.tight_layout(rect=(0, 0, 1, .9)); save(fig, "fig6_tutorial_epochs")


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "results/tutorial"
    df = load(folder)
    t = table(df)
    t.to_csv(OUT / "table_tutorial.csv", index=False, float_format="%.4g")
    ep = [{"mode": m, "epoch": e + 1, "test": np.mean([r[e] for r in g.test_epoch]), "test_sd": np.std([r[e] for r in g.test_epoch], ddof=1),
           "gap": np.mean([tr[e] - v[e] for tr, v in zip(g.train_epoch, g.val_epoch)])}
          for m, g in df[df.status == "ok"].groupby("mode") for e in range(min(map(len, g.test_epoch)))]
    pd.DataFrame(ep).to_csv(OUT / "table_tutorial_epochs.csv", index=False, float_format="%.4g")
    fig_replication(df, t); fig_epochs(df)
    pd.set_option("display.width", 250)
    print(t[["mode", "tutorial_test", "seed123_test", "mean_test", "sd_test", "min_test", "max_test", "seeds", "diverged",
             "diff", "low", "high", "p", "minutes", "tutorial_min", "peak_gb", "tutorial_gb", "unchanged_pct"]].round(2).to_string(index=False))
    d = df.pivot(index="seed", columns="mode", values="test")
    print("\nper-seed test accuracy (%):\n" + d.reindex(columns=[m for m in ORDER if m in d]).round(2).to_string())


if __name__ == "__main__":
    main()
