"""Statistics, tables and figures from the saved runs.

    python experiments/analyze.py            # reads results/standard and results/shifted

Writes, for each suite present:

* ``results/<suite>/summary.csv``   best / mean / median / worst / std / time
* ``results/<suite>/wilcoxon.csv``  two-sided Wilcoxon rank-sum tests
* ``results/<suite>/ranks.csv``     Friedman average ranks (+ test p-value)
* ``results/RESULTS.md``            all of the above as Markdown tables
* ``figures/results/*.png``         convergence grids, heatmap, rank chart
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metaheuristics import BENCHMARKS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FUNCS = list(BENCHMARKS)

# Fixed categorical order (validated for colour-vision deficiency); line style is
# a second, colour-independent encoding.
STYLE = {
    "BWKA":        dict(color="#257de0", ls="-",  lw=2.0),
    "GWO":         dict(color="#f47230", ls="-",  lw=2.0),
    "ALO":         dict(color="#00b894", ls="-",  lw=2.0),
    "PSO":         dict(color="#f2a600", ls=":",  lw=2.0),
    "BWKA-PSO":    dict(color="#ee7fac", ls="-.", lw=2.0),
    "BWKA-vector": dict(color="#008a17", ls="--", lw=2.0),
}
PAPER_ALGS = ["BWKA", "GWO", "ALO"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
FLOOR = 1e-300  # log-scale floor for exact zeros

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 10.5, "legend.frameon": False, "savefig.dpi": 150,
    "savefig.bbox": "tight", "figure.facecolor": "white",
})


def fmt(x: float) -> str:
    if x == 0:
        return "0"
    return f"{x:.2e}"


def at_budget(runs: pd.DataFrame, curves: dict, budget: int) -> pd.DataFrame:
    """Best-so-far fitness of every run once ``budget`` function evaluations are spent.

    BWKA evaluates every kite twice per iteration, so after the same number of
    iterations it has used about twice the evaluations of GWO / ALO / PSO.
    Cutting every curve at a common NFE budget removes that advantage.
    """
    out = runs.copy()
    vals = []
    for _, r in runs.iterrows():
        key = f"{r.function}|{r.algorithm}"
        nfe = curves[key + "|nfe"]
        k = int(np.searchsorted(nfe, budget, side="right")) - 1
        vals.append(float(curves[key][int(r.run), max(k, 0)]))
    out["best"] = vals
    return out


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["function", "algorithm"])
    s = g["best"].agg(best="min", mean="mean", median="median", worst="max", std="std")
    s["time_s"] = g["time_s"].mean()
    s["nfe"] = g["nfe"].mean()
    s = s.reset_index()
    s["function"] = pd.Categorical(s["function"], FUNCS, ordered=True)
    return s.sort_values(["function", "algorithm"]).reset_index(drop=True)


def wilcoxon_table(runs: pd.DataFrame, ref: str, others: list[str], alpha=0.05) -> pd.DataFrame:
    """'+' : ref significantly better, '-' : significantly worse, '=' : no difference."""
    rows = []
    for f in FUNCS:
        a = runs[(runs.function == f) & (runs.algorithm == ref)]["best"].to_numpy()
        for o in others:
            b = runs[(runs.function == f) & (runs.algorithm == o)]["best"].to_numpy()
            if len(a) == 0 or len(b) == 0:
                continue
            if np.array_equal(np.sort(a), np.sort(b)):
                p = 1.0
            else:
                p = float(stats.ranksums(a, b).pvalue)
            verdict = "=" if p >= alpha else ("+" if np.median(a) < np.median(b) else "-")
            rows.append(dict(function=f, reference=ref, versus=o, p_value=p, verdict=verdict))
    return pd.DataFrame(rows)


def friedman(summary: pd.DataFrame, algs: list[str]):
    piv = summary.pivot(index="function", columns="algorithm", values="mean")[algs]
    ranks = piv.rank(axis=1, method="average")
    stat, p = stats.friedmanchisquare(*[piv[a].to_numpy() for a in algs])
    return ranks.mean().sort_values(), p, ranks


# --------------------------------------------------------------------------- figures

def convergence_grid(curves, algs, title, path):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10.2))
    for ax, f in zip(axes.flat, FUNCS):
        for a in algs:
            key = f"{f}|{a}"
            if key not in curves:
                continue
            c = np.maximum(curves[key], FLOOR)
            lc = np.log10(c)
            med = np.median(lc, axis=0)
            q1, q3 = np.percentile(lc, [25, 75], axis=0)
            x = np.arange(1, c.shape[1] + 1)
            st = STYLE[a]
            ax.plot(x, med, color=st["color"], ls=st["ls"], lw=st["lw"], label=a)
            ax.fill_between(x, q1, q3, color=st["color"], alpha=0.12, lw=0)
        b = BENCHMARKS[f]
        ax.set_title(f"{f}  {b.label}", loc="left", color=INK)
        ax.set_xlabel("Iteration", color=INK2)
        ax.set_ylabel("log$_{10}$ best fitness", color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), fontsize=10.5,
               handlelength=3)
    fig.suptitle(title, y=1.035, fontsize=13, fontweight="bold", color=INK)
    fig.text(0.5, -0.01, "Median of 30 independent runs (line) and inter-quartile range (band). "
             "D = 30, 30 agents, 500 iterations. Exact zeros are drawn at 1e-300.",
             ha="center", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def heatmap_pair(sum_std, sum_shf, algs, path):
    vals = []
    for s in (sum_std, sum_shf):
        piv = s.pivot(index="algorithm", columns="function", values="median").reindex(index=algs, columns=FUNCS)
        vals.append(np.log10(np.maximum(piv.to_numpy(dtype=float), FLOOR)))
    # colour saturates below 1e-20 so that differences between "bad" and
    # "mediocre" stay visible; the printed numbers carry the exact value
    vmin, vmax = -20.0, max(np.nanmax(v) for v in vals)
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.62 * len(algs) + 2.0), sharey=True)
    for ax, v, ttl in zip(axes, vals, ["Optimum at the origin (paper protocol)",
                                       "Optimum shifted away from the origin"]):
        im = ax.imshow(np.clip(v, vmin, vmax), cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(FUNCS)), FUNCS)
        ax.set_yticks(range(len(algs)), algs)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(FUNCS)), minor=True)
        ax.set_yticks(np.arange(-.5, len(algs)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(ttl, loc="left", color=INK)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                frac = (min(max(v[i, j], vmin), vmax) - vmin) / (vmax - vmin + 1e-12)
                txt = "−∞" if v[i, j] <= -299 else f"{v[i, j]:.0f}".replace("-0", "0").replace("-", "−")
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                        color="white" if frac > 0.55 else INK)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("log$_{10}$ median final fitness (lower is better;\ncolour saturates below −20, −∞ = exactly 0)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Final accuracy per function: what happens when the optimum is not at the origin",
                 x=0.02, ha="left", y=1.02, fontsize=13, fontweight="bold", color=INK)
    fig.savefig(path)
    plt.close(fig)


def rank_chart(rank_std, rank_shf, algs, path):
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    y = np.arange(len(algs))
    h = 0.36
    r1 = [rank_std[a] for a in algs]
    r2 = [rank_shf[a] for a in algs]
    ax.barh(y - h / 2 - 0.01, r1, h, color="#257de0", label="Optimum at origin")
    ax.barh(y + h / 2 + 0.01, r2, h, color="#84b9f3", label="Shifted optimum", hatch="////",
            edgecolor="white", linewidth=0)
    for yy, v in zip(y - h / 2, r1):
        ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    for yy, v in zip(y + h / 2, r2):
        ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, algs)
    ax.invert_yaxis()
    ax.set_xlabel("Friedman average rank over F1-F12 (1 = best)", color=INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, len(algs) + 0.6)
    ax.legend(loc="lower right")
    ax.set_title("Overall ranking", loc="left", color=INK)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- markdown

def md_summary(summary: pd.DataFrame, algs: list[str]) -> str:
    head = "| Function | " + " | ".join(algs) + " |\n|---|" + "---|" * len(algs) + "\n"
    lines = []
    for f in FUNCS:
        sub = summary[summary.function == f].set_index("algorithm")
        means = {a: sub.loc[a, "mean"] for a in algs if a in sub.index}
        best = min(means.values())
        cells = []
        for a in algs:
            if a not in sub.index:
                cells.append("-")
                continue
            m, s = sub.loc[a, "mean"], sub.loc[a, "std"]
            c = f"{fmt(m)} ± {fmt(s)}"
            cells.append(f"**{c}**" if m == best else c)
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def md_wilcoxon(w: pd.DataFrame) -> str:
    if w.empty:
        return ""
    others = list(dict.fromkeys(w.versus))
    head = "| vs | + (better) | = (no sig. diff.) | − (worse) |\n|---|---|---|---|\n"
    lines = []
    for o in others:
        sub = w[w.versus == o]
        lines.append(f"| {o} | {(sub.verdict == '+').sum()} | {(sub.verdict == '=').sum()} | "
                     f"{(sub.verdict == '-').sum()} |")
    return head + "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures", "results"))
    args = ap.parse_args(argv)
    os.makedirs(args.figures, exist_ok=True)

    md = ["# Results\n",
          "Generated by `python experiments/analyze.py` from the raw runs in this folder. "
          "Settings: D = 30, 30 search agents, 500 iterations, 30 independent runs per "
          "(function, algorithm), common random numbers across algorithms. Values are the "
          "final best fitness (error to the known optimum, which is 0). Bold = lowest mean.\n"]
    summaries, ranks = {}, {}
    for suite in ("standard", "shifted"):
        d = os.path.join(args.results, suite)
        if not os.path.exists(os.path.join(d, "runs.csv")):
            continue
        runs = pd.read_csv(os.path.join(d, "runs.csv"))
        algs = [a for a in STYLE if a in set(runs.algorithm)]
        s = summarise(runs)
        s.to_csv(os.path.join(d, "summary.csv"), index=False, float_format="%.6e")
        summaries[suite] = s

        w = pd.concat([wilcoxon_table(runs, "BWKA", [a for a in ["GWO", "ALO", "PSO"] if a in algs]),
                       wilcoxon_table(runs, "BWKA-PSO", ["BWKA"] if "BWKA" in algs else [])])
        w.to_csv(os.path.join(d, "wilcoxon.csv"), index=False)

        main_algs = [a for a in ["BWKA", "GWO", "ALO", "PSO", "BWKA-PSO"] if a in algs]
        mr, p, _ = friedman(s, main_algs)
        ranks[suite] = mr
        mr.rename("average_rank").to_frame().assign(friedman_p=p).to_csv(os.path.join(d, "ranks.csv"))

        curves = dict(np.load(os.path.join(d, "curves.npz")))
        budget = int(min(curves[f"{f}|{a}|nfe"][-1] for f in FUNCS for a in main_algs
                         if f"{f}|{a}|nfe" in curves))
        runs_b = at_budget(runs, curves, budget)
        s_b = summarise(runs_b)
        s_b.to_csv(os.path.join(d, "summary_equal_nfe.csv"), index=False, float_format="%.6e")
        w_b = wilcoxon_table(runs_b, "BWKA", [a for a in ["GWO", "ALO", "PSO"] if a in algs])
        w_b.to_csv(os.path.join(d, "wilcoxon_equal_nfe.csv"), index=False)
        mr_b, p_b, _ = friedman(s_b, main_algs)
        ranks[suite + "_nfe"] = mr_b
        label = "optimum at the origin" if suite == "standard" else "shifted optimum"
        convergence_grid(curves, PAPER_ALGS, f"BWKA vs GWO vs ALO - {label}",
                         os.path.join(args.figures, f"convergence_{suite}_paper.png"))
        convergence_grid(curves, main_algs + (["BWKA-vector"] if "BWKA-vector" in algs else []),
                         f"All algorithms incl. extensions - {label}",
                         os.path.join(args.figures, f"convergence_{suite}_all.png"))

        title = ("Standard suite (optimum at the origin, as in the paper)" if suite == "standard"
                 else "Shifted suite (optimum moved to a random point in the central 60 % of the box)")
        md += [f"\n## {title}\n", "\nMean ± standard deviation of the final best fitness:\n\n",
               md_summary(s, [a for a in STYLE if a in algs]),
               "\nWilcoxon rank-sum test (α = 0.05), counted over the 12 functions, "
               "from BWKA's point of view:\n\n",
               md_wilcoxon(w[w.reference == "BWKA"]),
               "\nBWKA-PSO hybrid vs plain BWKA:\n\n", md_wilcoxon(w[w.reference == "BWKA-PSO"]),
               f"\nFriedman average rank (1 = best; Friedman test p = {p:.2e} at 500 iterations, "
               f"p = {p_b:.2e} at equal NFE):\n\n",
               f"| Algorithm | Avg. rank, 500 iterations | Avg. rank, equal budget of {budget:,} NFE |\n|---|---|---|\n",
               "\n".join(f"| {a} | {r:.2f} | {mr_b[a]:.2f} |" for a, r in mr.items()) + "\n",
               f"\nEqual-budget check: every run cut at {budget:,} function evaluations "
               "(BWKA spends two evaluations per kite per iteration, the others one). "
               "Wilcoxon counts for BWKA at that budget:\n\n", md_wilcoxon(w_b)]

    if len(summaries) == 2:
        algs = [a for a in STYLE if a in set(summaries["standard"].algorithm)]
        heatmap_pair(summaries["standard"], summaries["shifted"], algs,
                     os.path.join(args.figures, "center_bias_heatmap.png"))
        main_algs = [a for a in ["BWKA", "GWO", "ALO", "PSO", "BWKA-PSO"] if a in algs]
        rank_chart(ranks["standard"], ranks["shifted"], main_algs,
                   os.path.join(args.figures, "friedman_ranks.png"))

    with open(os.path.join(args.results, "RESULTS.md"), "w") as fh:
        fh.write("".join(md))
    print("wrote", os.path.join(args.results, "RESULTS.md"))


if __name__ == "__main__":
    main()
