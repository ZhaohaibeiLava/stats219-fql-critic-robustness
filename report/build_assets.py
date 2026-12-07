"""Audit committed summaries and build report figures/tables without training.

Run from the repository root: python report/build_assets.py
Requires NumPy and Matplotlib only. Does not import or modify experiment code.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
GEN = HERE / "generated"
for directory in (FIG, GEN):
    directory.mkdir(exist_ok=True)


def key(row):
    return (row["family"], float(row["strength"]), float(row["alpha"]),
            float(row["frequency_scale"]), int(row["n"]))


def read(run, name):
    path = ROOT / "outputs" / "results" / run / "summary" / name
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(run):
    rows = read(run, "per_seed.csv")
    stats = read(run, "intervals.csv")
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    draws = np.random.default_rng(2026).integers(20, size=(10000, 20))
    stat_map = {}
    for row in stats:
        k = key(row)
        members = sorted(groups[k], key=lambda x: int(x["seed"]))
        assert [int(x["seed"]) for x in members] == list(range(1001, 1021))
        values = np.array([float(x[row["metric"]]) for x in members])
        estimates = values[draws].mean(axis=1)
        actual = [values.mean(), *np.quantile(estimates, [.025, .975])]
        expected = [float(row[x]) for x in ("mean", "lower", "upper")]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
        assert (k, row["metric"]) not in stat_map
        stat_map[(k, row["metric"])] = tuple(expected)
    seed_map = {(key(row), int(row["seed"])): row for row in rows}
    assert len(seed_map) == len(rows)
    for row in rows:
        k = key(row)
        baseline = seed_map[((k[0], 0., *k[2:]), int(row["seed"]))]
        for method in ("fql", "ifql"):
            np.testing.assert_allclose(
                float(baseline[method]) - float(row[method]),
                float(row["drop_" + method]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(float(row["drop_difference"]),
            float(row["drop_ifql"]) - float(row["drop_fql"]), atol=1e-12)
        np.testing.assert_allclose(float(row["oracle"]) - float(row["ifql"]),
                                   float(row["ranking"]), rtol=0, atol=1e-7)
        np.testing.assert_allclose(float(row["drop_ifql"]),
                                   float(row["ranking"]), rtol=0, atol=1e-7)
        np.testing.assert_allclose(float(row["coverage"]),
                                   float(baseline["coverage"]), rtol=0, atol=1e-12)
    return stat_map, len(rows), len(stats)


formal, nf, nsf = audit("formal")
supplement, nsp, nss = audit("supplement")


def stat(family, strength, metric, *, alpha=1, frequency=1, n=32, extra=False):
    source = supplement if extra else formal
    return source[((family, strength, alpha, frequency, n), metric)]


macros = {}
for name, family, strength, metric in [
    ("CleanFQL", "local", 0, "fql"),
    ("CleanIFQL", "local", 0, "ifql"),
    ("LocalFQL", "local", .6, "fql"),
    ("LocalIFQL", "local", .6, "ifql"),
    ("LocalDropFQL", "local", .6, "drop_fql"),
    ("LocalDropIFQL", "local", .6, "drop_ifql"),
    ("LocalDifference", "local", .6, "drop_difference"),
    ("SmoothFQL", "smooth", .3, "fql"),
    ("SmoothIFQL", "smooth", .3, "ifql"),
    ("SmoothDropFQL", "smooth", .3, "drop_fql"),
    ("SmoothDropIFQL", "smooth", .3, "drop_ifql"),
    ("SmoothDifference", "smooth", .3, "drop_difference"),
    ("Coverage", "local", 0, "coverage"),
]:
    macros[name] = f"{stat(family, strength, metric)[0]:.4f}"
for name, family, strength in [("LocalInterval", "local", .6),
                               ("SmoothInterval", "smooth", .3)]:
    _, lo, hi = stat(family, strength, "drop_difference")
    macros[name] = f"$[{lo:.4f},{hi:.4f}]$"
(GEN / "macros.tex").write_text("% Generated from audited seed summaries.\n" +
    "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()))

table = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Condition & $J_{\mathrm{FQL}}$ & $J_{\mathrm{IFQL}}$ & $D$ & 95\% interval \\",
         r"\midrule"]
conditions = [("local", 0), ("local", .4), ("local", .5), ("local", .6),
              ("smooth", .1), ("smooth", .3), ("smooth", .6)]
for family, strength in conditions:
    label = "Clean" if strength == 0 else (
        f"Local $\\delta={strength:g}$" if family == "local" else f"Smooth $\\sigma={strength:g}$")
    a = stat(family, strength, "fql")[0]
    b = stat(family, strength, "ifql")[0]
    d, lo, hi = stat(family, strength, "drop_difference")
    table.append(f"{label} & {a:.4f} & {b:.4f} & ${d:.4f}$ & $[{lo:.4f},{hi:.4f}]$ " + r"\\")
table.extend([r"\bottomrule", r"\end{tabular}"])
(GEN / "main_table.tex").write_text("\n".join(table) + "\n")

table = [r"\begin{tabular}{rrrr}", r"\toprule",
         r"$\alpha$ & Clean $J_{\mathrm{FQL}}$ & $L_{\mathrm{FQL}}(\delta=0.6)$ & $L_{\mathrm{FQL}}(\sigma=0.3)$ \\",
         r"\midrule"]
for alpha in [.3, 1, 3]:
    v = [stat(f, t, m, alpha=alpha, extra=True)[0] for f,t,m in
         [("local", 0, "fql"), ("local", .6, "drop_fql"), ("smooth", .3, "drop_fql")]]
    table.append(f"{alpha:g} & {v[0]:.4f} & ${v[1]:.4f}$ & {v[2]:.4f} " + r"\\")
table.extend([r"\bottomrule", r"\end{tabular}"])
(GEN / "alpha_table.tex").write_text("\n".join(table) + "\n")

plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5,
    "axes.titlesize": 9, "legend.fontsize": 8, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#607486", "grid.alpha": .15,
    "font.family": "DejaVu Sans"})
COLORS = ["#075781", "#B08524"]
for filename, metrics, ylabel in [
    ("returns", [("fql", "FQL-style actor"), ("ifql", "IFQL-style selection")], "True return"),
    ("candidate_losses", [("coverage", "Coverage loss"), ("ranking", "Ranking loss")], "True-return loss"),
]:
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95), sharey=True,
                             layout="constrained")
    for ax, family in zip(axes, ["local", "smooth"]):
        strengths = sorted({k[0][1] for k in formal if k[0][0] == family})
        for color, (metric, label) in zip(COLORS, metrics):
            values = np.array([stat(family, t, metric) for t in strengths])
            ax.plot(strengths, values[:,0], "o-", lw=1.3, ms=3, color=color, label=label)
            ax.fill_between(strengths, values[:,1], values[:,2], color=color, alpha=.14, linewidth=0)
        ax.set_title("Local overestimation" if family == "local" else "Smooth random error")
        ax.set_xlabel(r"Peak height $\delta$" if family == "local" else r"Error SD $\sigma$")
        ax.grid(axis="y")
        if filename == "returns":
            ax.set_ylim(.44, 1.04)
        else:
            ax.set_ylim(-.025, .54)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(loc="best", frameon=False)
    fig.savefig(FIG / f"{filename}.pdf", bbox_inches="tight", pad_inches=.015)
    fig.savefig(FIG / f"{filename}.png", dpi=200, bbox_inches="tight", pad_inches=.015)
    plt.close(fig)

sources = []
for run in ["formal", "supplement"]:
    for fname in ["per_seed.csv", "intervals.csv"]:
        path = ROOT / "outputs/results" / run / "summary" / fname
        sources.append({"path": str(path.relative_to(ROOT)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
provenance = {
    "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "formal_seed_rows": nf, "formal_intervals": nsf,
    "supplement_seed_rows": nsp, "supplement_intervals": nss,
    "checks": ["complete seeds 1001 to 1020 for each condition",
               "all summary means and paired percentile intervals recomputed",
               "own-baseline drops and paired differences verified",
               "candidate ranking and fixed coverage identities verified"],
    "scope": "Committed seed summaries only. No model training or raw-array reproduction.",
    "sources": sources,
}
(GEN / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
print(f"PASS: {nf+nsp} seed rows, {nsf+nss} means/intervals, paired identities; figures and tables built.")
