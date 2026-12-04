"""Render the two presentation figures from archived formal intervals."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
FORMAL_INTERVALS = ROOT / "outputs/results/formal/summary/intervals.csv"
FIGURES = ROOT / "Presentation_Materials/figures"


def main() -> None:
    with FORMAL_INTERVALS.open() as source:
        rows = [
            row for row in csv.DictReader(source)
            if float(row["alpha"]) == 1 and int(row["n"]) == 32
            and float(row["frequency_scale"]) == 1
        ]

    FIGURES.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#253746",
        "axes.labelcolor": "#253746",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B4C1C9",
        "xtick.color": "#465A67",
        "ytick.color": "#465A67",
        "pdf.fonttype": 42,
    })
    blue = "#005586"
    orange = "#A34D1A"
    for name, ylabel, metrics, limits in (
        ("true_return", "Mean true return",
         [("fql", "FQL", blue, "o"), ("ifql", "IFQL best-of-32", orange, "s")],
         (0.43, 1.03)),
        ("candidate_losses", "True return loss",
         [("coverage", "Coverage loss", blue, "o"), ("ranking", "Ranking loss", orange, "s")],
         (-0.025, 0.55)),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), sharey=True)
        for ax, (family, title, xlabel) in zip(axes, (
            ("local", "Local overestimation", r"Peak height $\delta$"),
            ("smooth", "Smooth error", r"Pointwise error SD $\sigma$"),
        )):
            ax.set(xlabel=xlabel, ylim=limits)
            ax.set_title(title, loc="left", weight="bold", pad=9)
            ax.grid(axis="y", color="#DFE7EB", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            for metric, label, color, marker in metrics:
                points = sorted(
                    (row for row in rows if row["family"] == family and row["metric"] == metric),
                    key=lambda row: float(row["strength"]),
                )
                x, y, low, high = (
                    [float(row[key]) for row in points]
                    for key in ("strength", "mean", "lower", "upper")
                )
                ax.fill_between(x, low, high, color=color, alpha=0.20, linewidth=0)
                ax.plot(x, y, color=color, marker=marker, linewidth=2,
                        markersize=4.8, label=label)
                if name == "true_return":
                    strength = {"local": 0.60, "smooth": 0.30}[family]
                    index = x.index(strength)
                    above = (family, metric) in {("local", "fql"), ("smooth", "ifql")}
                    ax.annotate(
                        f"{y[index]:.3f}",
                        xy=(strength, y[index]),
                        xytext=(13, 17 if above else -17),
                        textcoords="offset points",
                        va="center",
                        color=color,
                        fontsize=10,
                        fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.8,
                                        shrinkA=2, shrinkB=4),
                    )

        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   ncols=2, frameon=False, bbox_to_anchor=(0.53, 0.99))
        fig.text(0.11, 0.03, "Shading: pointwise 95% bootstrap intervals across 20 seeds",
                 fontsize=9, color="#465A67")
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.23, top=0.77, wspace=0.17)
        for extension in ("pdf", "png"):
            fig.savefig(FIGURES / f"{name}_slides.{extension}", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    main()
