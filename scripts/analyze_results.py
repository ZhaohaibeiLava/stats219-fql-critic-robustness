"""Generate tables and report figures from completed on-disk seeds."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.critic import make_critic
from src.environment import BAD_CENTERS, GOOD_CENTERS, q_star
from src.evaluation import bootstrap, mode_mass

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
LABELS = {"local": "Local overestimation", "smooth": "Smooth random error"}
AXES = {"local": "Peak height δ", "smooth": "Pointwise error SD σ"}
METRICS = ("fql", "ifql", "oracle", "bc", "distilled", "coverage", "ranking",
           "fql_gap", "ifql_gap", "hit_candidate", "hit_group", "displacement",
           "grad_error", "grad_agreement", "grad_valid", "toward_peak", "aligned_with_gradient_error")


def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def csv_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_rows(root, manifest):
    rows = {}
    for seed in manifest["seeds"]:
        payload = json.loads((root / f"seed_{seed}" / "complete.json").read_text())
        by_condition = defaultdict(list)
        for row in payload["rows"]:
            condition = tuple(row[k] for k in ("family", "strength", "alpha", "frequency_scale"))
            by_condition[condition].append(row)
        if set(by_condition) != set(map(tuple, manifest["conditions"])):
            raise ValueError(f"Incomplete condition list for seed {seed}")
        seed_dir = root / f"seed_{seed}"
        with np.load(seed_dir / "local_0_a1_x1.npz") as zero:
            anchor = zero["actor"]
        for (family, t, alpha, scale), condition_rows in by_condition.items():
            name = f"{family}_{t:g}_a{alpha:g}_x{scale}"
            with np.load(seed_dir / f"{name}.npz") as diagnostics:
                displacement = diagnostics["displacement"]
                grad_difference = diagnostics["grad_score"] - diagnostics["grad_true"]
                actor = diagnostics["actor"]
            baseline = actor - displacement if alpha != manifest["alpha"] else anchor
            toward_peak = np.abs(actor-np.asarray(BAD_CENTERS)[:, None]) < np.abs(
                baseline-np.asarray(BAD_CENTERS)[:, None])
            aligned = (displacement * grad_difference) > 0
            for row in condition_rows:
                state = row["state"]
                row["toward_peak"] = float(toward_peak[state].mean())
                row["aligned_with_gradient_error"] = float(aligned[state].mean())
                key = (family, t, alpha, scale, row["n"])
                state_rows = rows.setdefault(key, {}).setdefault(seed, {})
                if state in state_rows or row["seed"] != seed:
                    raise ValueError("Duplicate state or incorrect seed")
                state_rows[state] = row
    if manifest["phase"] != "supplement":
        for key in list(rows):
            if key[:2] == ("local", 0):
                rows[("smooth", *key[1:])] = rows[key]
    return rows


def summarize(rows, manifest):
    seed_ids = manifest["seeds"]
    rng = np.random.default_rng(manifest["bootstrap_seed"])
    draws = rng.integers(len(seed_ids), size=(manifest["resamples"], len(seed_ids)))
    seed_rows, stats = [], []
    for key, by_seed in sorted(rows.items()):
        family, t, alpha, scale, n = key
        baseline = rows[(family, 0, alpha, scale, n)]
        identifiers = dict(family=family, strength=t, alpha=alpha, frequency_scale=scale, n=n)
        local = []
        for seed in seed_ids:
            if set(by_seed[seed]) != {0, 1, 2}:
                raise ValueError(f"Missing state for {key}, seed {seed}")
            lines = [by_seed[seed][state] for state in range(3)]
            values = {m: np.mean([line[m] for line in lines if line[m] is not None])
                      if any(line[m] is not None for line in lines) else np.nan for m in METRICS}
            for method in ("fql", "ifql"):
                values[f"drop_{method}"] = np.mean([r[method] for r in baseline[seed].values()]) - values[method]
            values["drop_difference"] = values["drop_ifql"] - values["drop_fql"]
            np.testing.assert_allclose(values["drop_ifql"], values["ranking"], atol=1e-7)
            local.append(values)
            seed_rows.append(dict(seed=seed, **identifiers, **values))
        for m in local[0]:
            values = np.array([line[m] for line in local])
            if np.isfinite(values).all():
                mean, (lo, hi) = bootstrap(values, draws)
            elif m == "grad_agreement":
                mean = np.nanmean(values) if np.isfinite(values).any() else np.nan
                lo = hi = np.nan
            else:
                raise ValueError(f"Nonfinite {m} at {key}")
            stats.append(dict(**identifiers, metric=m, mean=mean, lower=lo, upper=hi))
    return seed_rows, stats


def series(ax, rows, metric, label):
    chosen = sorted((r for r in rows if r["metric"] == metric), key=lambda r: r["strength"])
    if not chosen:
        return
    x, y, lo, hi = ([r[k] for r in chosen] for k in ("strength", "mean", "lower", "upper"))
    line, = ax.plot(x, y, "o-", label=label)
    ax.fill_between(x, lo, hi, color=line.get_color(), alpha=.17)


def result_figures(stats, directory, manifest):
    for name, metrics, ylabel in [
        ("true_return", [("fql", "FQL"), ("ifql", "IFQL"), ("oracle", "Candidate oracle"),
                         ("bc", "BC flow"), ("distilled", "Pure distillation")], "Mean true return"),
        ("return_drop", [("drop_fql", "FQL"), ("drop_ifql", "IFQL")], "True return decrease"),
        ("paired_difference", [("drop_difference", "IFQL − FQL")], "Difference in return decrease"),
        ("candidate_losses", [("coverage", "Coverage"), ("ranking", "Ranking")], "True return loss"),
        ("actor_displacement", [("displacement", "Absolute displacement")], "Mean absolute displacement"),
        ("gradient_diagnostics", [("grad_error", "Gradient error")], "Mean absolute gradient error"),
        ("gradient_direction", [("grad_agreement", "Agreement among eligible groups"),
                                ("grad_valid", "Eligible group fraction")], "Fraction"),
        ("actor_direction", [("toward_peak", "Moved toward suboptimal center"),
                             ("aligned_with_gradient_error", "Moved with gradient error")], "Group fraction"),
        ("critic_gap", [("fql_gap", "FQL"), ("ifql_gap", "IFQL")], "Mean score minus true return"),
        ("peak_coverage", [("hit_candidate", "Candidate fraction"), ("hit_group", "Group fraction")], "False peak hit rate"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
        for ax, family in zip(axes, LABELS):
            rows = [r for r in stats if r["family"] == family and r["alpha"] == manifest["alpha"]
                    and r["n"] == manifest["n_main"] and r["frequency_scale"] == 1]
            for metric, label in metrics:
                series(ax, rows, metric, label)
            if name in {"return_drop", "paired_difference"}:
                ax.axhline(0, color=".7", linewidth=1)
            ax.set(title=LABELS[family], xlabel=AXES[family])
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=8, frameon=False)
        save(fig, directory, name)
    if manifest["phase"] == "supplement":
        fig, axes = plt.subplots(3, 2, figsize=(9, 9), sharey="row", layout="constrained")
        for col, family in enumerate(LABELS):
            for row, (key, metric) in enumerate([
                ("alpha", "drop_fql"),
                ("n", "drop_ifql"),
                ("frequency_scale", "drop_difference"),
            ]):
                ax = axes[row, col]
                if key == "frequency_scale" and family == "local":
                    ax.set_axis_off()
                    continue
                baseline = {"alpha": manifest["alpha"], "n": manifest["n_main"], "frequency_scale": 1}
                eligible = [r for r in stats if r["family"] == family and
                            all(r[k] == v for k, v in baseline.items() if k != key)]
                labels = {"alpha": "α", "n": "N", "frequency_scale": "ℓ"}
                for value in sorted({r[key] for r in eligible}):
                    label_value = manifest["length"] / value if key == "frequency_scale" else value
                    series(ax, [r for r in eligible if r[key] == value], metric,
                           f"{labels[key]}={label_value:g}")
                ax.set(xlabel=AXES[family], title=f"{LABELS[family]} · {labels[key]}",
                       ylabel=["FQL decrease", "IFQL decrease", "IFQL − FQL decrease"][row])
                ax.legend(frameon=False)
                if key == "frequency_scale":
                    ax.tick_params(labelleft=True)
        save(fig, directory, "sensitivity")


def diagnostic_figures(root, directory, manifest):
    seed = manifest["seeds"][0]
    seed_dir = root / f"seed_{seed}"
    with np.load(seed_dir / "inputs.npz") as data:
        teacher = data["candidates"][..., 0]
        distilled = data["dist_action"]
        fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
        for key, label in [("flow_loss", "Flow matching"), ("distill_loss", "Pure distillation")]:
            history = data[key]
            samples = [history[i:i+100].mean() for i in range(0, len(history), 100)]
            ax.plot(np.arange(len(samples))*100+1, samples, label=label)
        ax.set(xlabel="Training step", ylabel="Mean squared error", title=f"Training traces · seed {seed}")
        ax.legend(frameon=False)
        save(fig, directory, "training_loss")
        grid = torch.linspace(-2, 2, 501)
        states = torch.arange(3)[:, None]
        truth = q_star(states, grid)
        guided_paths = [("local_0_a1_x1", "Zero perturbation"), ("local_0.6_a1_x1", "Local δ=0.6"),
                        ("smooth_0.3_a1_x1", "Smooth σ=0.30")]
        guided = []
        for key, label in guided_paths:
            path = seed_dir / f"{key}.npz"
            if path.exists():
                with np.load(path) as model_result:
                    guided.append((model_result["actor"], label))
        for name, distributions in [
            ("behavior", [(data["behavior"], "Offline behavior")]),
            ("flow_fidelity", [(data["behavior"], "Offline behavior"), (teacher, "BC flow")]),
            ("distillation", [(teacher, "BC flow"), (distilled, "Pure distillation")]),
            ("actor_distributions", [(distilled, "Pure distillation"), *guided]),
        ]:
            fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True, layout="constrained")
            for state, ax in enumerate(axes):
                for values, label in distributions:
                    ax.hist(values[state], bins=np.linspace(-2, 2, 41), density=True, histtype="step", label=label)
                ax.set(title=f"State {state+1}", xlabel="Action")
            axes[0].set_ylabel("Density")
            axes[-1].legend(fontsize=7, frameon=False)
            save(fig, directory, name)
        for family in ("truth", *LABELS):
            fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True, layout="constrained")
            for state, ax in enumerate(axes):
                ax.plot(grid, truth[state], label="True value")
                if family != "truth":
                    for strength in manifest[family][1:]:
                        score = make_critic(family, strength, data["coefficients"])
                        ax.plot(grid, score(state, grid), label=f"{strength:g}", linewidth=.9)
                ax.set(title=f"State {state+1}", xlabel="Action")
            axes[0].set_ylabel("Action value" if family == "truth" else "Critic score")
            axes[-1].legend(fontsize=7, frameon=False)
            save(fig, directory, f"critic_{family}")


def distribution_rows(root, manifest):
    for seed in manifest["seeds"]:
        data = root / f"seed_{seed}" / "inputs.npz"
        with np.load(data) as saved:
            teacher = saved["candidates"][..., 0]
            student = saved["dist_action"]
            mse = ((teacher-student)**2).mean(axis=1)
            for method, actions in [("behavior", saved["behavior"]), ("bc", teacher),
                                     ("distilled", student)]:
                for state, (good, bad) in enumerate(mode_mass(actions)):
                    yield dict(seed=seed, state=state, method=method, good_mass=good,
                               bad_mass=bad, paired_mse=mse[state] if method == "distilled" else "")


def gradient_regions(root, manifest):
    grouped = defaultdict(list)
    modes = np.array([GOOD_CENTERS, BAD_CENTERS])[:, :, None]
    for seed in manifest["seeds"]:
        directory = root / f"seed_{seed}"
        for family, strength, alpha, scale in manifest["conditions"]:
            path = directory / f"{family}_{strength:g}_a{alpha:g}_x{scale}.npz"
            with np.load(path) as condition:
                a_zero = condition["actor"] - condition["displacement"]
                errors = condition["grad_error"]
                close = np.abs(a_zero-modes) <= manifest["mode_radius"]
                for region, values in [("all", errors.ravel()), ("good", errors[close[0]]),
                                       ("suboptimal", errors[close[1]])]:
                    grouped[(family, strength, alpha, scale, region)].append(values)
    for (family, strength, alpha, scale, region), values in grouped.items():
        errors = np.concatenate(values)
        if errors.size:
            yield dict(family=family, strength=strength, alpha=alpha, frequency_scale=scale,
                       region=region, group_count=errors.size, mean=errors.mean(),
                       median=np.median(errors))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("smoke", "pilot", "formal", "supplement"))
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    args = cli.parse_args()
    root = args.output / "results" / args.phase
    figures = args.output / "figures" / args.phase
    figures.mkdir(parents=True, exist_ok=True)
    summary = root / "summary"
    summary.mkdir(exist_ok=True)
    manifest = json.loads((root / "config.json").read_text())
    seed_rows, stats = summarize(load_rows(root, manifest), manifest)
    csv_rows(summary / "per_seed.csv", seed_rows)
    csv_rows(summary / "intervals.csv", stats)
    csv_rows(summary / "mode_mass.csv", list(distribution_rows(root, manifest)))
    csv_rows(summary / "gradient_regions.csv", list(gradient_regions(root, manifest)))
    result_figures(stats, figures, manifest)
    diagnostic_figures(root, figures, manifest)
    print(f"Analyzed {len(manifest['seeds'])} {args.phase} seeds")


if __name__ == "__main__":
    main()
