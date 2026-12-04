"""Generate and inspect the stage-one offline behavior dataset."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch

from config import MODE_RADIUS
from src.dataset import SAMPLES_PER_STATE, generate_behavior_data
from src.environment import (
    ACTION_HIGH,
    ACTION_LOW,
    BAD_CENTERS,
    GOOD_CENTERS,
    NUM_STATES,
    q_star,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("output/step1"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    states, actions = generate_behavior_data(args.seed)
    counts = np.bincount(states, minlength=NUM_STATES)
    np.testing.assert_array_equal(counts, np.full(NUM_STATES, SAMPLES_PER_STATE))
    if not np.all((ACTION_LOW <= actions) & (actions <= ACTION_HIGH)):
        raise ValueError("Behavior actions must lie in [-2, 2].")

    scores = q_star(torch.arange(2), torch.tensor(-0.9, dtype=torch.float64))
    torch.testing.assert_close(
        scores, torch.tensor([1.0, 0.5], dtype=torch.float64), atol=1e-10, rtol=0
    )
    print(f"Seed {args.seed}: {len(states)} rows")
    print(f"At a = -0.9: q*(s1, a) = {scores[0]:.6f}, q*(s2, a) = {scores[1]:.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / f"behavior_seed_{args.seed}.csv"
    with data_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("state", "action"))
        writer.writerows(zip(states.tolist(), actions.tolist()))

    figure, axes = plt.subplots(
        1, NUM_STATES, figsize=(11, 3.4), sharey=True, layout="constrained"
    )
    bins = np.linspace(ACTION_LOW, ACTION_HIGH, 81)
    window = MODE_RADIUS
    for state, axis in enumerate(axes):
        values = actions[states == state]
        good, bad = GOOD_CENTERS[state], BAD_CENTERS[state]
        good_mass = (np.abs(values - good) <= window).mean()
        bad_mass = (np.abs(values - bad) <= window).mean()
        print(
            f"s{state + 1} (ID {state}): n={counts[state]}, "
            f"range=[{values.min():.4f}, {values.max():.4f}], "
            f"mass within {window:.2f} of good/bad center={good_mass:.1%}/{bad_mass:.1%}"
        )
        axis.hist(values, bins=bins, color="#53759a")
        axis.axvline(good, color="#117557", linestyle="--", label="High-value center")
        axis.axvline(bad, color="#aa4725", linestyle="--", label="Suboptimal center")
        axis.set(title=f"State {state + 1}", xlabel="Action", xlim=(ACTION_LOW, ACTION_HIGH))
    axes[0].set_ylabel("Count")
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    plot_path = args.output_dir / f"behavior_seed_{args.seed}.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    print(data_path)
    print(plot_path)


if __name__ == "__main__":
    main()
