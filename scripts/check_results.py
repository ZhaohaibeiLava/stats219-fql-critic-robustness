"""Audit archived experiment arrays without training models."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(root, phase):
    phase_dir = root / "results" / phase
    manifest = json.loads((phase_dir / "config.json").read_text())
    conditions = manifest["conditions"]
    count = 0
    for seed in manifest["seeds"]:
        folder = phase_dir / f"seed_{seed}"
        assert (folder / "complete.json").is_file(), (phase, seed)
        weights = root / "checkpoints" / phase / f"seed_{seed}"
        with np.load(folder / "inputs.npz") as inputs:
            actions = inputs["candidates"]
            true = inputs["true_values"]
            expected = (3, manifest["training"]["groups"], manifest["n_max"])
            assert actions.shape == true.shape == inputs["z"].shape == expected
            assert np.isfinite(true).all() and np.max(np.abs(actions)) <= 2
            if phase == "supplement":
                original = root / "results" / "formal" / f"seed_{seed}" / "inputs.npz"
                with np.load(original) as main:
                    for name in ("candidates", "true_values", "z", "coefficients", "dist_action"):
                        np.testing.assert_array_equal(inputs[name], main[name])
        assert all((weights / name).stat().st_size for name in ("flow.pt", "distilled.pt"))
        for family, t, alpha, scale in conditions:
            name = f"{family}_{t:g}_a{alpha:g}_x{scale}"
            assert (weights / f"{name}.pt").stat().st_size
            with np.load(folder / f"{name}.npz") as condition:
                for key in condition.files:
                    assert np.isfinite(condition[key]).all(), (seed, name, key)
                assert np.max(np.abs(condition["actor"])) <= 2
                for n in (manifest["n_main"], manifest["n_max"]) if phase == "supplement" else (manifest["n_main"],):
                    idx = condition[f"winner_{n}"]
                    score = condition["estimated"][..., :n]
                    np.testing.assert_array_equal(idx, score.argmax(axis=-1))
                    oracle = true[..., :n].max(axis=-1)
                    winner = np.take_along_axis(true[..., :n], idx[..., None], axis=-1).squeeze(-1)
                    np.testing.assert_allclose(condition[f"rank_{n}"], oracle-winner, atol=1e-7)
                    if t == 0:
                        np.testing.assert_array_equal(score, true[..., :n])
                        np.testing.assert_array_equal(oracle, winner)
            count += 1
    print(f"Audited {phase}: {len(manifest['seeds'])} independent seeds and {count} condition archives.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("smoke", "pilot", "formal", "supplement"))
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    args = cli.parse_args()
    audit(args.output, args.phase)
