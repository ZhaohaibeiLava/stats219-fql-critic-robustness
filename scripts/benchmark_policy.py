"""Measure matched-size CPU policy inference from completed checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from src.bc_flow import VelocityField, sample_flow
from src.critic import make_critic
from src.fql import OneStepActor


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    root = Path("outputs")
    results = root / "results/formal"
    manifest = json.loads((results / "config.json").read_text())
    path = root / f"checkpoints/formal/seed_{args.seed}"
    hidden = manifest["training"]["hidden"]
    torch.set_num_threads(1)
    flow, actor = VelocityField(hidden), OneStepActor(hidden)
    flow.load_state_dict(torch.load(path / "flow.pt", map_location="cpu", weights_only=True))
    actor.load_state_dict(torch.load(path / "smooth_0.3_a1_x1.pt", map_location="cpu", weights_only=True))
    flow.eval()
    actor.eval()
    with np.load(results / f"seed_{args.seed}/inputs.npz") as saved:
        z = torch.from_numpy(saved["z"][:, :64])
        coefficients = saved["coefficients"]
    states = torch.arange(z.shape[0])[:, None]
    score = make_critic("smooth", .30, coefficients)

    def fql():
        noise = z[..., 0]
        return actor(states.expand_as(noise).flatten(), noise.flatten())

    def ifql(n):
        noise = z[..., :n]
        candidates = sample_flow(flow, states[..., None], noise, steps=manifest["training"]["euler"])
        index = score(states[..., None], candidates).argmax(dim=-1, keepdim=True)
        return candidates.gather(-1, index)

    report = {"seed": args.seed, "groups_per_batch": states.numel()*z.shape[1],
              "threads": 1, "repeats": 7}
    for name, policy in [("fql", fql), ("ifql_32", lambda: ifql(32)),
                         ("ifql_128", lambda: ifql(128))]:
        policy()
        times = []
        for _ in range(report["repeats"]):
            start = perf_counter()
            policy()
            times.append(perf_counter()-start)
        report[f"{name}_median_seconds"] = median(times)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
