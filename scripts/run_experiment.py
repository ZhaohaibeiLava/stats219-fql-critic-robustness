"""Run reproducible experiments one seed at a time."""
import argparse
from dataclasses import asdict, replace
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import config as cfg
from src.bc_flow import VelocityField, train_flow
from src.critic import draw_fourier_coefficients, make_critic
from src.dataset import generate_behavior_data
from src.environment import BAD_CENTERS, GOOD_CENTERS, NUM_STATES, q_star
from src.evaluation import actor_diagnostics, evaluate_actor, mode_mass
from src.fql import OneStepActor, teacher_batches, train_actor
from src.ifql import build_candidates, select_best


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def conditions(supplement):
    if not supplement:
        return [("local", t, cfg.ALPHA, 1) for t in cfg.LOCAL] + [
            ("smooth", t, cfg.ALPHA, 1) for t in cfg.SMOOTH if t]
    checks = [(family, t, alpha, 1) for alpha in (.3, 3.)
              for family, peak in cfg.REPRESENTATIVE.items() for t in (0, peak)]
    checks += [("smooth", t, cfg.ALPHA, 2) for t in (0, cfg.REPRESENTATIVE["smooth"])]
    checks += [(family, t, cfg.ALPHA, 1) for family, peak in cfg.REPRESENTATIVE.items()
               for t in (0, peak)]
    return list(dict.fromkeys(checks))


def run_seed(seed, training, results, checkpoints, supplement, *, verify_modes=False):
    results.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    streams = np.random.SeedSequence(seed).generate_state(8)
    rng = [torch.Generator().manual_seed(int(s)) for s in streams]
    data = generate_behavior_data(int(streams[0]))
    inputs = results / "inputs.npz"
    resumed = inputs.is_file() and all((checkpoints / name).is_file()
                                       for name in ("flow.pt", "distilled.pt"))
    if resumed:
        flow = VelocityField(training.hidden).eval().requires_grad_(False)
        distilled = OneStepActor(training.hidden).eval()
        flow.load_state_dict(torch.load(checkpoints / "flow.pt", weights_only=True))
        distilled.load_state_dict(torch.load(checkpoints / "distilled.pt", weights_only=True))
    else:
        torch.manual_seed(int(streams[1]))
        flow, flow_loss = train_flow(data, training, rng[2])
        torch.save(flow.state_dict(), checkpoints / "flow.pt")
        torch.manual_seed(int(streams[3]))
        actor = OneStepActor(training.hidden)
        distilled, distill_loss = train_actor(actor, teacher_batches(flow, training.distill_steps,
                                                                     training, rng[4]), training)
        torch.save(distilled.state_dict(), checkpoints / "distilled.pt")
    batches = teacher_batches(flow, training.guided_steps, training, rng[5])
    coeff = draw_fourier_coefficients(np.random.default_rng(int(streams[6])))
    z = torch.randn(NUM_STATES, training.groups, cfg.N_MAX, generator=rng[7])
    states = torch.arange(NUM_STATES)[:, None]
    setup_seconds = perf_counter() - start
    start = perf_counter()
    if resumed:
        with np.load(inputs) as cached:
            actions = torch.from_numpy(cached["candidates"])
            true_values = torch.from_numpy(cached["true_values"])
    else:
        actions, true_values = build_candidates(flow, z, training.euler)
    candidate_seconds = perf_counter() - start
    teacher = actions[..., 0]
    dist_action, dist_value = evaluate_actor(distilled, states, z[..., 0])
    behavior = data[1].reshape(NUM_STATES, -1)
    quality = dict(flow_mode_error=float(np.abs(mode_mass(teacher)-mode_mass(behavior)).max()),
                   distill_mode_error=float(np.abs(mode_mass(dist_action)-mode_mass(teacher)).max()),
                   distill_mse=(dist_action-teacher).square().mean().item())
    if verify_modes and max(quality["flow_mode_error"], quality["distill_mode_error"]) > cfg.PILOT_MODE_TOL:
        raise ValueError(f"Pilot mode quality below gate: {quality}")
    if not resumed:
        temporary = results / "inputs.tmp.npz"
        np.savez_compressed(temporary, behavior=behavior, z=z, coefficients=coeff,
                            candidates=actions, true_values=true_values, dist_action=dist_action,
                            flow_loss=flow_loss, distill_loss=distill_loss)
        temporary.replace(inputs)
    counts = (cfg.N_MAIN, cfg.N_MAX) if supplement else (cfg.N_MAIN,)
    rows = []
    zero = {}
    selected_previous = {}
    state_grid = torch.arange(NUM_STATES)[:, None, None]
    center = torch.tensor(BAD_CENTERS)[:, None, None]
    optimal = q_star(states, torch.tensor(GOOD_CENTERS, dtype=torch.float64)[:, None])
    # The two-peak optimum is computed independently on a fine grid to include peak overlap.
    optimal = torch.maximum(optimal, q_star(states, torch.linspace(-2, 2, 20001, dtype=torch.float64)).amax(1, keepdim=True))
    for family, strength, alpha, scale in conditions(supplement):
        key = f"{family}_{strength:g}_a{alpha:g}_x{scale}"
        archive = results / f"{key}.npz"
        marker = results / f"{key}.json"
        weights = checkpoints / f"{key}.pt"
        if marker.is_file() and archive.is_file() and weights.is_file():
            rows.extend(json.loads(marker.read_text()))
            with np.load(archive) as saved:
                if strength == 0 and alpha not in zero:
                    trained = OneStepActor(training.hidden).eval()
                    trained.load_state_dict(torch.load(weights, weights_only=True))
                    zero[alpha] = (trained, saved["guided_loss"].tolist(),
                                   torch.from_numpy(saved["actor"]),
                                   torch.from_numpy(saved["actor_true"]))
                for n in counts:
                    indices = torch.from_numpy(saved[f"winner_{n}"])
                    selected_previous[family, alpha, scale, n] = true_values[..., :n].gather(
                        -1, indices[..., None]).squeeze(-1)
            continue
        row_start = len(rows)
        score = make_critic(family, strength, coeff, frequency_scale=scale)
        start = perf_counter()
        if strength == 0 and alpha in zero:
            trained, history, a, value = zero[alpha]
        else:
            trained, history = train_actor(distilled, batches, training, score, alpha)
            a, value = evaluate_actor(trained, states, z[..., 0])
            if strength == 0:
                zero[alpha] = trained, history, a, value
        guided_seconds = perf_counter() - start
        start = perf_counter()
        a, value = evaluate_actor(trained, states, z[..., 0])
        actor_seconds = perf_counter() - start
        start = perf_counter()
        count = cfg.N_MAX if supplement else cfg.N_MAIN
        scores = torch.cat([score(state_grid, block) for block in actions[..., :count].split(64, dim=1)], dim=1)
        selection_seconds = perf_counter() - start
        torch.save(trained.state_dict(), weights)
        info = actor_diagnostics(states, teacher, zero[alpha][2], a, score)
        arrays = dict(actor=a, actor_true=value, guided_loss=history, estimated=scores, **info)
        for n in counts:
            idx, chosen, oracle = select_best(scores[..., :n], true_values[..., :n])
            ranking = oracle - chosen
            coverage = optimal - oracle
            torch.testing.assert_close(coverage + ranking, optimal - chosen)
            if strength == 0:
                torch.testing.assert_close(chosen, oracle)
            previous = selected_previous.get((family, alpha, scale, n))
            if previous is not None and not supplement and torch.any(chosen > previous + 1e-6):
                raise ValueError("Candidate true value increased")
            selected_previous[family, alpha, scale, n] = chosen
            gap = scores[..., :n].gather(-1, idx[..., None]).squeeze(-1) - chosen
            hit = (actions[..., :n]-center).abs() <= cfg.WIDTH
            arrays.update({f"winner_{n}": idx, f"rank_{n}": ranking, f"coverage_{n}": coverage})
            for state in range(NUM_STATES):
                valid = info["grad_valid"][state]
                rows.append(dict(seed=seed, family=family, strength=strength, alpha=alpha,
                                 frequency_scale=scale, n=n, state=state, fql=value[state].double().mean().item(),
                                 ifql=chosen[state].double().mean().item(), oracle=oracle[state].double().mean().item(),
                                 bc=true_values[state, :, 0].double().mean().item(),
                                 distilled=dist_value[state].double().mean().item(),
                                 coverage=coverage[state].mean().item(), ranking=ranking[state].mean().item(),
                                 ifql_gap=gap[state].mean().item(),
                                 fql_gap=(score(states, a)-value)[state].mean().item(),
                                 hit_candidate=hit[state].float().mean().item(),
                                 hit_group=hit[state].any(-1).float().mean().item(),
                                 displacement=info["displacement"][state].abs().mean().item(),
                                 grad_error=info["grad_error"][state].mean().item(),
                                 grad_agreement=(info["grad_agree"][state].sum().item()/valid.sum().item()
                                                 if valid.any() else None),
                                 grad_valid=valid.float().mean().item(),
                                 guided_seconds=guided_seconds, actor_seconds=actor_seconds,
                                 selection_seconds=selection_seconds))
        np.savez_compressed(archive, **arrays)
        write_json(marker, rows[row_start:])
    write_json(results / "complete.json", dict(rows=rows, quality=quality,
                                               streams=streams.tolist(), setup_seconds=setup_seconds,
                                               candidate_seconds=candidate_seconds))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=["smoke", "pilot", "formal", "supplement"])
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    config = cfg.Training()
    seeds = cfg.FORMAL
    if args.phase == "smoke":
        config = replace(config, flow_steps=6, distill_steps=5, guided_steps=4, groups=12)
        seeds = (91,)
    elif args.phase == "pilot":
        seeds = cfg.PILOT
    supplement = args.phase == "supplement"
    base = args.output / "results" / args.phase
    base.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps(dict(training=asdict(config), seeds=seeds,
                                          conditions=conditions(supplement), local=cfg.LOCAL,
                                          smooth=cfg.SMOOTH, alpha=cfg.ALPHA, features=cfg.FEATURES,
                                          length=cfg.LENGTH, width=cfg.WIDTH, n_main=cfg.N_MAIN,
                                          n_max=cfg.N_MAX, bootstrap_seed=cfg.BOOTSTRAP_SEED,
                                          mode_radius=cfg.MODE_RADIUS, resamples=cfg.RESAMPLES,
                                          grad_eps=cfg.GRAD_EPS, torch=torch.__version__,
                                          numpy=np.__version__, python=platform.python_version(),
                                          cpu=platform.machine(), phase=args.phase)))
    path = base / "config.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise SystemExit("Run configuration differs from saved manifest")
    if not path.exists():
        write_json(path, manifest)
    for seed in seeds:
        directory = base / f"seed_{seed}"
        if (directory / "complete.json").exists():
            print(f"Skipping complete {args.phase} seed {seed}", flush=True)
            continue
        try:
            start = perf_counter()
            run_seed(seed, config, directory, args.output / "checkpoints" / args.phase / f"seed_{seed}",
                     supplement, verify_modes=args.phase == "pilot")
        except Exception as error:
            write_json(base / f"failure_{seed}.json", {"seed": seed, "error": repr(error)})
            raise
        print(f"Completed {args.phase} seed {seed} in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
