# Student penalty and training-budget follow-up

Authorized by Haibei on December 6, 2026. Run the missing unpenalized student and analyze training budgets before deciding how to revise the article. This stage does not edit report sources, report assets, existing experiment outputs, or slides, and does not publish new changes.

## Frozen design and scope

- Reuse all 20 formal seeds, saved flow/distilled weights, critic coefficients, evaluation latents, and 32-candidate sets from `outputs/extraction_v1/`. Do not retrain the behavior flow.
- At 1,200 guidance updates, compare the same neural student with alpha=0 and alpha=1 across all 13 original critic conditions. Finite candidate selection at alpha=0/1 supplies the other two cells of the solver-by-penalty comparison.
- For the previously specified representative conditions (clean, local delta=0.6, smooth sigma=0.3), record guidance checkpoints 0, 300, 1,200, 6,000 and 12,000. Other strengths are evaluated at 0 and 1,200. Checkpoints count guidance updates after the common 2,500-step pure-distillation initialization.
- Start every condition and alpha from identical distilled weights, using paired batches. Reconstruct the exact original 1,200-step batches from stream 5. Generate later batches only after that original prefix, so changing the total budget cannot change the prefix. Continue a single Adam optimizer along each long trajectory. Do not restart at checkpoints or select checkpoints by true return.
- Replay alpha=1 for every condition and require its 1,200-step weights, losses and held-out actions to reproduce the saved baseline exactly. This also checks the continuation implementation against the published training path.

Settings live in the separate root module `actor_budget_config.py`, keeping the published v1 configuration fingerprint intact. Add core continuation logic in `src/actor_budget.py`, execution and analysis in `scripts/`, and tests under `tests/`. New artifacts use run ID `actor_budget_v1`, with results, figures and checkpoints separated as before.

## Measures and reference

Use the same float64 reward and critic for evaluation. For each alpha define F_alpha = critic minus alpha times squared teacher distance, and measure the gap to its own continuous numerical reference. Use one fixed reference across all budgets within a seed/critic/alpha. Construct it after collecting the trajectory, including all checkpoint actions, both candidate selectors, teacher, and both known mode centers as feasible points. Keep the curvature certificate, doubled-grid checks and numerical tolerances from v1.

The alpha=0 objective may have nearly tied global modes around local delta=0.5. Record a near-tie flag for the two mode-center objective values. Numerical objective accuracy alone does not identify the true return of a nearly tied maximizer. The representative long-budget local condition is delta=0.6, away from that threshold.

Primary outcomes are held-out true return, held-out objective, objective gap, squared teacher distance, and good/bad mode mass. Retain training minibatch losses and per-checkpoint model/optimizer state. For every alpha and budget, perturbation drop uses that alpha's own clean policy at the same budget. Changes from 1,200 to longer budgets are paired within the same seed and critic.

Analysis also decomposes the change in return drop into clean-model improvement minus perturbed-model improvement. This prevents mistaking faster learning of the clean policy for an absolute decline in the perturbed policy. An auxiliary analytic capacity check constructs the same float32 network with state-dependent constant actions. For alpha=0, the critic objective does not depend on the teacher or latent, so this can check whether the existing architecture can attain the numerical reference without additional training. It does not alter the experiment or constitute a newly trained method.

Compare objective-gap changes within an alpha; alpha=0 and alpha=1 optimize different objectives. Removing the explicit penalty does not remove the common teacher-derived initialization. Residual gaps may reflect representation, local optimization, shared parameters, finite training or generalization. Improved objective values need not improve true return.

## Checks and analysis

Before the full run: verify optimizer continuation matches uninterrupted training, original batch prefixes remain exact, alpha=0 removes only the explicit penalty, teacher/initial student stay fixed, and the alpha=1 replay matches saved results. Validate the first full seed before advancing automatically to the remaining seeds under the user's run authorization.

After the run: audit all arrays and checkpoint weights, numerical certificates, input hashes, selector pairing, reference invariance across budgets, complete seeds/conditions, same-budget clean baselines, and paired contrasts. Resample complete seeds with the same 10,000 draws and analysis seed 2026. Independently recompute summary intervals. Analyze all predefined checkpoints and conditions without selecting favorable seeds or outcomes. Leave the article unchanged until discussion with Haibei.
