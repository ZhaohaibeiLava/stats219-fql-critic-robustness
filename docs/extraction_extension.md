# Objective-matched extraction extension

Authorized by Haibei on December 6, 2026, following discussion of the report's proposed experiment.

## Frozen design

Use the existing three-state environment, behavior generator, architecture, training budgets, paired random streams, alpha=1, N=32, 20 formal seeds 1001 to 1020, and all 13 main critic conditions. Regenerate baseline models and arrays because they are not included in the GitHub snapshot. Keep the original published summaries intact. Run under `outputs/extraction_v1/`.

Compare four rules with identical flow, critic and evaluation inputs within each seed:

1. Original best-of-N: maximize the critic over 32 cached candidates.
2. Regularized best-of-N: maximize critic minus alpha times squared distance from the paired teacher, over the same candidates. The teacher is the first candidate, matching the actor's first latent.
3. Continuous reference: numerically maximize that same regularized objective over [-2,2].
4. Existing learned actor, unchanged, evaluated on the paired first latent.

Evaluate each rule with the same float64 analytic reward and critic. Report any selection changes caused by evaluation precision relative to the original float32 baseline archives. Report absolute true return, each rule's own clean-baseline drop, regularized objective gaps and teacher-mode conditional results. Teacher windows remain the original radius 0.30; the remainder is a separate category. Conditional summaries pool the equally sized state evaluation groups within seed. Independent statistical units remain seeds.

## Numerical reference

For fixed state, the regularized grid objective is the upper envelope of lines in the teacher action: q(a)-alpha*a^2 + 2*alpha*a*a_T, apart from the common -alpha*a_T^2. A sorted upper hull finds the exact grid winner efficiently. Refine the winning cell with a parabolic interpolation, evaluate the result exactly, and include the teacher, actor and finite-selector outputs as feasible reference actions.

Bound the absolute second derivative of the regularized objective by M. For grid spacing h, the continuous maximum exceeds the grid maximum by at most M*h^2/8. The true reward contributes at most 0.9/0.2^2 + 0.4/0.25^2; the teacher penalty adds 2*alpha. Local error adds delta/w^2. Fourier error adds sigma/sqrt(64) times the sum of (abs(u)+abs(v))*frequency^2 for each state.

Choose a power-of-two grid with at least 4097 points and a worst-state objective bound at most 1e-6. Also solve at twice the grid resolution for every condition and retain the better feasible objective. Record both objective and true-return resolution differences. This certifies objective accuracy, not uniqueness or true-return accuracy at near-tied maximizers.

## Files and acceptance

Add numerical and selection operations in `src/extraction.py`, a resumable runner and analysis script in `scripts/`, meaningful tests in `tests/test_extraction.py`, and centralized numerical settings in `config.py`. Update this protocol and `docs/progress.md` with actual checks and results. Update the report using completed results, with a five-page body limit.

Checks: existing tests pass; alpha=0 exactly recovers best-of-N; earliest ties are preserved; grid hull matches exhaustive grid search; the numerical reference dominates all supplied feasible actions in the same objective; doubled-resolution objective differences obey the error bound; all 20 seeds and 13 conditions exist; paired inputs and original training code remain unchanged; seed-level intervals and own-baseline arithmetic are independently recomputed. Small-run numerical validation precedes the extension's full run. No formal seed is excluded or tuned on return ordering.

## Runtime

The review machine lacks `stats-219`. Use its existing CPU environment at `/opt/anaconda3/envs/portfolio_allocation_rl/bin/python`, without modifying that environment. It provides PyTorch 2.10.0 and NumPy 2.4.4. The original manifest records PyTorch 2.15.0 and NumPy 2.5.5, so regenerated baselines must be compared with the original summaries rather than assumed bit-identical. Record actual versions in new manifests.

## Interpretation limits

Changing only the finite selector's penalty isolates that intervention within candidate ranking. Matching the continuous objective does not equate hard candidate restrictions with a shared neural actor. Actor-reference discrepancies combine representation, finite training, optimization and generalization. The reference maximizes an erroneous, regularized score; higher reference objective does not guarantee higher true return. These experiments do not establish universal FQL robustness or constitute a full sequential FQL/IFQL benchmark.
