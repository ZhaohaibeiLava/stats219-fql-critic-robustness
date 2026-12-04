# Stats 219 · FQL sensitivity to critic error

## Executive summary

All 20 formal seeds completed the main experiment. At local peak height δ=0.60, IFQL lost 0.4656 in average true return and FQL lost 0.0127. The paired difference was 0.4529, with a pointwise 95% interval of [0.4500, 0.4559]. Under smooth random error at σ=0.30, the respective losses were 0.1744 and 0.0654, with paired difference 0.1089 [0.0614, 0.1576]. Five seeds showed the opposite direction at this smooth condition. The absolute-return ranking differed by perturbation: FQL achieved higher true return at δ=0.60, while IFQL achieved higher true return at σ=0.30.

## Experimental setup

The experiment used three equally weighted states, one action in [-2, 2] per episode, and the proposal's analytic reward function. Each independent seed generated 1,000 behavior actions per state and trained one conditional behavior-cloning flow. Two SiLU layers of width 64, Adam at 0.001, batch size 128 and 20 Euler steps were used. The flow, distillation and Q-guidance budgets were 6,000, 2,500 and 1,200 optimizer steps, respectively. Each guided actor restarted from the same distilled weights with paired training inputs and a fresh optimizer.

The main comparison used α=1, N=32 and 2,000 evaluation groups per state. Candidate arrays had 128 entries per group, with the first 32 used for the primary experiment and the first latent used by each one-step actor. The local false peak had width 0.06. Smooth errors used 64 random Fourier terms per state and length scale 0.20. Both methods shared the frozen flow and the same critic at each condition. The complete grids and seed IDs are recorded in the [formal configuration](outputs/results/formal/config.json).

## Implementation and verification

The migrated stage-one entry reproduced the historical seed-0 data CSV byte for byte. Six CPU unit tests cover behavior data, true value and gradients, the flow-matching example and Euler integration, perturbation gradients, candidate selection, training pairing and bootstrap arithmetic. A repeated smoke run reproduced all arrays in 14 archives and every non-timing metric. A separate interrupted smoke test recovered the final condition with the same non-timing metrics and preserved the completed condition records.

The three pilot seeds (101–103) were kept separate from the formal analysis. Maximum absolute mode mass differences across states and mode windows were 5.25 percentage points for flow versus offline behavior and 2.30 points for distillation versus flow. The pilot tolerance was 8 points. Held-out paired distillation MSE ranged from 0.00098 to 0.00318. All 39 pilot condition archives passed the saved-array audit. Architecture and learning-rate settings followed the guide's starting values, and pilot acceptance used loss finiteness and held-out distribution fidelity without comparing which method achieved the higher return.

## Statistical analysis

For each seed, true returns were averaged across groups within state and then across the three states with equal weights. Each method's decrease is its own zero-perturbation return minus its return under perturbation. The difference in decreases is IFQL minus FQL. The pointwise 95% percentile intervals use 10,000 paired bootstrap draws of complete seeds with analysis seed 2026. The same resampled seed IDs are used across conditions. Evaluation groups remain within their seed.

The candidate oracle is the highest true return in a fixed group. Coverage loss is the difference between the state optimum and the oracle. The state optimum is approximated using a 20,001-point action grid. Ranking loss is the difference between the oracle and the selected candidate's true return. The implementation checks their sum against optimum minus selected return. Since the zero-perturbation winner attains the oracle, mean ranking loss also equals IFQL's true-return decrease.

## Main experimental results

| Condition | FQL true return | IFQL true return | FQL decrease | IFQL decrease | IFQL − FQL decrease (95% CI) |
|---|---:|---:|---:|---:|---:|
| Zero perturbation | 0.6601 | 0.9933 | 0 | 0 | 0 |
| Local δ=0.20 | 0.6577 | 0.9933 | 0.0024 | 0.0000 | −0.0024 [−0.0033, −0.0015] |
| Local δ=0.40 | 0.6523 | 0.9921 | 0.0077 | 0.0012 | −0.0065 [−0.0078, −0.0053] |
| Local δ=0.50 | 0.6500 | 0.8229 | 0.0101 | 0.1704 | 0.1603 [0.1563, 0.1642] |
| Local δ=0.60 | 0.6474 | 0.5277 | 0.0127 | 0.4656 | 0.4529 [0.4500, 0.4559] |
| Local δ=1.00 | 0.6385 | 0.5012 | 0.0216 | 0.4921 | 0.4705 [0.4683, 0.4727] |
| Smooth σ=0.30 | 0.5946 | 0.8189 | 0.0654 | 0.1744 | 0.1089 [0.0614, 0.1576] |
| Smooth σ=0.60 | 0.5245 | 0.6335 | 0.1356 | 0.3598 | 0.2242 [0.1682, 0.2830] |

Complete estimates with intervals and individual seed results are in the [interval table](outputs/results/formal/summary/intervals.csv) and [per-seed table](outputs/results/formal/summary/per_seed.csv). See the [true return figure](outputs/figures/formal/true_return.pdf) and [paired difference figure](outputs/figures/formal/paired_difference.pdf).

## Mechanism analysis and hypotheses

**H1, localized overestimation.** At δ=0.60, 99.11% of candidate groups contained at least one action within 0.06 of the suboptimal center. Mean candidate coverage loss was only 0.0067 and stayed constant across strengths. Mean ranking loss rose to 0.4656 at this condition. All 20 seeds had larger IFQL decreases from δ=0.50 onward. At δ=0.40, all 20 seeds had larger FQL decreases. This transition matches the ranking mechanism in H1. The local gradient effect was concentrated rather than uniformly weak: at δ=0.60 its mean absolute error over zero-perturbation actor outputs was 1.876, and the median across archived groups was 0.255. Within the two predeclared mode windows, the mean gradient error was numerically zero near the good center and 3.560 near the suboptimal center. Mean actor displacement was 0.0546, and 72.25% of actor actions moved closer to the suboptimal center.

**H2, smooth error.** At σ=0.30, mean absolute actor displacement was 0.1233, approximately twice the representative local value. Displacement agreed in sign with the gradient error at the zero-perturbation actor output in 86.24% of groups. The paired difference was negative for 5 of 20 seeds at σ=0.30 and for 1 of 20 at σ=0.60. At σ=0.10 the mean paired difference was −0.0030 [−0.0057, −0.0003]. These patterns support sensitivity to smooth-gradient errors and show that the robustness ordering depends on strength and seed. The gradient and displacement measurements are diagnostics at a fixed anchor. The [gradient-by-region table](outputs/results/formal/summary/gradient_regions.csv) reports descriptive pooled means and medians, while inferential intervals use seed-level statistics.

The [candidate losses](outputs/figures/formal/candidate_losses.pdf), [actor displacement](outputs/figures/formal/actor_displacement.pdf), [gradient errors](outputs/figures/formal/gradient_diagnostics.pdf), [critic gap](outputs/figures/formal/critic_gap.pdf), and [distillation fidelity](outputs/figures/formal/distillation.pdf) figures show the corresponding measurements.

## Sensitivity analysis

All 20 formal seeds also completed the supplemental conditions, with the same data, candidate prefixes and starting models. The comparisons at δ=0.60 and σ=0.30 used their matching zero-perturbation baselines.

- **Distillation weight.** As α increased from 0.3 to 1 to 3, the FQL decreases were 0.0386, 0.0127 and −0.0111 under local error. Under smooth error the decreases were 0.0820, 0.0654 and 0.0347. Stronger distillation reduced measured sensitivity at both representative strengths. Each α uses its own Q-guided zero-perturbation policy.
- **Candidate count.** Raising N from 32 to 128 lowered coverage loss from 0.0067 to 0.0004. It increased ranking loss from 0.4656 to 0.4996 under local error and from 0.1744 to 0.1850 under smooth error. Additional candidates improved the oracle and increased sensitivity to scoring errors at these settings.
- **Correlation length.** Halving ℓ from 0.20 to 0.10 retained the random coefficients and doubled their frequencies. At σ=0.30, mean absolute gradient error rose from 1.2691 to 2.0426, while FQL and IFQL decreases fell from 0.0654 to 0.0432 and from 0.1744 to 0.1305, respectively. The paired difference at the shorter length was 0.0873 [0.0546, 0.1205]. One anchor-gradient magnitude alone does not capture how the perturbation affects trained actions or candidate sorting.

See the [sensitivity figure](outputs/figures/supplement/sensitivity.pdf) and [supplemental interval table](outputs/results/supplement/summary/intervals.csv).

## Runtime

The median formal seed took approximately 10.7 seconds end to end. The median shared training/setup time was 3.00 seconds; the median Q-guided condition took 0.343 seconds. In a separate single-thread CPU benchmark using one saved seed and batches of 192 groups, median policy execution was 0.053 ms for FQL, 18.71 ms for IFQL N=32 and 90.71 ms for N=128. IFQL timing includes flow integration, scoring and winner selection; neither policy timing includes the evaluation-only true reward. These raw CPU batch timings describe this implementation and hardware. [Benchmark record](outputs/results/formal/policy_benchmark.json)

## Limitations and deviations

The results concern the proposal's controlled one-step setting, hand-specified reward surface and two fixed error families. They provide evidence about policy extraction and offer limited grounds for inference about full FQL or IFQL on sequential tasks. The bootstrap intervals are pointwise and reflect 20 jointly repeated training datasets and random error curves. Gradients at the zero-perturbation policy explain the local setting at the anchor, while training follows a path through changing actor parameters.

One formal seed had a maximum BC mode-mass gap of 8.15 percentage points. The 8-point threshold governed pilot acceptance; all formal seeds and results were retained. Formal distillation mode-mass errors were at most 3.95 points. The [mode-mass table](outputs/results/formal/summary/mode_mass.csv) includes the per-state masses and paired MSE.

The main experiment followed the proposal's prescribed formulas, conditions, sample sizes and metrics. The proposal left training budgets, diagnostic thresholds and representative sensitivity strengths open. The final choices are recorded in the progress log. The candidate-coverage reference uses a fine action-grid maximum, and the gradient-direction comparison excludes cases where the magnitude of either gradient is at most 1e-5. The proposal's optional extension fitting a critic to noisy rewards was left outside the run.

## Reproducibility

Run the commands in the [README](README.md) from the project directory in Conda environment `stats-219`. The formal and supplemental CSV summaries in this repository contain the archived main and sensitivity statistics. The reproduction commands regenerate the raw results and then run the analysis. Per-condition NPZ files provide actor actions, critic scores, selected indices, gradients and loss histories. The matching run ID locates the results, figures and checkpoints. See the [development record](docs/progress.md) for verification history.

## Outstanding work

All required primary and sensitivity runs completed. No seed or condition is outstanding. The optional learned-critic extension remains available as future work. Before incorporating these results into the course report, review the localized ranking transition across δ=0.40–0.60 and the distinction between absolute return and return relative to each method's baseline.
