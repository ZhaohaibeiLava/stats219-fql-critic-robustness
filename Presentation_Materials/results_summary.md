# How critic error changes FQL and IFQL policy extraction

Stats 219 final presentation · Experimental Results, Takeaways, and Discussion · 3–4 minutes

## Brief experimental setup

- We used a controlled one-step continuous-action task with three equally weighted states and actions in [-2, 2]. The true value Q* equals the analytic reward, so every selected action can be evaluated against the same ground truth.
- Within each seed, both methods shared the frozen behavior-cloning (BC) flow and the same analytic critic score Q* + error at each condition. The FQL-style actor started from the same distilled weights in every run and used that score for gradient guidance during training. At evaluation it generated one action from one latent draw. IFQL-style best-of-N generated N flow candidates per group and used the score to rank them at selection time. Candidate groups were fixed across error strengths. FQL used the first latent in each group.
- Local error adds a narrow positive peak at the suboptimal action center (width 0.06, height δ). Smooth error adds a fixed random function within each seed and state (pointwise standard deviation σ, main length scale ℓ = 0.20). δ and σ describe different perturbations.
- The main settings were α = 1 for the FQL distillation penalty and N = 32 for IFQL. Each of the 20 seeds (1001–1020) used 1,000 offline actions per state and 2,000 evaluation groups per state. The supplemental comparisons reused the same 20 seeds and nested candidate groups for N = 32 and 128.
- We averaged the true return within each state and then equally across states for each seed. Decrease = a method’s own zero-error return minus its perturbed return. The paired contrast is IFQL decrease minus FQL decrease within each seed. Figure bands show pointwise 95% percentile intervals from 10,000 bootstrap resamples of complete seeds. Groups within a seed stay together. The analysis seed is 2026.

## Main findings

1. **Absolute return and sensitivity answer different questions.** With the exact critic, IFQL averaged 0.9933 versus FQL’s 0.6601. Under local error, the absolute-return ranking reversed between tested heights δ = 0.50 and 0.60. Under smooth error, IFQL retained the higher mean true return at every tested σ, including 0.8189 versus 0.5946 at σ = 0.30, while losing more from its own baseline at that setting.
2. **The robustness ordering depends on the error and its strength.** At δ = 0.40, all 20 seeds showed larger decreases for FQL. At every tested δ from 0.50 onward, all 20 showed larger decreases for IFQL. At σ = 0.30, IFQL lost more on average, with the reverse ordering in 5 of 20 seeds. At σ = 0.10 the mean paired contrast favored IFQL by 0.0030 return units.
3. **IFQL’s large local loss came from ranking the fixed candidates.** At δ = 0.60, the candidate oracle was only 0.0067 below the state optimum, while selecting by the perturbed critic left 0.4656 of true return on the table.
4. **More candidates improved the oracle and raised the observed ranking loss at the tested nonzero settings.** At N = 128, clean IFQL return rose from 0.9933 to 0.9996, while the local perturbed return fell from 0.5277 to 0.4999. The smooth change in absolute return was smaller, from 0.8189 to 0.8146.

## Key numerical results

### Main comparison (20 seeds, α = 1, N = 32)

All values are in true-return units. The last column gives the mean paired contrast with its pointwise 95% CI. Values are rounded from the archived CSV.

| Critic condition | FQL return | IFQL return | FQL decrease | IFQL decrease | IFQL − FQL decrease [95% CI] |
|---|---:|---:|---:|---:|---:|
| Zero error | 0.6601 | 0.9933 | 0.0000 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| Local δ = 0.40 | 0.6523 | 0.9921 | 0.0077 | 0.0012 | −0.0065 [−0.0078, −0.0053] |
| Local δ = 0.50 | 0.6500 | 0.8229 | 0.0101 | 0.1704 | 0.1603 [0.1563, 0.1642] |
| Local δ = 0.60 | 0.6474 | 0.5277 | 0.0127 | 0.4656 | 0.4529 [0.4500, 0.4559] |
| Smooth σ = 0.10 | 0.6506 | 0.9868 | 0.0095 | 0.0065 | −0.0030 [−0.0057, −0.0003] |
| Smooth σ = 0.30 | 0.5946 | 0.8189 | 0.0654 | 0.1744 | 0.1089 [0.0614, 0.1576] |
| Smooth σ = 0.60 | 0.5245 | 0.6335 | 0.1356 | 0.3598 | 0.2242 [0.1682, 0.2830] |

Source [formal intervals](../outputs/results/formal/summary/intervals.csv), [formal per-seed values](../outputs/results/formal/summary/per_seed.csv).

### Candidate-count comparison (20 seeds, α = 1)

Each cell is a mean [pointwise 95% CI] for that setting. These are intervals for each N separately. A paired interval for the change between N values is absent from the archived summary.

| Measure | N = 32 | N = 128 |
|---|---:|---:|
| Coverage loss across the tested settings | 0.0067 [0.0062, 0.0072] | 0.0004 [0.0004, 0.0005] |
| Clean IFQL true return | 0.9933 [0.9928, 0.9938] | 0.9996 [0.9995, 0.9996] |
| Local δ = 0.60 ranking loss | 0.4656 [0.4631, 0.4680] | 0.4996 [0.4996, 0.4997] |
| Smooth σ = 0.30 ranking loss | 0.1744 [0.1293, 0.2200] | 0.1850 [0.1348, 0.2361] |

Source [supplemental intervals](../outputs/results/supplement/summary/intervals.csv), [supplemental per-seed values](../outputs/results/supplement/summary/per_seed.csv).

## Figure-by-figure explanations

The first four figures use the full main grid with α = 1, N = 32 and the 20 formal seeds. In each, the left horizontal axis is local peak height δ, and the right horizontal axis is smooth pointwise error SD σ. Points mark tested settings. Use the PNGs for slides and the matching vector PDFs for editing or larger exports.

### 1. True return · main slide

- **Y-axis and lines.** Mean true return. Blue is the one-step FQL actor. Orange is IFQL’s critic-selected candidate. Green is the candidate oracle, the best true return available in the group. Red is the BC flow and purple is the purely distilled actor. These references are fixed across conditions.
- **Direct reading.** With a clean critic, IFQL reaches its candidate oracle. At δ = 0.50 IFQL still leads (0.8229 vs 0.6500). At δ = 0.60 FQL leads (0.6474 vs 0.5277). At σ = 0.30 IFQL still leads (0.8189 vs 0.5946).
- **Scope.** The curves establish mean absolute performance on the tested grid. To compare sensitivity from different starting returns, use Figure 2. The crossing identifies a tested interval and leaves the exact crossing strength undetermined.

[PDF](../outputs/figures/formal/true_return.pdf)

### 2. Paired difference in return decrease · main slide

- **Y-axis.** IFQL’s decrease from its own clean baseline minus FQL’s analogous decrease, computed within seed. Above zero means IFQL lost more. Below zero means FQL lost more.
- **Direct reading.** The contrast moves from −0.0065 at δ = 0.40 to +0.1603 at δ = 0.50 and +0.4529 at δ = 0.60. At σ = 0.30 the contrast is +0.1089 [0.0614, 0.1576], with the reverse sign in 5 of 20 seeds.
- **Scope.** This is the paired robustness comparison at each setting. Its sign alone leaves the absolute-return winner undetermined. The bands quantify pointwise uncertainty in the mean, rather than the spread of individual seeds or simultaneous uncertainty across the grid.

[PDF](../outputs/figures/formal/paired_difference.pdf)

### 3. Candidate losses · main slide

- **Y-axis and lines.** True-return loss for IFQL. Blue coverage loss = grid-approximated state optimum minus the best true return in the candidate group. Orange ranking loss = that candidate oracle minus the true return of the critic’s chosen candidate.
- **Direct reading.** Across error strengths, coverage loss stays at 0.0067 because the same candidates are rescored. At δ = 0.60, ranking loss reaches 0.4656 [0.4631, 0.4680]. At σ = 0.30 it reaches 0.1744 [0.1293, 0.2200]. At zero error the selected candidate attains the oracle, so ranking loss equals IFQL’s decrease from its clean baseline in this experiment.
- **Scope.** The decomposition directly identifies misranking within the actual candidate groups as the source of IFQL’s decline. The roughly 99.11% false-peak hit rate at δ = 0.60 refers to groups containing a candidate near the peak, and by itself gives no selection rate. The figure leaves FQL’s training dynamics unresolved.

[PDF](../outputs/figures/formal/candidate_losses.pdf)

### 4. FQL actor displacement · backup

- **Y-axis.** Mean absolute change in the FQL actor’s action, in action units, relative to its zero-error actor at the same state and latent. Each perturbed actor was trained anew from the shared distilled weights.
- **Direct reading.** Displacement was 0.0546 [0.0530, 0.0563] at δ = 0.60 and 0.1233 [0.1052, 0.1442] at σ = 0.30. At the latter setting, displacement had the same sign as the critic’s gradient error at the clean actor output in 86.24% of evaluation groups.
- **Scope.** These are endpoint changes and a descriptive gradient-alignment statistic from the CSV. The diagnostic does not identify the optimization path or establish that the anchor gradient caused the full return change. The two selected error strengths are on different scales and are not matched for overall severity.

[PDF](../outputs/figures/formal/actor_displacement.pdf)

### 5. Sensitivity panels · show the middle row only

- **X- and Y-axes.** Left is local peak height δ, right is smooth pointwise error SD σ. Top row y is FQL decrease for α = 0.3, 1, 3. Middle row y is IFQL decrease for N = 32 and 128. Bottom right y is the paired IFQL − FQL decrease for ℓ = 0.20 and 0.10. Each comparison uses its matching clean baseline.
- **Direct reading.** At δ = 0.60, N = 128 lost 0.4996 versus 0.4656 at N = 32. At σ = 0.30, the corresponding means were 0.1850 and 0.1744. The improved oracle coverage is documented in the candidate-count table above, since the figure plots decreases. At α = 3 the local FQL decrease is −0.0111, a small improvement over that actor’s own clean baseline.
- **Scope.** Each sensitivity line connects only two measured points, zero and one nonzero strength. The experiment compares two N values and leaves intermediate behavior, an optimal N, and a paired cross-N confidence interval undetermined. The smooth difference is a descriptive mean comparison.

[PDF](../outputs/figures/supplement/sensitivity.pdf)

## Possible interpretations

| Directly supported by the experiment | Interpretation or open question |
|---|---|
| At δ = 0.60, nearly all groups hit the false-peak window, the candidate oracle remained close to optimal, and ranking loss accounted for IFQL’s decline. | The narrow false peak can make a poor candidate look best when it is high enough. The observed change between δ = 0.40 and 0.60 is consistent with a ranking transition. A universal threshold is untested. |
| At δ = 0.60, the mean absolute anchor-gradient error was 1.876 overall, with a pooled median of 0.255. The pooled mean was numerically zero near the good center and 3.560 near the suboptimal center, using the predefined radius 0.30 windows. Also, 72.25% of actor outputs moved closer to the suboptimal center. | Local error was concentrated in action space. Where the actor starts and how much it follows the frozen flow are plausible contributors to its smaller local return decrease. The contribution of each factor and the trajectory during optimization were not isolated. |
| At σ = 0.30 the actor moved farther than at the representative local setting, and its final change often aligned with the anchor gradient error. Halving ℓ increased mean anchor-gradient error from 1.2691 to 2.0426, yet reduced FQL’s decrease from 0.0654 to 0.0432 and IFQL’s from 0.1744 to 0.1305. | Smooth distortions can change the actor’s actions, but the size of the anchor-gradient error alone cannot account for the observed performance across error shapes. |
| Raising N from 32 to 128 lowered coverage loss and increased ranking loss at both tested error settings. The candidate sets were nested. | Larger candidate sets may expose both better actions and more misleading high scores. How this trade-off changes with other error shapes, behavior distributions, and N values remains open. |

Sources [formal intervals](../outputs/results/formal/summary/intervals.csv), [gradient regions](../outputs/results/formal/summary/gradient_regions.csv), [supplemental intervals](../outputs/results/supplement/summary/intervals.csv).

## Takeaways

- Present clean and perturbed true returns alongside the paired decrease. IFQL can lose more from baseline and still achieve the higher final return, as it did under the tested smooth errors at σ = 0.30 and 0.60.
- The candidate oracle diagnoses why IFQL struggled under strong local overestimation. The good actions were available, and the score led to a worse choice.
- For IFQL, increasing N from 32 to 128 improved clean selection and produced larger mean losses at the two representative nonzero conditions. Candidate count interacts with score quality.

## Limitations and run status

- **Scope.** This one-step task uses a designed analytic reward, a shared BC flow, and two injected error families. The results speak to policy extraction here. Sequential dynamics, TD error propagation, mean versus min backups, and a fitted critic were outside the completed experiment.
- **Uncertainty.** The bootstrap has 20 independent seeds and pointwise intervals. The 2,000 groups per state are evaluations nested within each seed. Different perturbation strengths use paired inputs. The figures do not give simultaneous coverage or a test for every between-setting comparison.
- **Quality flag.** One formal seed reached an 8.15-percentage-point BC mode-mass discrepancy. The 8-point criterion applied to pilot acceptance. All 20 formal seeds were retained. The formal distillation mode-mass discrepancies were at most 3.95 points.
- **Mixed results to retain.** All seeds favored IFQL on the decrease metric at local δ = 0.40, and the smooth comparison at σ = 0.30 reversed in five seeds. The α = 3 local result and the shorter-ℓ result also qualify simple stories about robustness.
- **Completion.** The saved archive audit covered 260 formal conditions and 280 supplemental conditions across all 20 seeds. The three pilot seeds were separate and were excluded from the presentation estimates. The optional extension fitting a critic to noisy rewards was left unrun. The smooth zero-error point in the main summary is the shared clean condition and does not add a separate experiment.

## Suggested slide structure (3 minutes 30 seconds)

| Time | Slide | What to show and say |
|---|---|---|
| 0:00–0:55 | **Who gets the higher true return?** | Figure 1. Use one sentence to connect to the setup. “With accurate scores, best-of-32 had a large advantage. Strong local overestimation reversed that ranking. Under smooth error IFQL still led in absolute return.” |
| 0:55–1:45 | **Who loses more from their clean baseline?** | Figure 2. Define the sign before showing the +0.453 local and +0.109 smooth contrasts. Mention δ = 0.40 and the five smooth seeds with the opposite ordering. |
| 1:45–2:40 | **Good actions were available** | Figure 3. Label 0.0067 coverage loss and 0.4656 ranking loss at δ = 0.60. Explain the oracle as the best candidate already in the group. Use Figure 4 as backup for questions about FQL and gradients. |
| 2:40–3:30 | **More candidates help when the score ranks well** | Crop Figure 5 to the middle row, or show the candidate-count table with only clean return, local ranking loss and smooth ranking loss. Finish with the takeaway that clean performance and robustness can diverge, and that this was a controlled one-step test. |

## Results files and provenance

- The archived [formal configuration](../outputs/results/formal/config.json) and [supplemental configuration](../outputs/results/supplement/config.json) record the run settings. The [formal tables](../outputs/results/formal/summary/) and [supplemental tables](../outputs/results/supplement/summary/) contain the archived summaries.
- See the [experiment report](../experiment_report.md) and [development record](../docs/progress.md) for interpretation and verification.
