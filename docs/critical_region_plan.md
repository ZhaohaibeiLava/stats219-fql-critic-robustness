# Critical-region and geometry validation

Frozen on December 7, 2026, before inspecting new outcomes. Haibei authorized the alpha-by-delta critical-region study, a mode-distance validation, and the existing-budget reference-return analysis. This stage leaves the report, report assets, published experiments, slides, and scripts unchanged. New publication is not part of this request.

## Questions and controls

1. Does the exact two-center score threshold approximate the observed mode switch for finite candidate ranking and the continuous objective reference?
2. Does its distance-squared term predict the direction and scale of changes under previously untested mode separations?
3. Do finite-budget students exhibit the same boundary, or remain different from global objective optimization?

For each state define F(a;t)=q_star(a)+delta*h(a)-alpha*(a-t)^2. The center-pair threshold is [q_star(g)-q_star(b)+alpha*((b-t)^2-(g-t)^2)]/[h(b)-h(g)]. Its score identity is exact for the center pair. Applying it to a finite candidate set or a continuous optimum is a testable approximation, not an identity. For t=g and separated modes this is approximately 0.5+alpha*d^2. Predictions are not fitted to new results.

## Frozen grids

- All 20 original seeds 1001 through 1020.
- Geometry scales 0.75, 1.0, 1.25 about each original pair's midpoint. Original distances 1.8/1.8/1.3 become 1.35/1.35/0.975 and 2.25/2.25/1.625 in validation geometries. Treat the latter as fixed, previously untested geometries, not as new independently sampled tasks.
- Keep reward heights, reward widths, local-error width 0.06, action limits, mixture weights, behavior standard deviation, sample count, network architecture, optimizer, Euler steps and candidate budget fixed. The reward overlap correction is calculated exactly for each geometry.
- Reuse the original geometry's frozen flow and distilled actor. Train a fresh flow (6,000 updates) and distilled actor (2,500 updates) for each new geometry and seed. Pair mixture/random streams and evaluation latents across geometries. Do not affine-rescale learned actions, which would change distribution widths.
- Dense ranking/reference grid: alpha={0,.01,.02,.03,.04,.06,.08,.10,.15,.30,1}; delta={0,.4,.45,.5,.525,.55,.575,.6,.625,.65,.7,.8,1}. There are 143 cells per geometry. Include alpha=1 as the existing strong-penalty control.
- Predefined student slice: alpha={0,.02,.04,.08,1}, delta={0,.55,.6,.7}, with 1,200 guidance updates after the same distilled initialization. The alpha values straddle predicted center thresholds at delta=.6. Reuse saved original-geometry alpha=0/1 results at delta=0/.6. There are 1,200 student conditions overall, of which 1,120 require new guided fits. No new long-budget training.
- Common training batches, fresh guided Adam per condition, and common 2,000 held-out groups per state. The teacher is the first of the same 32 candidates; students use the same first latent.

## Measures and interpretation

Save actions, objectives, numerical checks, model states and condition records under `outputs/critical_region_v1/`, with code fingerprints and input hashes. Preserve published configuration fingerprints by placing new settings in `critical_region_config.py` and core geometry code in `src/critical_region.py`.

Primary phase outcome: probability of selecting the bad mode conditional on a good-window teacher. Also retain all/bad/other teacher strata, true return, reference objective gaps, and center-prediction disagreements. Keep state-specific results; mirrored states are not independent replications. Dense heatmaps show seed means and dispersion, not thousands of confirmatory significance tests. Predefined paired 95% bootstrap contrasts at delta=.6 compare alpha=0 with .02/.04/.08/1. Resample complete seeds, keeping states/conditions together, with 10,000 draws and seed 2026.

Report prediction error both overall and away from a fixed |delta-threshold|<=.02 ambiguity band; report excluded fractions. Report the full grid and a fixed critical subset alpha<=.15, .45<=delta<=.8, so the alpha=1 stable control cannot dominate apparent accuracy. Do not remove difficult seeds or tune these regions after seeing results. Center ties use tolerance 1e-8. At delta=.5, objective-near-ties can have distinct true returns. The grid/reference certificate applies to objective accuracy, not uniqueness of mode or true return. Check doubled resolution and record any mode changes.

For switches, retain left/right-censoring and any nonmonotone mode paths; do not treat a grid bracket as an exact switching value. Do not describe algebraically reproducing the center score identity as validation of the extraction boundary.

## Existing-budget analysis without new training

Read the immutable `actor_budget_v1` arrays/summaries. Add reference true-return lines to student J/G trajectories and calculate paired student-minus-reference true-return differences at every existing checkpoint. Highlight alpha=0/local delta=.6, where the global perturbed-objective reference has true return about .5. A finite training path improving J and F need not imply beneficial convergence to that objective. Preserve the existing same-budget drop decomposition. These are offline analyses only, not the proposed new action-space gradient-update experiment.

## Checks

Test base-geometry equivalence to the original reward, gradients and data generator; test the exact center-score identity and distance-squared prediction separately from empirical boundary accuracy. Validate the first original/new geometry seed, shared inputs, frozen teacher and initial weights, numerical reference dominance/certificates, and source hashes before all-seed execution. Audit all condition arrays and saved student actions, independently rebuild selected contrasts and phase summaries, and visually inspect new scientific plots. Use the existing CPU runtime without modifying dependencies. No article changes until results are discussed with Haibei.
