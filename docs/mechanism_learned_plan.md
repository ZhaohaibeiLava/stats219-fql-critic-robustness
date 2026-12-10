# A: local optimization mechanism; C: frozen learned critic

Frozen on December 7, 2026 before new outcomes. Haibei authorized A and a small C, explicitly excluding B. Analyze first; do not edit the article, report/PDF, slides, old results, or publish new changes.

## A: same initial actions, local versus neural optimization

- Reuse all 20 seeds and three previously studied geometries. Use the first 256 evaluation groups per state, selected by index before results. Slice every rule to these same inputs. Keep the paired teacher and initial distilled student actions identical.
- Narrow critic cases: delta=0/.6, alpha=0/.04/1. Reuse the saved 1,200-step neural students. For original geometry alpha=0/1 also retain existing long-budget neural snapshots. Other cases have no newly trained long-budget narrow neural actor.
- Independent action optimization has no shared parameters. Run projected gradient ascent at action-unit rates .001/.005 and action-wise Adam at .001/.01. Checkpoints: 0,300,1200,6000,12000. These are sensitivity controls and diagnostic optimizers, not equal-compute algorithm benchmarks. A numerical action learning rate is not equated to a neural parameter learning rate.
- For alpha=0, bracket stationary points and derive 1-D gradient-flow basin destinations from the initial actions. Check residual derivatives and local curvature. This separates lack of finite progress from a local attractor; it does not predict Adam or neural convergence.
- Global numerical reference uses the same objective and paired teacher. Compare objective gap, true return, good/bad/other modes, projected gradient residuals, and local/global destinations. Retain all/good/bad/other teacher strata and state-specific rows.

## A: original-geometry landscape intervention

Use only alpha=0, delta=.6 and original geometry, all 20 seeds. Construct a single broad Gaussian critic centered at the bad mode. Fix its values at both original mode centers to match the narrow critic exactly. Its global maximum stays in the same bad mode. Its action values between those centers and its local derivatives differ. This is a designed landscape intervention, not an equally sized critic-error intervention, and not a monotonic transformation of the original critic (experiment B).

For v_g=Q_hat(g), v_b=Q_hat(b), c=.1, set Q_access(a)=c+(v_b-c)*exp[-(a-b)^2/(2*tau^2)], with tau^2=-(b-g)^2/[2*log((v_g-c)/(v_b-c))]. It is smooth, has maximum at b, and matches the two center scores. Fit no parameters to student outcomes.

Run the same independent action optimizers and a new neural actor from the existing distilled initialization at checkpoints 0,300,1200,6000,12000. Use identical state/noise streams, including the original 1,200-step prefix. Because alpha=0, teacher targets are mathematically absent from training; a zero placeholder avoids unnecessary teacher generation. Evaluation still uses the common real paired teacher. Compare with the original narrow-critic trajectory. The response to this intervention diagnoses the importance of landscape shape; it does not isolate every derivative property or keep the entire candidate ranking fixed.

## C: small, prespecified learned-critic validation

- Original geometry only, seeds 1001 through 1010, chosen by index. Reuse the same frozen flow, distilled actor, candidate sets and first 256 groups as A.
- Two nested critic datasets: first 100 versus all 1,000 behavior actions per state from the existing offline data. Actor/flow inputs remain fixed across regimes. Add independent zero-mean Gaussian reward noise with standard deviation .1; the expected reward remains q_star. Pair noise prefixes across sample sizes.
- Train one 2x64 SiLU critic per seed/regime by reward regression, Adam .001, batch 128, 6,000 updates. Its initialization and reward-noise streams are separate from flow/student streams. No manually injected bump, no outcome-selected seeds, no return-based checkpoint selection. Record train/validation loss but freeze the final checkpoint.
- Freeze critic weights during every extraction update. Compare alpha=0/1 students at 0/1200/6000 updates, ranking at N=32, and a continuous numerical reference. For alpha=0 add independent projected-gradient ascent (.005 with per-action backtracking) and independent Adam (.001) through the same frozen learned critic.
- Shared guidance states/noise/teacher across both datasets and penalties. Retain true J, objective gaps, mode mass, critic value/gradient errors on a fixed diagnostic grid, critic extrapolation, and initial/final action movement. Oracle q_star is used for reward generation and evaluation, not selecting checkpoints, conditions, or policies.
- Use a conservative analytic second-derivative bound from the frozen SiLU weights to choose the grid, target certificate 1e-5, coarse-grid cap 262,145, and doubled-resolution check. If the cap limits objective precision, report the actual certificate. Include all evaluated actions as feasible reference points. A tiny objective gap does not guarantee unique mode or true return near a tie.
- This remains a one-step task with naturally fitted errors, not a complete sequential RL benchmark. Ten seeds provide exploratory paired uncertainty, not a universal robustness claim. A null or opposite result is retained.

## Execution and checks

New config `mechanism_config.py`, core `src/mechanism.py`, new execution/audit/analysis scripts and `tests/test_mechanism.py`; artifacts under `outputs/mechanism_learned_v1/`. Original files remain immutable. Use the existing CPU Python environment without dependency changes.

Test analytic derivatives, center-score matching and global mode, scalar basin recovery, independent optimizers, frozen-critic gradients, curvature bound and input-prefix pairing. Validate a first seed before full execution. Audit saved weights/actions, all objective/return calculations, source hashes and numerical certificates. Bootstrap complete seeds (20 in A, 10 in C) jointly, 10,000 resamples, seed 2026; intervals are pointwise. Compare all prespecified step sizes rather than selecting the best true return.
