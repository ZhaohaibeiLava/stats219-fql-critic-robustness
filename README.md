# Stats 219 · Flow-based policy extraction under critic error

Controlled one-step continuous-action study of FQL-style student learning and IFQL-style candidate ranking. Shared behavior models, analytic perturbations, and frozen fitted critics distinguish objective preference, finite optimization, and true return.

## Latest experiments and report

The December 9 update includes the critical-region and mode-distance study, local mechanism controls (A), frozen fitted critics (C), the five-page revised final report, and a Chinese progress update for Lezhi. The earlier objective-matched controls and training-budget results remain available.

- [Final report PDF](output/pdf/Stats219_Final_Report.pdf)
- [LaTeX source](report/main.tex) and [complete Overleaf ZIP](output/Stats219_Final_Report_Overleaf.zip)
- [Progress update for Lezhi: R Markdown](docs/Stats219_Progress_Update_for_Lezhi_2026-12-09.Rmd) and [single-file HTML reading copy](output/Stats219_Progress_Update_for_Lezhi_2026-12-09.html) (download and open in a browser)
- [A/C interpretation in Chinese](docs/mechanism_learned_results.md), [figures](outputs/mechanism_learned_v1/figures/), and [seed-level results and checks](outputs/mechanism_learned_v1/results/summary/)
- [Critical-region interpretation](docs/critical_region_results.md), [figures](outputs/critical_region_v1/figures/critical_region/), and [seed-level results](outputs/critical_region_v1/results/critical_region/summary/)
- [Student penalty and budget results](docs/actor_budget_results.md), [figures](outputs/actor_budget_v1/figures/actor_budget/), and [seed-level results](outputs/actor_budget_v1/results/actor_budget/summary/)

All follow-up configurations, execution scripts, compressed seed tables, statistical summaries and curated figures are included. Raw training arrays and model checkpoints are reproducible generated artifacts, as in earlier releases. Dated audit files and historical notes describe the state when they were created; the links above identify the current synchronized materials.

## Reproduce on CPU

Run from the project root with the existing Conda environment. Create it with `conda env create -f environment.yml` if needed. The commands below write fresh results under `outputs/reproduction/`.

```sh
export MPLCONFIGDIR="$PWD/outputs/.mpl"
conda run -n stats-219 python -m unittest discover -s tests -v
conda run -n stats-219 python -m scripts.run_experiment smoke --output outputs/reproduction
conda run -n stats-219 python -m scripts.run_experiment pilot --output outputs/reproduction
conda run -n stats-219 python -m scripts.analyze_results pilot --output outputs/reproduction
conda run -n stats-219 python -m scripts.run_experiment formal --output outputs/reproduction
conda run -n stats-219 python -m scripts.analyze_results formal --output outputs/reproduction
conda run -n stats-219 python -m scripts.run_experiment supplement --output outputs/reproduction
conda run -n stats-219 python -m scripts.analyze_results supplement --output outputs/reproduction
conda run -n stats-219 python -m scripts.check_results formal --output outputs/reproduction
conda run -n stats-219 python -m scripts.check_results supplement --output outputs/reproduction
```

Add `--output <directory>` to both commands for a separate run. A repeated run validates its saved configuration and skips completed seeds. A failure is recorded under the phase results directory. Repair the cause and rerun the same command. New runs also reuse the completed condition records within an interrupted seed. The experiment runs serially with one Torch CPU thread.

The repository includes the formal and supplemental run configurations, per-seed summary tables, bootstrap intervals, the policy timing record, and the PDF figures cited in the experiment report. Run the commands above to regenerate the full figures, raw per-seed inputs and condition arrays, and model checkpoints. Checkpoints are CPU state dictionaries. Load `flow.pt` with `VelocityField(hidden)` and actor weights with `OneStepActor(hidden)`, then call `eval()`.

The presentation source and [results summary](Presentation_Materials/results_summary.md) are in `Presentation_Materials/`. Run `conda run -n stats-219 python -m scripts.plot_presentation` to regenerate the two slide-specific figures from the archived formal interval table.

The existing environment plot entry supports `conda run -n stats-219 python -m scripts.plot_environment --seed 0 --output-dir outputs/stage_a`. See [implementation plan](docs/implementation_plan.md) for interfaces, [progress](docs/progress.md) for verification, and [experiment report](experiment_report.md) for results.

## Objective-matched extraction controls

The December 6 extension adds regularized best-of-N and a continuous numerical reference while preserving the original training code. It tests whether teacher regularization explains the observed local stability, and measures how closely the learned actor optimizes the same objective. See the [design](docs/extraction_extension.md), [completed results](docs/extraction_results.md), and [report source](report/main.tex).

```sh
conda run -n stats-219 python -m scripts.run_experiment formal --output outputs/extraction_v1
conda run -n stats-219 python -m scripts.analyze_results formal --output outputs/extraction_v1
conda run -n stats-219 python -m scripts.check_results formal --output outputs/extraction_v1
conda run -n stats-219 python -m scripts.run_extraction --output outputs/extraction_v1
conda run -n stats-219 python -m scripts.analyze_extraction --output outputs/extraction_v1
```

Both original rules are regenerated within this new paired cohort. The committed historical results are preserved. Runtime differences and baseline replication checks are documented with the extension. Full raw arrays and checkpoints remain generated artifacts; summaries, numerical checks, and report figures are retained for review.

## Student penalty and training budgets

The next follow-up removes the explicit teacher penalty from the same student and checks longer guidance trajectories. It reuses the frozen v1 flow, distilled initialization, critic fields and held-out inputs. Guidance checkpoints are 0, 300, 1,200, 6,000 and 12,000 updates for the clean and two representative error conditions; all original strengths have the 1,200-step penalty control. See the [frozen plan](docs/actor_budget_plan.md).

The completed 20-seed study and its interpretation are in the [results analysis](docs/actor_budget_results.md). Following discussion, the final report has been rewritten around explicit regularization, actor training budgets, and the distinction between perturbed performance and baseline-relative sensitivity.

```sh
conda run -n stats-219 python -m scripts.run_actor_budget
conda run -n stats-219 python -m scripts.analyze_actor_budget
conda run -n stats-219 python -m scripts.check_actor_budget_summary
```

Regenerate v1 raw inputs and checkpoints with the preceding commands if they are absent. New artifacts use `outputs/actor_budget_v1/`. Every penalized 1,200-step trajectory is checked against the existing weights and losses. Adam state is continued across budgets, and own-baseline return drops use the clean policy at the same budget.

## Revised final report

The December 9 [report source](report/main.tex) uses the official NeurIPS preprint format, with five main-text pages and a separate reference page. It now connects objective preference, local geometry and true return, incorporating the boundary sweep and completed A/C studies. All direct contrasts use paired seeds within explicitly labeled cohorts. See the [report build instructions](report/README.md) for evidence, runtime versions, and the Overleaf ZIP.

```sh
python report/build_mechanism_assets.py
python report/check_mechanism_assets.py
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The primary export is `output/pdf/Stats219_Final_Report.pdf`; the earlier draft path is updated for compatibility. From the repository root, `python report/package_report.py` rebuilds the self-contained Overleaf source ZIP. No experiment training is needed to compile the included LaTeX assets. The repository includes the new code, curated results, figures, and report. Raw per-group arrays and model weights can be regenerated with the commands above.

A [Chinese teammate progress update](docs/Stats219_Progress_Update_for_Lezhi_2026-12-09.Rmd) separates the midterm paper discussion, the original experiments, and subsequent extensions. Its plot data are embedded, so the R Markdown file can be knitted independently with `rmarkdown` and `knitr`. The [standalone HTML reading copy](output/Stats219_Progress_Update_for_Lezhi_2026-12-09.html) can be downloaded and opened without R.

## Critical-region and mode-distance follow-up

The December 7 follow-up scans alpha by local error height and validates two new mode separations. It also adds objective-reference true returns to the existing training-budget analysis. See the [frozen design](docs/critical_region_plan.md) and [Chinese results analysis](docs/critical_region_results.md). The December 9 local report revision incorporates these results after discussion.

The dense scan covers 11 alpha values, 13 error heights, three geometries and all 20 paired seeds. Students use a predefined five-alpha/four-height slice at 1,200 guidance updates. New geometries retrain the flow and distilled initialization with fixed reward/error widths and matched data/random streams. The 80 existing original-geometry conditions are reused exactly; 1,120 guided student fits are new.

Run the following sequentially from the repository root:

```sh
conda run -n stats-219 python -m scripts.run_critical_students
conda run -n stats-219 python -m scripts.check_critical_students
conda run -n stats-219 python -m scripts.run_critical_phase
conda run -n stats-219 python -m scripts.analyze_critical_region
conda run -n stats-219 python -m scripts.analyze_critical_prediction
conda run -n stats-219 python -m scripts.analyze_budget_reference
conda run -n stats-219 python -m scripts.check_critical_summary
```

Artifacts use `outputs/critical_region_v1/`. Raw arrays and model weights remain local generated artifacts; compressed seed-level CSV, summaries, numerical checks and figures are retained. The existing CPU environment and actual runtime versions remain as documented in `report/README.md`; dependencies were not changed. Use the serial entry above. If distributing seeds across processes, initialize one process first and stagger subsequent starts because the shared manifest uses a fixed temporary filename.

The center threshold is exact for two center scores and is tested as an approximation to actual extraction. The classifier assessment retains near-boundary exclusions, finite-candidate deviations and censored switching intervals. Objective-reference true return is separate from its critic objective. These local results are incorporated in the revised report; the local revision does not automatically push or publish them.

## Mechanism controls and frozen learned critics

The December 7 follow-up runs A and a small C. B is excluded. The [frozen plan](docs/mechanism_learned_plan.md) specifies inputs, settings and limits. The [Chinese results analysis](docs/mechanism_learned_results.md) reports the completed experiments, including the strong performance of ranking under fitted critic errors. The December 9 report revision incorporates these results as mechanism evidence and a boundary test.

A uses the same 20 seeds, three geometries and paired distilled initial actions. It compares independent scalar PG/Adam with saved neural trajectories. A separate original-geometry intervention matches the two mode-center scores while changing the landscape, with 20 new neural trajectories. C fits 20 reward-regression critics across ten seeds and two nested sample sizes, freezes them, and runs 40 neural extraction trajectories plus independent action controls. There is no injected peak in C and no outcome-based seed/checkpoint selection.

After regenerating the preceding source runs if absent, execute sequentially from the repository root in the existing NumPy/Torch/Matplotlib environment:

```sh
python -m scripts.run_mechanism
python -m scripts.run_learned_critic
python -m scripts.check_mechanism_learned
python -m scripts.analyze_mechanism_learned
python -m scripts.analyze_learned_diagnostics
python -m scripts.check_mechanism_summary
```

Local execution used `/opt/anaconda3/envs/portfolio_allocation_rl/bin/python`, one CPU thread, and the versions listed in the results analysis. No environment dependencies were changed. Training settings and source hashes are frozen in `mechanism_config.py` and the run manifests. Repeated entry validates settings and skips completed cases. If splitting C across processes, initialize the shared manifest first and use disjoint seed lists.

Artifacts use `outputs/mechanism_learned_v1/`. Curated seed tables, summaries, audits and scientific plots are retained; raw arrays and checkpoints remain local generated artifacts. Independent action steps and neural updates do not have equal compute or parameter units. The broad-landscape intervention does not preserve all action rankings. C is still a one-step fitted-critic validation and does not establish a general ranking between complete FQL and IFQL algorithms.
