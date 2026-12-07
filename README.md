# Stats 219 · FQL sensitivity to critic error

Controlled one-step continuous-action experiment comparing an FQL-style one-step actor with IFQL-style best-of-N sampling. Both use the same conditional behavior flow and fixed critic perturbations within each seed. True return is evaluated with the analytic environment.

## Latest experiments and report

The December 7 update adds the unpenalized student control, training-budget trajectories, and a revised report on regularization and extraction performance.

- [Results and interpretation in Chinese](docs/actor_budget_results.md)
- [Experiment plan](docs/actor_budget_plan.md) and [configuration](actor_budget_config.py)
- [Result figures](outputs/actor_budget_v1/figures/actor_budget/) and [seed-level results and intervals](outputs/actor_budget_v1/results/actor_budget/summary/)
- [Final report PDF](output/pdf/Stats219_Final_Report.pdf)
- [LaTeX source](report/main.tex) and [complete Overleaf ZIP](output/Stats219_Final_Report_Overleaf.zip)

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

The [report source](report/main.tex) uses the official NeurIPS preprint format, with five main-text pages and a separate reference page. All main figures and comparisons use one regenerated paired cohort. See the [report build instructions](report/README.md) for evidence, runtime versions, and the Overleaf ZIP.

```sh
conda run -n stats-219 python report/build_budget_assets.py
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The primary export is `output/pdf/Stats219_Final_Report.pdf`; the earlier draft path is updated for compatibility. From the repository root, `python report/package_report.py` rebuilds the self-contained Overleaf source ZIP. No experiment training is needed to compile the included LaTeX assets. The repository includes the new code, curated results, figures, and report. Raw per-group arrays and model weights can be regenerated with the commands above.
