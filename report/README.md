# Final report

Rewritten on December 7, 2026 after discussion with Haibei. The report studies how explicit teacher regularization and actor training budget affect flow-based policy extraction performance and sensitivity to critic error. It presents a paired extraction-rule-by-penalty comparison, training trajectories, and the distinction between actual perturbed return and a drop from a clean baseline. These are controlled empirical contributions, not a new RL algorithm or a complete FQL/IFQL benchmark.

The official NeurIPS 2025 preprint style is retained, with its original fonts and margins and a course-specific first-page notice. Main text occupies five pages. References begin on page six and are excluded from the course limit. Figures are vector PDFs with text sized for the report width.

## Read or use Overleaf

The primary PDF is `output/pdf/Stats219_Final_Report.pdf` in the repository. The previous `Stats219_Final_Report_Draft.pdf` path is updated to the same bytes for compatibility.

Upload `output/Stats219_Final_Report_Overleaf.zip` to Overleaf, select `main.tex`, and compile with pdfLaTeX. The ZIP contains exactly the required LaTeX, style, figures, generated values/tables, and provenance. It requires no Python or raw experimental data to compile. It does not contain old report assets or presentation material.

## Data cohort and interpretation

All main-text results use `outputs/actor_budget_v1/results/actor_budget/summary/`, paired with the regenerated `outputs/extraction_v1/` flow and distilled initialization. The 260 penalized trajectories reproduce their original 1,200-step weights, losses, and actions exactly. Within-cohort student and selector returns also match 840 corresponding earlier summary values. Archived historical results under `outputs/results/` are retained for replication and are not mixed into the revised report.

Primary performance is true return J. Sensitivity L uses the same alpha and guidance budget for its clean baseline. Objective gaps G use the respective alpha's own continuous reference. Direct paired contrasts test differences in penalty effects between rules and budgets. The drop-change decomposition is an accounting identity, not a theoretical novelty claim. The report retains the synthetic-task, fixed-critic, numerical-reference, and teacher-initialization limitations.

## Regenerate report assets

From the repository root, after the experiment summaries have been generated:

```sh
MPLCONFIGDIR=/tmp/stats219-report-mpl conda run -n stats-219 python report/build_budget_assets.py
```

This does not train models. It invokes the independent summary checker, which recomputes all 5,280 existing estimates and their pointwise paired bootstrap intervals from 6,400 seed/subgroup records. It checks same-budget baseline arithmetic and training-change counts. The builder verifies 840 earlier within-cohort values, computes additional direct interactions from complete paired seeds, and generates the current macros, tables, and two report-sized vector figures. Source SHA-256 hashes, bootstrap settings, and all generated report estimates are recorded in `generated/budget_provenance.json`.

`build_assets.py` and `build_extension_assets.py` remain as historical builders for the earlier report. Their generated assets are not inputs to the revised main document. Full raw inputs and model weights are local generated artifacts; see the root README to regenerate them if starting from summary-only repository contents.

The requested `stats-219` environment was not installed on the review machine. Actual local experiment and asset generation used the unmodified `/opt/anaconda3/envs/portfolio_allocation_rl/bin/python` environment: Python 3.12.13, PyTorch 2.10.0, NumPy 2.4.4, and Matplotlib 3.10.9. There was no new training during the report rewrite. The experiment's existing 17 tests and full raw/checkpoint audits passed in the preceding stage.

## Compile and package

Compile from this `report/` directory so the style and generated inputs resolve:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

To recreate the download paths, copy the compiled PDF into `output/pdf/Stats219_Final_Report.pdf` and the compatibility `Stats219_Final_Report_Draft.pdf`. From the repository root, package the self-contained source with:

```sh
python report/package_report.py
```

Local TeX Live and the desktop editor's compiler are both used for verification. The final exported PDF is rendered and visually inspected page by page. Page-count and LaTeX log checks confirm five body pages, a separate reference page, no overflow warnings, and no unresolved references. The repository includes the revised report and the student penalty/budget follow-up. Raw experiment arrays and model checkpoints remain locally generated artifacts.

## Template source

`neurips_2025.sty` is unchanged from the official [NeurIPS 2025 style archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip). Its SHA-256 is `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`. The style is a formatting resource, not a claim of conference submission.
