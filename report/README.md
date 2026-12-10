# Final report

Rewritten on December 9, 2026 after discussion with Haibei. The report connects objective preference, local optimization, and true return in flow-based policy extraction under critic error. Its three empirical contributions are objective-aligned penalty controls and a mode-distance prediction, local mechanism controls (A), and a boundary test with frozen fitted critics (C). This is a controlled scalar-bandit study, not a new algorithm or a complete FQL/IFQL benchmark.

The official NeurIPS 2025 preprint style is unchanged. The PDF has five body pages and one reference page, with the original style's fonts and margins. Three report-sized vector figures use muted blue, gray and gold.

## Read or use Overleaf

The primary export is `output/pdf/Stats219_Final_Report.pdf`. The compatibility path `Stats219_Final_Report_Draft.pdf` contains the same bytes. The previous report and its source ZIP are preserved locally under `output/archive/2026-12-07/`.

Upload `output/Stats219_Final_Report_Overleaf.zip` to Overleaf, select `main.tex`, and use pdfLaTeX. The ZIP contains the exact compilation dependencies: LaTeX, references, unchanged style, referenced figures and table, generated values, and report provenance/checks. It does not require Python or model weights. It excludes historical assets and full experiment data. The project repository holds the training scripts and complete seed tables; this local rewrite does not itself publish or submit anything.

## Evidence and comparison scope

The original controls and budgets use 20 seeds with 2,000 evaluation groups per state. The critical-region study uses the same seed count and group size; the changed geometries refit the flow and distilled initialization. A uses all 20 seeds and the first 256 groups; C uses seeds 1001 through 1010 and the first 256 groups. C fits two nested critic datasets, 100/1,000 samples per state, while keeping the original full-data flow fixed. Every direct effect uses complete paired seeds within its own cohort.

G measures the gap to the condition's own extraction objective. D is method return minus that reference's true return and can have either sign. The narrow synthetic condition has positive student D, while unpenalized fitted-critic C has negative D. The broad-landscape intervention matches two center scores and the preferred global mode; it changes the rest of the curve and does not identify a gradient-only causal effect. C retains reliable ranking and an anchoring cost. The report also retains the smooth-error penalty cost, the baseline-drop distinction, and slow/neural-crossing counterexamples.

## Rebuild figures and verify estimates

After generating the source summaries, run from the repository root:

```sh
python report/build_mechanism_assets.py
python report/check_mechanism_assets.py
```

The builder verifies source hashes against the independent audits for the budget, boundary and A/C studies. It generates 49 estimates with pointwise bootstrap intervals, a factorial table, a supporting boundary table, three report-sized figures, and `generated/mechanism_provenance.json`. Only the factorial table is included in the PDF; the prediction is shown directly in the boundary figure and text.

The separate checker reconstructs all 49 estimates from complete seed rows, including the new signed reference-return contrasts. It also checks 12 factorial cells, three equal-seed-weighted median threshold predictions, and six switching brackets. Results are recorded in `generated/mechanism_check.json`. Bootstrap settings are 10,000 resamples and seed 2026. Source experiment arrays, weights and configurations are unchanged; this rewrite runs no training.

The requested `stats-219` Conda environment is absent on this machine. Actual local asset generation uses the existing `/opt/anaconda3/envs/portfolio_allocation_rl/bin/python`: Python 3.12.13, Torch 2.10.0, NumPy 2.4.4, Matplotlib 3.10.9. Dependencies are unchanged. Historical builders remain available but are not inputs to the current main document.

## Compile, export and package

From this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Copy `main.pdf` to the primary and compatibility export paths. From the repository root:

```sh
python report/package_report.py
```

The exported PDF is rendered and visually checked on all six pages. Final checks cover page count, references beginning on page six, unchanged style hash, unresolved references, overflow, and an isolated compilation of the extracted Overleaf ZIP. Report checks and dependency hashes are saved in `generated/report_validation.json` and included in the source package.

## Template source

`neurips_2025.sty` remains unchanged from the official [NeurIPS 2025 style archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip). Its SHA-256 is `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`. The style does not imply a conference submission.
