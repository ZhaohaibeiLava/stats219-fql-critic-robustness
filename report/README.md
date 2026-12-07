# Final report working draft

The report uses the official NeurIPS 2025 preprint style with a course-specific first-page notice. Main text is five pages. References start on page six. The source preserves the template's font sizes and margins.

For Overleaf, upload the complete report ZIP and compile `main.tex`. Its figures and generated tables are already included; Python is only needed to regenerate them from the full experiment repository.

`main.tex` includes the archived formal and supplement study, plus the completed December 6 objective-matched extension in Section 5. New comparisons use regenerated baseline models within the same paired cohort. Archived and regenerated results are not pooled.

## Build and check

From the repository root, with NumPy and Matplotlib available:

```sh
MPLCONFIGDIR=/tmp/stats219-report-mpl conda run -n stats-219 python report/build_assets.py
conda run -n stats-219 python report/build_extension_assets.py
```

Then compile from this folder:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The first command recomputes all 840 archived summary means and pointwise paired bootstrap intervals from 840 seed-level rows. The second independently checks 1,848 extension interval estimates from 4,480 seed and teacher-mode records. Both verify baseline arithmetic and build report assets. Neither command trains models. Source input SHA-256 hashes are recorded in `generated/provenance.json` and `generated/extension_provenance.json`. Run the repository's extension analysis first to audit per-group arrays.

`stats-219` was not installed on the review machine. The initial archived-summary check used `/opt/anaconda3/bin/python`. The extension used `/opt/anaconda3/envs/portfolio_allocation_rl/bin/python`, with existing PyTorch 2.10.0, NumPy 2.4.4 and Matplotlib. The environment was not modified. Twelve tests and both sets of raw-array audits pass. Local TeX Live and the Codex compiler compile the report successfully. Its body remains five pages, followed by one reference page.

## Evidence and next experiment

The completed data support a local ranking failure, strength-dependent sensitivity, and a large clean-quality gap. They do not establish intrinsic FQL robustness. The teacher penalty, finite candidate set, and neural optimization differ between the existing methods.

The completed extension adds a candidate selector scored by the same teacher-regularized objective as the actor, plus a one-dimensional numerical approximation to the regularized optimum. It isolates the penalty intervention within ranking and diagnoses actor-reference gaps. The existing sensitivity ablations over alpha, N, and correlation length are not presented as new experiments. See the repository's `docs/extraction_results.md` for interpretations and limitations.

Raw checkpoints and per-group arrays were regenerated under `outputs/extraction_v1/`. Original training implementations and historical results were preserved. The new run retains its own baseline and extension arrays locally; regenerating them is necessary when starting from summary-only repository contents.

## Template source

`neurips_2025.sty` is copied unchanged from the official [NeurIPS 2025 style archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip), linked by the [conference call for papers](https://neurips.cc/Conferences/2025/CallForPapers). It is a formatting resource, not a conference submission claim. The five-page course limit governs this report.
