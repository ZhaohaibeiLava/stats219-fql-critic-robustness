"""Build the revised report from one paired cohort, with checked contrasts.

No models are trained. Legacy report builders remain for historical replication.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/actor_budget_v1/results/actor_budget'
SUMMARY = SOURCE / 'summary'
SEEDS = list(range(1001, 1021))
SCENARIOS = [('local', 0., 'Clean'), ('local', .6, 'Local'), ('smooth', .3, 'Smooth')]
COLORS = {0: '#A8802D', 1: '#075781'}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    # Recompute the existing 5,280 estimates and all baseline identities first.
    subprocess.run([sys.executable, '-m', 'scripts.check_actor_budget_summary'],
                   cwd=ROOT, check=True)
    manifest = json.loads((SOURCE / 'config.json').read_text())
    assert manifest['seeds'] == SEEDS
    assert manifest['study']['alphas'] == [0., 1.]
    rows = read(SUMMARY / 'per_seed.csv')
    lookup = {(int(r['seed']), r['family'], float(r['strength']),
               int(float(r['alpha'])), int(r['steps'])): r
              for r in rows if r['teacher_mode'] == 'all'}
    assert len(lookup) == sum(r['teacher_mode'] == 'all' for r in rows)
    draws = np.random.default_rng(2026).integers(20, size=(10000, 20))

    def values(family, strength, alpha, steps, metric):
        return np.array([float(lookup[s, family, strength, alpha, steps][metric])
                         for s in SEEDS])

    def estimate(v):
        return [float(v.mean()), *np.quantile(v[draws].mean(1), [.025, .975]).tolist()]

    def stats(family, strength, alpha, steps, metric):
        return estimate(values(family, strength, alpha, steps, metric))

    # Verify the entire report cohort against the earlier objective-matched run.
    legacy = ROOT / 'outputs/extraction_v1/results/extraction/summary/per_seed.csv'
    checked_legacy = 0
    for r in read(legacy):
        if r['teacher_mode'] != 'all' or r['method'] not in ('actor', 'ifql', 'regularized'):
            continue
        metric = 'true_return' if r['method'] == 'actor' else 'selector_return'
        alpha = 0 if r['method'] == 'ifql' else 1
        current = lookup[int(r['seed']), r['family'], float(r['strength']), alpha, 1200]
        np.testing.assert_allclose(float(r['true_return']), float(current[metric]),
                                   rtol=0, atol=1e-12)
        checked_legacy += 1

    generated = HERE / 'generated'
    figures = HERE / 'figures'
    generated.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    macros, reported = {}, {}

    def add(name, stat):
        reported[name] = stat
        macros[name] = rf'\ensuremath{{{stat[0]:.4f}}}'
        macros[name + 'CI'] = rf'$[{stat[1]:.4f},\,{stat[2]:.4f}]$'

    for family, strength, condition in SCENARIOS:
        for alpha, suffix in [(0, 'Zero'), (1, 'One')]:
            for steps, budget in [(0, 'Init'), (300, 'Early'), (1200, 'Short'),
                                  (6000, 'Medium'), (12000, 'Long')]:
                for metric, prefix in [('true_return', 'J'), ('objective_gap', 'G'), ('drop', 'L')]:
                    add(prefix + condition + suffix + budget,
                        stats(family, strength, alpha, steps, metric))
            for metric, prefix in [('return_change_1200', 'Gain'),
                                   ('gap_reduction_1200', 'ObjectiveGain'),
                                   ('drop_change_1200', 'DropChange')]:
                add(prefix + condition + suffix,
                    stats(family, strength, alpha, 12000, metric))
        for steps, budget in [(1200, 'Short'), (12000, 'Long')]:
            effect = (values(family, strength, 1, steps, 'true_return') -
                      values(family, strength, 0, steps, 'true_return'))
            add('Penalty' + condition + budget, estimate(effect))
        ranking_effect = (values(family, strength, 1, 1200, 'selector_return') -
                          values(family, strength, 0, 1200, 'selector_return'))
        student_effect = (values(family, strength, 1, 1200, 'true_return') -
                          values(family, strength, 0, 1200, 'true_return'))
        add('RankingPenalty' + condition, estimate(ranking_effect))
        add('RuleInteraction' + condition, estimate(ranking_effect - student_effect))
        budget_effect = (values(family, strength, 1, 12000, 'true_return') -
                         values(family, strength, 0, 12000, 'true_return') - student_effect)
        add('BudgetInteraction' + condition, estimate(budget_effect))

    (generated / 'budget_macros.tex').write_text(''.join(
        f'\\newcommand{{\\{name}}}{{{value}}}\n' for name, value in macros.items()))

    table = [r'\begin{tabular}{llrrr}', r'\toprule',
             r'Extraction rule & $\alpha$ & Clean & Local $\delta=.6$ & Smooth $\sigma=.3$ \\',
             r'\midrule']
    for label, metric in [('Student', 'true_return'), ('Candidate ranking', 'selector_return')]:
        for alpha in (0, 1):
            means = [stats(f, t, alpha, 1200, metric)[0] for f, t, _ in SCENARIOS]
            table.append(f'{label} & {alpha} & ' + ' & '.join(f'{v:.4f}' for v in means) + r' \\')
    table += [r'\bottomrule', r'\end{tabular}']
    (generated / 'factorial_table.tex').write_text('\n'.join(table) + '\n')

    table = [r'\begin{tabular}{llrr}', r'\toprule',
             r'$\alpha$ & Critic & $\Delta J$ [95\% interval] & $\Delta F$ [95\% interval] \\',
             r'\midrule']
    for alpha in (0, 1):
        for family, strength, label in SCENARIOS:
            entries = []
            for metric in ('return_change_1200', 'gap_reduction_1200'):
                m, lo, hi = stats(family, strength, alpha, 12000, metric)
                entries.append(f'{m:.4f} [{lo:.4f}, {hi:.4f}]')
            table.append(f'{alpha} & {label} & ' + ' & '.join(entries) + r' \\')
    table += [r'\bottomrule', r'\end{tabular}']
    (generated / 'training_changes_table.tex').write_text('\n'.join(table) + '\n')

    # Report-sized vector plots avoid shrinking nine-inch source plots to unreadable type.
    plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'legend.fontsize': 8,
                         'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})

    def draw(ax, x, estimates, color, style='-', label=None):
        y, lower, upper = np.array(estimates).T
        ax.plot(x, y, color=color, ls=style, lw=1.3, marker='o', ms=2.4, label=label)
        ax.fill_between(x, lower, upper, color=color, alpha=.10, lw=0)
        ax.grid(axis='y', alpha=.15)

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), sharey=True, layout='constrained')
    for ax, family in zip(axes, ['local', 'smooth']):
        strengths = sorted({float(r['strength']) for r in rows if r['family'] == family})
        for alpha in (0, 1):
            for metric, label, style in [('true_return', 'Student', '-'),
                                         ('selector_return', 'Ranking', '--')]:
                draw(ax, strengths, [stats(family, t, alpha, 1200, metric) for t in strengths],
                     COLORS[alpha], style, rf'{label}, $\alpha={alpha}$')
        ax.set(title='Local overestimation' if family == 'local' else 'Smooth random error',
               xlabel=r'Peak height $\delta$' if family == 'local' else r'Error SD $\sigma$')
    axes[0].set_ylabel('True return')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
    fig.savefig(figures / 'factorial_controls.pdf', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.25), sharex=True, layout='constrained')
    steps = [0, 300, 1200, 6000, 12000]
    titles = ['Clean critic', r'Local: $\delta=0.6$', r'Smooth: $\sigma=0.3$']
    for col, ((family, strength, _), title) in enumerate(zip(SCENARIOS, titles)):
        for row, metric in enumerate(['true_return', 'objective_gap']):
            ax = axes[row, col]
            for alpha in (0, 1):
                draw(ax, steps, [stats(family, strength, alpha, t, metric) for t in steps],
                     COLORS[alpha], label=rf'$\alpha={alpha}$')
            ax.set_xscale('symlog', linthresh=300, linscale=.6)
            ax.set_xticks([0, 1200, 12000], ['0', '1.2k', '12k'])
            ax.set_xticks([300, 6000], minor=True)
            ax.tick_params(axis='x', labelsize=7)
            if row == 0:
                ax.set_title(title)
                ax.set_ylim(.47, 1.035)
            else:
                ax.set_xlabel('Guidance updates', fontsize=8)
                ax.set_ylim(bottom=0)
            if col == 0:
                ax.set_ylabel('True return' if row == 0 else 'Own-objective gap')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
    fig.savefig(figures / 'training_budgets.pdf', bbox_inches='tight')
    plt.close(fig)

    sources = [SOURCE / 'config.json', legacy, *sorted(SUMMARY.glob('*.csv')),
               SUMMARY / 'audit.json', SUMMARY / 'independent_check.json']
    provenance = {'cohort': 'actor_budget_v1; paired with extraction_v1',
                  'checked_existing_estimates': 5280,
                  'legacy_cohort_matches': checked_legacy,
                  'bootstrap_seed': 2026, 'resamples': 10000,
                  'reported_estimates': reported,
                  'sources': [{'path': str(p.relative_to(ROOT)),
                               'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                              for p in sources]}
    (generated / 'budget_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'PASS: report uses one paired cohort; {checked_legacy} legacy values match; '
          f'{len(reported)} report estimates generated, including direct interactions.')


if __name__ == '__main__':
    main()
