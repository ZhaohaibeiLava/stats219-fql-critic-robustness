"""Independently check extension inference and build its LaTeX assets."""
import csv
import hashlib
import json
from pathlib import Path
from shutil import copy2

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT/'outputs/extraction_v1/results/extraction/summary'


def read(name):
    with (SOURCE/name).open() as f:
        return list(csv.DictReader(f))


def key(row):
    return (row['family'],float(row['strength']),row['method'],row['teacher_mode'])


rows = read('per_seed.csv')
intervals = read('intervals.csv')
groups = {}
lookup = {}
for row in rows:
    groups.setdefault(key(row), []).append(row)
    k = (int(row['seed']), *key(row))
    assert k not in lookup
    lookup[k] = row
for (seed,family,strength,method,mode),row in lookup.items():
    baseline=lookup[(seed,family,0,method,mode)]
    np.testing.assert_allclose(float(baseline['true_return'])-float(row['true_return']),
                               float(row['drop']),rtol=0,atol=1e-12)
draws=np.random.default_rng(2026).integers(20,size=(10000,20))
index={}
for row in intervals:
    members=sorted(groups[key(row)],key=lambda r:int(r['seed']))
    assert [int(r['seed']) for r in members]==list(range(1001,1021))
    values=np.array([float(r[row['metric']]) for r in members])
    expected=[values.mean(),*np.percentile(values[draws].mean(1),[2.5,97.5])]
    np.testing.assert_allclose(expected,[float(row[k]) for k in ['mean','lower','upper']],
                               rtol=0,atol=2e-12)
    index[(*key(row),row['metric'])]=tuple(expected)

contrasts=read('contrasts.csv')
contrast_rows=read('contrasts_per_seed.csv')
for row in contrasts:
    members=sorted([r for r in contrast_rows if r['family']==row['family'] and
                    float(r['strength'])==float(row['strength'])],key=lambda r:int(r['seed']))
    values=np.array([float(r[row['metric']]) for r in members])
    expected=[values.mean(),*np.percentile(values[draws].mean(1),[2.5,97.5])]
    np.testing.assert_allclose(expected,[float(row[k]) for k in ['mean','lower','upper']],
                               rtol=0,atol=2e-12)

def stat(method,family,strength,metric,mode='all'):
    return index[(family,strength,method,mode,metric)]

macros={}
names={'actor':'Actor','ifql':'IFQL','regularized':'Reg','reference':'Ref'}
for method,label in names.items():
    for family,strength,condition in [('local',0,'Clean'),('local',.6,'Local'),('smooth',.3,'Smooth')]:
        for metric,short in [('true_return','Return'),('drop','Drop'),('objective_gap','Gap')]:
            macros[f'Ext{label}{condition}{short}']=f'{stat(method,family,strength,metric)[0]:.4f}'
for row in contrasts:
    if row['metric']=='ifql_minus_regularized' and (row['family'],float(row['strength'])) in [('local',.6),('smooth',.3)]:
        label='Local' if row['family']=='local' else 'Smooth'
        macros[f'ExtTeacher{label}Effect']=f'{float(row["mean"]):.4f}'
        macros[f'ExtTeacher{label}Interval']=f'$[{float(row["lower"]):.4f},{float(row["upper"]):.4f}]$'

table=[r'\begin{tabular}{lrrrr}',r'\toprule',
       r'Rule & Clean $J$ & $L(\delta=.6)$ & $L(\sigma=.3)$ & $G(\delta=.6)$ \\',r'\midrule']
for method,label in [('actor','Actor'),('ifql','Selection'),
                     ('regularized','Regularized selection'),('reference','Continuous reference')]:
    values=[stat(method,f,t,m)[0] for f,t,m in [('local',0,'true_return'),
        ('local',.6,'drop'),('smooth',.3,'drop')]]
    gap='n/a' if method=='ifql' else f'{stat(method,"local",.6,"objective_gap")[0]:.4f}'
    table.append(label+' & '+' & '.join(f'{v:.4f}' for v in values)+f' & {gap} '+r'\\')
table += [r'\bottomrule',r'\end{tabular}']
(HERE/'generated/extension_table.tex').write_text('\n'.join(table)+'\n')
(HERE/'generated/extension_macros.tex').write_text(''.join(
    f'\\newcommand{{\\{name}}}{{{value}}}\n' for name,value in macros.items()))
for name in ['true_return','drop','objective_gap','teacher_modes']:
    copy2(ROOT/f'outputs/extraction_v1/figures/extraction/{name}.pdf',HERE/f'figures/extension_{name}.pdf')
paths=['per_seed.csv','intervals.csv','contrasts.csv','contrasts_per_seed.csv','numerical_checks.csv','audit.json']
provenance=dict(checked_intervals=len(intervals)+len(contrasts),
    seed_rows=len(rows),sources=[dict(path=str((SOURCE/name).relative_to(ROOT)),
    sha256=hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()) for name in paths])
(HERE/'generated/extension_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(f'PASS: {len(rows)} seed rows and {provenance["checked_intervals"]} interval estimates independently checked.')
