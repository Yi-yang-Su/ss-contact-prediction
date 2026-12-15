
"""Render the four Fig. S10 empirical distributions with their source-bound values."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, DictWriter
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from draw_submission_comparisons import audit

COHORTS = {'pdb_timesplit_2025_02_nr25': 'Frozen PDB', 'cameo_timesplit_2025_02_nr25': 'Frozen CAMEO'}
RANGES = {'Short': '#474b75', 'Medium': '#06745c', 'Long': '#b45617'}
SEEDS = {'123': '-', '2024': '--', '3407': ':'}
NAME = 'FigS10_full_distributions'
FIELDS = ('panel','cohort','series','seed','kind','delta','prob_before','prob_after','n_targets',
          'ties','cumulative_before','cumulative_after','percentile','source_row','source_path','source_sha256')


_ROOT = Path(__file__).resolve().parents[2]

def source_path(value):
    p = (_ROOT/value).resolve(strict=True)
    if not p.is_relative_to(_ROOT):
        raise ValueError('Input outside release tree')
    return p

def pin(value):
    p = source_path(value)
    return dict(path=p.relative_to(_ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def read(ref):
    assert pin(ref['path']) == ref
    with source_path(ref['path']).open(encoding='utf-8-sig', newline='') as file:
        return list(enumerate(DictReader(file, delimiter='\t'), 2))


def grouped(ref):
    result = defaultdict(list)
    for line, row in read(ref):
        assert row['scope'] == 'common_evaluable_proteins'
        result[row['cohort'], row['range'], row['seed']].append((line, row))
    return result


def trace_steps(ax, found, panel, source, color, style, bounds, trace):
    pairs = [(float(row['delta']), float(row['prob_after'])) for _, row in found]
    assert pairs == sorted(pairs) and pairs[0][0] >= bounds[0] and pairs[-1][0] <= bounds[1]
    seen = 0
    for line, row in found:
        assert int(row['cumulative_before']) == seen
        seen += int(row['ties_at_delta'])
        assert int(row['cumulative_after']) == seen
        trace.append(dict(panel=panel, cohort=row['cohort'], series=row['range'], seed=row['seed'], kind='ECDF_step',
                          delta=row['delta'], prob_before=row['prob_before'], prob_after=row['prob_after'],
                          n_targets=row['n_proteins'], ties=row['ties_at_delta'], cumulative_before=row['cumulative_before'],
                          cumulative_after=row['cumulative_after'], source_row=line, source_path=source['path'], source_sha256=source['sha256']))
    assert seen == int(found[0][1]['n_proteins'])
    assert pairs[-1][1] == 1
    xs, ys = zip(*([(bounds[0],0)] + pairs + [(bounds[1],1)]))
    curve, = ax.step(xs, ys, where='post', color=color, linestyle=style, linewidth=1)
    assert list(curve.get_xdata()) == list(xs) and list(curve.get_ydata()) == list(ys)


def run(receipt, target):
    proof = json.loads(receipt.read_bytes())
    refs = {Path(x['path']).name: x for x in proof['outputs']}
    ap = refs['FigureS10_AB_current_contact_AP_full_axis.tsv']
    ss = refs['FigureS10_CD_current_SS5_accuracy_steps.tsv']
    quant = refs['FigureS10_CD_current_SS5_percentile_candidates.tsv']
    a, b = grouped(ap), grouped(ss)
    assert len(a) == 18 and len(b) == 2
    q = defaultdict(list)
    for line, row in read(quant):
        q[row['cohort'], row['percentile']].append((line,row))
    assert len(q) == 6
    limit = max(abs(float(row['delta'])) for curve in b.values() for _,row in curve)*1.03
    plt.rcParams.update({'font.size':8, 'font.family':'DejaVu Sans', 'pdf.fonttype':42})
    fig, axes = plt.subplots(2,2,figsize=(7.05,4.8))
    fig.subplots_adjust(left=.12,right=.972,bottom=.19,top=.925,wspace=.31,hspace=.59)
    trace = []
    for col,(cohort,title) in enumerate(COHORTS.items()):
        ax = axes[0,col]
        panel = 'AB'[col]
        for range_, color in RANGES.items():
            for seed, style in SEEDS.items():
                trace_steps(ax,a[cohort,range_,seed],panel,ap,color,style,(-1,1),trace)
        ax.set_xlim(-1,1)
        ax.set_xticks([-1,-.5,0,.5,1])
        ax.set_title(f'{panel}  {title}',loc='left')
        ax.set_xlabel('Within-protein ΔAP (I02 − E11)')
        lower = axes[1,col]
        panel = 'CD'[col]
        matched, = [r for k,r in b.items() if k[0] == cohort]
        trace_steps(lower,matched,panel,ss,'#474b75','-',(-limit,limit),trace)
        lower.set_xlim(-limit,limit)
        lower.xaxis.set_major_locator(MaxNLocator(nbins=4))
        lower.set_title(f'{panel}  {title}',loc='left')
        lower.set_xlabel('Within-protein ΔSS5 accuracy (I02 − D01)')
        for pct in ('10','50','90'):
            records=q[cohort,pct]
            line, row=records[0]
            x=row['interpolated_delta']
            assert all(r['interpolated_delta']==x for _,r in records)
            y=float(pct)/100
            lower.plot(float(x),y,marker='o',markersize=4,markerfacecolor='white',markeredgecolor='#474b75',zorder=4)
            trace.append(dict(panel=panel,cohort=cohort,series='SS5_accuracy',seed='equal_mean_of_three_seed_differences',
                              kind='interpolated_quantile',delta=x,prob_after=y,percentile=pct,
                              source_row=','.join(str(n) for n,_ in records),source_path=quant['path'],source_sha256=quant['sha256']))
        for row_ax in (ax,lower):
            row_ax.set_ylim(0,1.02); row_ax.set_yticks([0,.25,.5,.75,1])
            row_ax.axvline(0,color='#a7aeb6',linewidth=.65,zorder=0)
            row_ax.grid(axis='y',linewidth=.55,color='#e4e7eb')
            if col == 0: row_ax.set_ylabel('Empirical cumulative proportion')
    handles=[Line2D([],[],color=color,label=label,lw=1.2) for label,color in RANGES.items()]
    handles.extend(Line2D([],[],color='#343940',linestyle=style,label=f'Seed {seed}') for seed,style in SEEDS.items())
    handles.append(Line2D([],[],marker='o',markerfacecolor='white',color='#474b75',linestyle='none',label='P10, P50, P90'))
    fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,fontsize=8)
    audit(fig,NAME)
    target.mkdir(mode=0o700)
    fig.savefig(target/(NAME+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(target/(NAME+'.png'),dpi=300)
    with (target/(NAME+'_values.tsv')).open('x',encoding='utf-8',newline='') as f:
        writer=DictWriter(f,delimiter='\t',fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(trace)
    print(json.dumps({'layout_audit':'passed','contact_curves':len(a),'accuracy_curves':len(b),'audited_rows':len(trace)}))


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source-receipt',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.source_receipt,a.output)
