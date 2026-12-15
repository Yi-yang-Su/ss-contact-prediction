
"""Render the independently verified nine-cohort, three-seed Fig. S5 matrix."""
from argparse import ArgumentParser
from csv import DictReader, DictWriter
from pathlib import Path
import hashlib
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import sys
import pymupdf
build = Path(__file__).resolve().parent
if build.name != 'build':
    build = Path(__file__).resolve().parents[3]/'build'
sys.path.insert(0,str(build))
from draw_submission_comparisons import audit

ROUTES = ('D01','E11','I02')
SEEDS = ('123','2024','3407')
NAME = 'FigS5_seed_dataset_heatmap'

_ROOT = Path(__file__).resolve().parents[2]

def source_path(value):
    p = (_ROOT/value).resolve(strict=True)
    if not p.is_relative_to(_ROOT):
        raise ValueError('Input outside release tree')
    return p

def pin(value):
    p = source_path(value)
    return dict(path=p.relative_to(_ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def table(ref):
    assert pin(ref['path'])==ref
    with source_path(ref['path']).open(encoding='utf-8-sig',newline='') as f:
        return list(enumerate(DictReader(f,delimiter='\t'),2))

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--verified-preview-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    packet=json.loads(args.verified_preview_receipt.read_bytes())
    ref,=[x for x in packet['outputs'] if Path(x['path']).name=='Figure_S5_actual_matrix_support.tsv']
    src=table(ref)
    look={(r['cohort'],r['route'],r['seed']):(n,r) for n,r in src}
    cohorts={r['cohort']:r['cohort_label'] for _,r in src}
    assert len(cohorts)==9 and len(look)==len(src)==81
    trace=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'figs5-seed-dataset-heatmap'})
    fig=plt.figure(figsize=(7.05,5.65))
    grid=fig.add_gridspec(2,3,left=.155,right=.879,top=.93,bottom=.07,hspace=.34,wspace=.20)
    for y,(name,metric,colormap,candidates) in enumerate((
        ('A','SS5_F1','Blues',ROUTES),('B','long_AP','YlOrBr',ROUTES[1:]),
    )):
        all_values=[float(r[metric]) for _,r in src if r[metric]]
        assert len(all_values)==(81,54)[y]
        norm=Normalize(math.floor(min(all_values)*20)/20,math.ceil(max(all_values)*20)/20)
        for x,route in enumerate(candidates):
            ax=fig.add_subplot(grid[y,x])
            matrix=np.array([[float(look[c,route,s][1][metric]) for s in SEEDS] for c in cohorts])
            mesh=ax.pcolormesh(np.arange(4)-.5,np.arange(10)-.5,matrix,norm=norm,cmap=colormap,
                              edgecolors='white',linewidth=.35)
            ax.set_ylim(8.5,-.5)
            ax.set_title(f'{name}  {route}' if x==0 else route,loc='left')
            ax.set_xticks(range(3),SEEDS)
            ax.set_yticks(range(9),list(cohorts.values()) if x==0 else ['']*9)
            ax.tick_params(length=0,pad=2)
            for j,cohort in enumerate(cohorts):
                for k,seed in enumerate(SEEDS):
                    line,rec=look[cohort,route,seed]
                    value=matrix[j,k]
                    ax.text(k,j,f'{value:.3f}',ha='center',va='center',
                            color='white' if norm(value)>.62 else '#16262d',fontsize=8)
                    trace.append(dict(panel=name,cohort=cohort,route=route,seed=seed,metric=metric,
                        signed_value=rec[metric],display=f'{value:.3f}',source_row=line,
                        source_path=ref['path'],source_sha256=ref['sha256']))
        pos=fig.axes[0 if y==0 else 4].get_position()
        cax=fig.add_axes([.894,pos.y0,.014,pos.height])
        bar=fig.colorbar(mesh,cax=cax,format='%.2f',ticks=MaxNLocator(nbins=4))
        bar.solids.set_rasterized(False)
        bar.ax.tick_params(labelsize=8)
        bar.ax.set_title('SS5 F1' if y==0 else 'Long AP',fontsize=8,loc='left',pad=5)
    note=fig.add_subplot(grid[1,2])
    note.set_axis_off()
    note.text(.02,.87,'D01 has no\ncontact head',va='top',fontsize=9,weight='bold')
    note.text(.02,.59,'Long-range AP uses\nproteins with evaluable\nresidue pairs.',va='top',fontsize=8)
    assert len(trace)==135
    audit(fig,NAME)
    args.output.mkdir(mode=0o700,exist_ok=True)
    fig.savefig(args.output/(NAME+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(args.output/(NAME+'.png'),dpi=600)
    fig.savefig(args.output/(NAME+'.svg'),metadata={'Date':None})
    with pymupdf.open(args.output/(NAME+'.pdf')) as pdf:
        assert not pdf[0].get_image_info() and not pdf[0].get_images()
    with (args.output/(NAME+'_values.tsv')).open('w',encoding='utf-8',newline='') as fp:
        w=DictWriter(fp,fieldnames=list(trace[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(trace)
    print(json.dumps({'layout_audit':'passed','SS5_cells':81,'AP_cells':54,'cohorts':9,'D01_AP_applicable':False}))

if __name__=='__main__':
    main()
