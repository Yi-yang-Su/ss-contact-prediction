"""Rebuild the project overview from named publication inputs and recorded cohort selectors."""
from publication_style import prepare_figure
from pathlib import Path
import csv
import json
import sys
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import os
FIGURE = 'PS11'
PROJECT = 'ss_prediction'
def build():
    root = Path(__file__).resolve().parents[2]
    with (root/'figures/values/PS11_values.tsv').open() as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==8
    for row in rows:
        for k in ('support_a','support_b'):
            row[k] = int(row[k])
    figs = Path(os.environ['SI_FIG_OUT'])
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':PROJECT+'-workflow'})
    fig,ax=plt.subplots(figsize=(7.15, 1.70+0.67*len(rows)));ax.set_axis_off()
    ax.set_xlim(0,1);ax.set_ylim(0,len(rows)+1.70)
    stages = ['Freeze split and label scheme', 'Train routes and select checkpoints', 'Score masked residues and pairs', 'Compare proteins, families and seeds']
    for i, step in enumerate(stages):
        x = 0.015 + i * 0.25
        y = len(rows) + .72
        ax.add_patch(FancyBboxPatch((x, y), .212, .76, boxstyle='round,pad=0.005,rounding_size=.026', facecolor='#1f4757', edgecolor='none'))
        ax.text(x+.106, y+.38, textwrap.fill(step, 18), ha='center', va='center', fontsize=8.4, color='white', weight='bold')
        if i < 3:
            ax.annotate('', xy=(x+.245, y+.38), xytext=(x+.214, y+.38), arrowprops={'arrowstyle':'->','lw':1.1,'color':'#345967'})

    for x,title in [(0.02,'EXPERIMENTAL BRANCH'),(0.34,'OBSERVED SUPPORT'),(.64,'ANALYSIS STEP')]:
        ax.text(x,len(rows)+.24,title,fontsize=8.5,weight='bold',color='#193949',va='center')
    for i,r in enumerate(rows):
        y=len(rows)-1-i
        color=['#155d75','#3d7153','#865c2d'][i%3]
        ax.add_patch(FancyBboxPatch((.012,y+.055),.973,.84,boxstyle='round,pad=0.006,rounding_size=0.025',facecolor=('#eff4f4' if i%2==0 else '#faf8f3'),edgecolor='none'))
        ax.text(.026,y+.52,textwrap.fill(r['branch'],24),fontsize=9.0,color=color,weight='bold',va='center')
        ax.text(.34,y+.50,f"{r['support_a']:,} {r['unit_a']}\n{r['support_b']:,} {r['unit_b']}",fontsize=8.8,va='center')
        ax.text(.64,y+.50,textwrap.fill(r['operation'],29),fontsize=8.8,va='center')
    fig.subplots_adjust(left=.01,right=.99,bottom=.015,top=.985)
    for fmt in ('svg','pdf','png'):
        kw={'metadata':{'Date':None}} if fmt=='svg' else {'metadata':{'CreationDate':None,'ModDate':None}} if fmt=='pdf' else {}
        prepare_figure(fig).savefig(figs/(FIGURE+'.'+fmt),dpi=300,**kw)
    plt.close(fig)
if __name__=='__main__':
    build()
