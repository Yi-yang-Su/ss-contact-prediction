"""Draw Fig. S4 from the independently verified historical rank table."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,json,hashlib,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from publication_style import ROUTES
from draw_submission_comparisons import audit

_ROOT = Path(__file__).resolve().parents[2]

def source_path(value):
    p = (_ROOT/value).resolve(strict=True)
    if not p.is_relative_to(_ROOT):
        raise ValueError('Input outside release tree')
    return p

def pin(value):
    p = source_path(value)
    return dict(path=p.relative_to(_ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def load(ref):
    assert pin(ref['path'])==ref
    return json.loads(source_path(ref['path']).read_bytes())

def rows(ref):
    assert pin(ref['path'])==ref
    with source_path(ref['path']).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter='\t'))

panels=[
    ("complete_screen","A  Complete P0 screen",110,990,90),
    ("memory_limited_cache_only","B  Memory-limited replay",83,283,63),
]
metrics=[
    ("mean_accuracy","SS accuracy"),
    ("mean_macro_f1","SS macro-F1"),
    ("mean_contact_ap_long_range","Long-range AP"),
    ("joint_score_90_10","Archived 90/10 joint score"),
]
routes={k:(ROUTES[k], marker) for k,marker in zip(("D01","E11","I02"),("o","s","^"))}
route_experiments={
    "next_d01_dora_stage1_small_head":"D01",
    "next_e11_d01_joint_pcgrad_afkl0.03":"E11",
    "next_i02_contact_esm_attention_res2d_triangle_c64_b4":"I02",
}

def prepare():
    rank_rows=rows(rank_ref)
    correlations=independent["different_formula_same_90_candidate_complete_screen"]
    assert len(rows(agreement_ref))==27
    assert [(k,round(correlations[k],2)) for k in ("main","prospective","all_nine")]==[("main",.36),("prospective",.35),("all_nine",.21)]
    result={}
    for population,_,candidates,cells,contact in panels:
        support={}
        for metric,_ in metrics:
            selected=[row for row in rank_rows if row["panel_population"]==population and row["dataset_scope"]=="all" and row["metric"]==metric]
            assert len(selected)==len({x["display_key"] for x in selected})==candidates
            this_support={row["display_key"]:int(row["total_retained_cells"]) for row in selected}
            assert sum(this_support.values())==cells
            assert not support or support==this_support
            support=this_support
            with_values=[row for row in selected if row["score"]]
            expected=candidates if metric in ("mean_accuracy","mean_macro_f1") else contact
            assert len(with_values)==expected
            assert all(int(r["candidates_with_defined_rank"])==expected for r in selected)
            assert all(bool(r["within_panel_rank"])==bool(r["score"]) for r in selected)
            by_score=defaultdict(list)
            for row in with_values:
                by_score[float(row["score"])].append(row)
            first=1
            for value,tied_rows in sorted(by_score.items(),reverse=True):
                rank=first+(len(tied_rows)-1)/2
                first+=len(tied_rows)
                assert math.isfinite(value)
                assert all(float(row["within_panel_rank"])==rank for row in tied_rows)
            result[population,metric]=[dict(
                panel=population,metric=metric,candidate_key=row["display_key"],
                checkpoint_alias=row["checkpoint_alias"],
                highlighted_route=route_experiments.get(row["experiment"],""),
                retained_cells=int(row["total_retained_cells"]),
                cells_for_metric=int(row["evaluated_datasets_for_metric"]),
                score=float(row["score"]) if row["score"] else "",
                rank=float(row["within_panel_rank"]) if row["within_panel_rank"] else "",
            ) for row in selected]
    return result,correlations

def render(result,output):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
    fig,axes=plt.subplots(4,2,figsize=(7.05,5.85))
    fig.subplots_adjust(left=.10,right=.975,bottom=.139,top=.862,hspace=.69,wspace=.31)
    trace=[]
    for col,(population,title,candidates,cells,_) in enumerate(panels):
        for index,(metric,description) in enumerate(metrics):
            ax=axes[index,col]
            chosen=[r for r in result[population,metric] if r["rank"]!=""]
            groups={"Other": [r for r in chosen if not r["highlighted_route"]]}
            groups.update({route:[r for r in chosen if r["highlighted_route"]==route] for route in routes})
            for label,group in groups.items():
                if not group:
                    continue
                color,marker=routes.get(label,("#8794a5","o"))
                coords=[(r["rank"],r["score"]) for r in group]
                marks=ax.scatter([v[0] for v in coords],[v[1] for v in coords],
                    s=11 if label=="Other" else 24,c=color,marker=marker,
                    linewidths=.4,edgecolors="white",alpha=.67 if label=="Other" else .94,
                    zorder=2 if label=="Other" else 3)
                np.testing.assert_array_equal(marks.get_offsets(),coords)
                trace.extend(group)
            ax.set_title(f"{description} (n={len(chosen)})",loc="left",fontweight="semibold",pad=3)
            ax.set_xlim(0,candidates+2)
            ax.set_xticks([1,25,50,75,100] if candidates==110 else [1,20,40,60,80])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="both",length=2,pad=2)
            ax.grid(axis="y",color="#e2e8f0",lw=.7)
            for edge in ("top","right"):
                ax.spines[edge].set_visible(False)
            for edge in ("bottom","left"):
                ax.spines[edge].set_color("#aeb8c5")
            if index==0:
                pos=ax.get_position()
                fig.text(pos.x0,.953,title,fontsize=11,fontweight="bold")
                fig.text(pos.x0,.924,f"{candidates} checkpoint candidates, {cells} cells",fontsize=8.5)
            if index==3:
                ax.set_xlabel("Within-panel rank (1 = highest)")
    handles=[Line2D([],[],color=color,marker=marker,lw=0,label=route,ms=5)
             for route,(color,marker) in routes.items()]
    handles.append(Line2D([],[],color="#8794a5",marker="o",lw=0,label="Other checkpoints",ms=4))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.51,.015),
               ncol=4,frameon=False,columnspacing=2.3)
    audit(fig,"FigS4_candidate_ranks")
    metadata={"Creator":"ss_prediction figure audit","CreationDate":None,"ModDate":None}
    fig.savefig(output/"FigS4_candidate_ranks.pdf",metadata=metadata)
    fig.savefig(output/"FigS4_candidate_ranks.png",dpi=240,metadata={"Software":"ss_prediction figure audit"})
    plt.close(fig)
    assert len(trace)==2*(110+83)+2*(90+63)==692
    return trace

def write_tsv(path,values):
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=values[0].keys(),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-preview-receipt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    global rank_ref,agreement_ref,independent
    proof=load(pin(args.verified_preview_receipt))
    rank_ref,=[x for x in proof['inputs'] if Path(x['path']).name=='Figure_S4_complete_and_memory_limited_panel_rank_sources.tsv']
    agreement_ref,=[x for x in proof['inputs'] if Path(x['path']).name=='FigureS4_rank_correlations_independent_current_source.tsv']
    independent=load(proof['inputs'][2])
    selected,_=prepare()
    args.output.mkdir(mode=0o700)
    trace=render(selected,args.output)
    values=[{**r,'dataset_scope':'all','source_path':rank_ref['path'],'source_sha256':rank_ref['sha256']} for r in trace]
    write_tsv(args.output/'FigS4_candidate_ranks_values.tsv',values)
    print(json.dumps({'layout_audit':'passed','figure_width_in':7.05,'figure_height_in':5.85,'drawn_rank_positions':len(values)}))

if __name__=='__main__':
    main()
