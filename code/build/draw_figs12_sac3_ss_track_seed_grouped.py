"""Render the complete Sac3 secondary-structure tracks from the verified positional TSV."""
import argparse,csv,hashlib,json
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
from publication_style import prepare_figure,INK,EDGE
from draw_submission_comparisons import audit
import pymupdf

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
    assert pin(ref["path"])==ref
    return json.loads(source_path(ref["path"]).read_bytes())

def rows(ref):
    assert pin(ref["path"])==ref
    with source_path(ref["path"]).open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f,delimiter="\t"))

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--verified-preview-receipt",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
proof=load(pin(args.verified_preview_receipt))
track,=[x for x in proof["inputs"] if Path(x["path"]).name=="Sac3_FigS12_current_12_track_coverage.tsv"]
track3,=[x for x in proof["inputs"] if Path(x["path"]).name=="sac3_8u8d_ss_track.tsv"]
fig=load(proof["inputs"][2])
meta={"CreationDate":None,"ModDate":None}
png_meta={"Software":"ss_prediction server publication review"}
raw=rows(track)
partial={int(x["position1"]):x for x in rows(track3)}
routes=("D01","E11","I02","No-CRF")
seeds=("123","2024","3407")
nt=497
group=defaultdict(dict)
truth={}
for r in raw:
    j=int(r["one_based_position"])
    truth_pos=(r["truth_SS5"],int(r["truth_valid"]),j)
    assert r["target_id"]=="8U8D_A" and r["cohort"]=="cameo_timesplit_2025_02_nr25"
    assert truth.setdefault(j,truth_pos)==truth_pos
    assert r["prediction_SS5"] in "HEGTC" and len(r["prediction_SS5"])==1
    assert j not in group[r["route"],r["seed"]]
    assert r["correct_SS5"]==(str(int(r["prediction_SS5"]==r["truth_SS5"])) if truth_pos[1] else "")
    assert partial[j]["label_valid"]==r["truth_valid"]
    if r["seed"]=="123" and r["route"]!="No-CRF":
        assert partial[j][r["route"]+"_seed123_SS5"]==r["prediction_SS5"]
    group[r["route"],r["seed"]][j]=r["prediction_SS5"]
order=range(1,nt+1)
assert len(raw)==5964 and len(group)==12 and len(truth)==nt
assert all(set(order)==set(x) for x in group.values())
assert sum(t[1] for t in truth.values())==447 and all(t[0] in ("H","E","G","T","C","") for t in truth.values())
truth_track=[(truth[j][0] if truth[j][1] else "?") for j in order]
state=[]
errors=[]
pnames=[]
position_table=[dict(position=j,residue=truth[j][2],truth_valid=truth[j][1],truth_SS5=truth[j][0]) for j in order]
for route in routes:
    base=[]
    for seed in seeds:
        pred=group[route,seed]
        name=f"{route} {seed}"
        base.append(pred)
        fit,={r["model"] for r in raw if r["route"]==route and r["seed"]==seed}
        assert sum(pred[j]==truth[j][0] for j in order if truth[j][1])==fig["SS5_correct"][fit]
    a=[sum(p[j]!=truth[j][0] for p in base) if truth[j][1] else -1 for j in order]
    errors.append(a)
    for row,v in zip(position_table,a,strict=True):
        row[route+"_errors_across_3_seeds"]=v if v>=0 else ""
for seed in seeds:
    state.append(truth_track)
    pnames.append("DSSP")
    for route in routes:
        state.append([group[route,seed][j] for j in order])
        pnames.append(f"{route} {seed}")
colors={"H":"#376C9E","E":"#D68225","G":"#945095","T":"#148F83","C":"#DEE6EB","?":"#6C727C"}
error_colors={0:"#F0ECF1",1:"#D2B4CB",2:"#A46596",3:"#67285F",-1:"#6C727C"}
def save(obj,folder,stem):
    prepare_figure(obj,minimum_text_size=8.0)
    obj.set_size_inches(7.05,6.0,forward=True)
    for ax in obj.axes:
        ax.tick_params(axis="y",labelsize=8.0)
    audit(obj,stem)
    obj.canvas.draw()
    obj.savefig(folder/(stem+".pdf"),metadata=meta)
    obj.savefig(folder/(stem+".png"),metadata=png_meta,dpi=300)
def segments(ax,matrix,colors,start,stop):
    for y,row in enumerate(matrix):
        cells=[]
        labels=[]
        previous=row[start-1]
        i=start
        for j in range(start+1,stop+2):
            if j<=stop and row[j-1]==previous:continue
            cells.append(Rectangle((i-.5,y-.5),j-i,1))
            labels.append(colors[previous])
            if j<=stop:
                i=j
                previous=row[j-1]
        ax.add_collection(PatchCollection(cells,facecolor=labels,edgecolor="none",antialiased=False))
    ax.set_xlim(start-.5,stop+.5)
    ax.set_ylim(len(matrix)-.5,-.5)
    ax.grid(False)
def make_s12():
    result=plt.figure(figsize=(7.05,6.0),facecolor="white")
    axes=[]
    result.text(.04,.981,"Sac3 secondary structure and residue-level prediction errors",fontsize=13,weight="bold",color=INK,va="top")
    result.text(.04,.950,"CAMEO 8U8D_A · 497 residues · 447 with DSSP labels",fontsize=9,color=INK,va="top")
    for k,(start,stop) in enumerate(((1,249),(250,497))):
        y=.897-k*.423
        ax=result.add_axes([.16,y-.288,.81,.288])
        segments(ax,state,colors,start,stop)
        result.text(.035,y+.008,f"{start}–{stop}",fontsize=9,weight="bold",color=INK)
        ax.set_yticks(range(15),labels=pnames)
        ax.tick_params(axis="both",length=0,pad=3,labelsize=8)
        ax.set_xticks([])
        for s in (4.5,9.5):ax.axhline(s,color="white",lw=.45)
        e=result.add_axes([.16,y-.374,.81,.083],sharex=ax)
        segments(e,errors,error_colors,start,stop)
        e.set_yticks(range(4),labels=routes)
        e.tick_params(axis="y",length=0,pad=3,labelsize=8)
        ticks=sorted({start,stop,*[j for j in range(50,nt,50) if start+10<j<stop-10]})
        e.set_xticks(ticks)
        ax.tick_params(axis="x",labelbottom=False)
        e.tick_params(axis="x",length=2,pad=2,labelsize=8)
        for a in (ax,e):
            for sp in a.spines.values():sp.set_color(EDGE);sp.set_linewidth(.42)
        axes.append((ax,e,start,stop))
    handles=[Rectangle((0,0),1,1,fc=v,label=("No DSSP label" if k=="?" else k)) for k,v in colors.items()]
    result.legend(handles=handles,loc="lower left",bbox_to_anchor=(.145,.026),ncol=6,frameon=False,fontsize=8,
                  handletextpad=.35,columnspacing=.95)
    err=[Rectangle((0,0),1,1,fc=error_colors[v],label=str(v)) for v in range(4)]
    result.text(.04,.020,"Errors across 3 seeds",fontsize=8,color=INK)
    result.legend(handles=err,loc="lower left",bbox_to_anchor=(.27,.006),ncol=4,frameon=False,fontsize=8,
                  handletextpad=.32,columnspacing=1)
    return result,axes
def verify_s12(pdf,fig,axes):
    with pymupdf.open(pdf) as d:
        page,=d
        text=page.get_text()
        for s in ("497 residues","447 with DSSP labels","Errors across 3 seeds","250–497","No DSSP label"):
            assert s in text,s
        assert not page.get_images() and len(page.get_drawings())>400
        scale=3.0
        img=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False)
        w,h=fig.get_size_inches()*72
        checks=0
        for upper,lower,start,stop in axes:
            for ax,matrix,clrs in ((upper,state,colors),(lower,errors,error_colors)):
                for y,row in enumerate(matrix):
                    for j in range(start,stop+1):
                        x,yfig=ax.transData.transform((j,y))
                        vx=round(x/fig.bbox.width*w*scale)
                        vy=round((1-yfig/fig.bbox.height)*h*scale)
                        color=tuple(round(255*v) for v in to_rgb(clrs[row[j-1]]))
                        actual=img.pixel(vx,vy)
                        assert max(abs(a-b) for a,b in zip(actual,color,strict=True))<=4,(j,y,actual,color)
                        checks+=1
        assert checks==497*(15+4)
        assert min(s["size"] for block in page.get_text("dict")["blocks"] if "lines" in block
                   for line in block["lines"] for s in line["spans"] if s["text"].strip())>=8
        return checks

folder=args.output
folder.mkdir(mode=0o700)
figure,axes=make_s12()
stem="FigS12_sac3_ss_track"
save(figure,folder,stem)
checks=verify_s12(folder/(stem+".pdf"),figure,axes)
with (folder/(stem+"_values.tsv")).open("x",encoding="utf-8",newline="") as f:
    writer=csv.writer(f,delimiter="\t",lineterminator="\n")
    writer.writerow(("panel","target_id","position","track_type","route","seed","value","truth_valid","source_row","source_path","source_sha256"))
    def panel(j):
        return "A" if j<=249 else "B"
    row_index={(r["route"],r["seed"],int(r["one_based_position"])):n for n,r in enumerate(raw,2)}
    for seed in seeds:
        for j,state_j in enumerate(truth_track,1):
            writer.writerow((panel(j),"8U8D_A",j,"DSSP","",seed,state_j,truth[j][1],row_index["D01",seed,j],track["path"],track["sha256"]))
    for n,row in enumerate(raw,2):
        j=int(row["one_based_position"])
        writer.writerow((panel(j),"8U8D_A",j,"prediction",row["route"],row["seed"],row["prediction_SS5"],row["truth_valid"],n,track["path"],track["sha256"]))
    for route,series in zip(routes,errors,strict=True):
        for j,value in enumerate(series,1):
            source_rows=";".join(str(row_index[route,seed,j]) for seed in seeds)
            writer.writerow((panel(j),"8U8D_A",j,"errors_across_three_seeds",route,"",value if value>=0 else "",truth[j][1],source_rows,track["path"],track["sha256"]))

print(json.dumps({"layout_audit":"passed","pixel_checks":checks,"figure_width_in":7.05,"figure_height_in":6.0}))
