"""Rebuild submission panels directly from the indexed, full-precision figure data."""
from pathlib import Path
import csv
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "figures/publication"
import os as _os
import sys as _sys
if _os.environ.get("SI_FIG_OUT"):          # sandbox renders (layout review) never touch figures/publication
    OUTPUT = Path(_os.environ["SI_FIG_OUT"]); OUTPUT.mkdir(parents=True, exist_ok=True)
from matplotlib.ticker import MaxNLocator, FuncFormatter
COLORS = ("#176786", "#ad5520", "#66549c")
SHAPES = ("o", "s", "^")
TOL_COLORS = ("#2b2b2b", "#6f6f6f", "#a8a8a8")
TOL_SHAPES = ("D", "v", "P")
COHORTS = ("PDB", "CAMEO")
DATASETS = {
    "pdb_timesplit_2025_02_nr25": "Frozen PDB",
    "cameo_timesplit_2025_02_nr25": "Frozen CAMEO",
    "casp13_full": "CASP13", "casp14_full": "CASP14", "casp15": "CASP15",
    "casp16": "CASP16", "cb513": "CB513", "pdb_timesplit_nr25": "PDB time split", "ts115": "TS115",
}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#213545", "axes.titleweight": "bold",
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})

BASE_STYLE = dict(plt.rcParams)

def records(code, raw=False):
    payload = (ROOT/'figures/values'/(code+'_values.tsv')).read_text(encoding='utf-8-sig')
    rows = list(csv.DictReader(io.StringIO(payload), delimiter="\t"))
    if raw:
        return [json.loads(r["original_row_json"]) for r in rows]
    return rows

def legend(ax, names):
    ax.legend([Line2D([], [], color=c, marker=m, ls="none", markersize=5)
               for c,m in zip(COLORS[:len(names)], SHAPES)], names, frameon=False, loc="best", fontsize=8)

def _tick_label(x, _pos=None):
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "0", "") else s.replace("-", "−")

def sparse_x(ax, nbins=4):
    """At most nbins+1 x ticks, minus sign U+2212, no trailing zeros (2026-11-29 collision fix)."""
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(_tick_label))

def audit(fig, name, minimum=7.0):
    """Fail on overlapping labels, labels off the canvas, or text below the size floor."""
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = []
    for ax in fig.axes:
        lo, hi = sorted(ax.get_xlim())
        ticks = [t for t, v in zip(ax.xaxis.get_majorticklabels(), ax.get_xticks()) if lo - 1e-12 <= v <= hi + 1e-12]
        ylo, yhi = sorted(ax.get_ylim())
        ticks += [t for t, v in zip(ax.yaxis.get_majorticklabels(), ax.get_yticks()) if ylo - 1e-12 <= v <= yhi + 1e-12]
        items += ticks + list(ax.texts) + [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label]
        if ax.get_legend(): items += list(ax.get_legend().get_texts())
    for leg in fig.legends: items += list(leg.get_texts())
    items = [t for t in items if t.get_visible() and t.get_text().strip()]
    boxes = [t.get_window_extent(r) for t in items]
    issues = [("font", t.get_text(), t.get_fontsize()) for t in items if t.get_fontsize() < minimum - 1e-9]
    W, H = fig.bbox.width, fig.bbox.height
    issues += [("canvas", t.get_text()) for t, b in zip(items, boxes) if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = boxes[i], boxes[j]
            if a.x0 < b.x1 + 1 and b.x0 < a.x1 + 1 and a.y0 < b.y1 and b.y0 < a.y1:
                issues.append(("overlap", items[i].get_text(), items[j].get_text()))
    for ax in fig.axes:
        for leg in [ax.get_legend()] if ax.get_legend() else []:
            lb = leg.get_window_extent(r)
            for t in ax.yaxis.get_majorticklabels() + ax.xaxis.get_majorticklabels():
                if t.get_visible() and t.get_text() and lb.overlaps(t.get_window_extent(r)):
                    issues.append(("legend-on-ticks", t.get_text()))
    if issues:
        raise ValueError(name + " layout check failed: " + json.dumps(issues, ensure_ascii=False)[:2000])

def write(fig, name, check=False):
    if check:
        audit(fig, name)
    fig.savefig(OUTPUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / (name + ".png"), dpi=240, facecolor="white")
    if name in ("PSFixedAtlas","PSEventAtlas"):
        with plt.rc_context({"svg.hashsalt":"ss-prediction-r17-s6-s9"}):
            fig.savefig(OUTPUT / (name+".svg"), metadata={"Date":None})
    plt.close(fig)

def seed_panel():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.0), layout="constrained", sharey=True)
    routes = ["SS D01", "Joint E11", "Contact I02"]
    for ax, code, alphabet, title in zip(axes, ("PS38","PS39"), ("ss3","ss5"), ("A   Three states","B   Five states")):
        rows = records(code, raw=True)
        assert len(rows) == 108
        for r in rows:
            y = list(DATASETS).index(r["dataset"]) + (routes.index(r["route"])-1)*0.22
            idx = routes.index(r["route"])
            field = alphabet + "_standard_fixed_label_macro_f1"
            if "seed" in r:
                seed_idx = ("123","2024","3407").index(r["seed"])
                ax.plot(float(r[field]), y + 0.045*(seed_idx-1), marker=SHAPES[seed_idx],
                        ms=3.7, color=COLORS[idx], ls="none")
            else:
                ax.errorbar(float(r[field+"_mean"]), y, xerr=float(r[field+"_sd_sample"]),
                            fmt="none", ecolor=COLORS[idx], lw=1.0, capsize=2)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Fixed-label macro-F1")
        ax.set_yticks(range(9), DATASETS.values())
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#ddd", lw=0.5)
    axes[0].invert_yaxis()
    handles=[Line2D([],[],color=c,lw=2) for c in COLORS]
    handles += [Line2D([],[],ls="none",marker=m,color="#273e4d",ms=4) for m in SHAPES]
    fig.legend(handles, ["D01","E11","I02","123","2024","3407"], ncol=6, loc="outside lower center", frameon=False)
    write(fig,"PSSeedAtlas")

def matched_probes():
    fig, axes = plt.subplots(2,2,figsize=(7.2,4.5),layout="constrained",sharex=True)
    for j,(code,metrics,labels) in enumerate([
        ("PS47",["ss_accuracy","ss_macro_f1","ss_G_f1","ss_T_f1"],["SS5 accuracy","SS5 macro-F1","G F1","T F1"]),
        ("PS48",["contact_all_ap","contact_short_ap","contact_medium_ap","contact_long_ap"],["All AP","Short AP","Medium AP","Long AP"]),
    ]):
        rows = records(code, raw=True)
        assert len(rows)==4
        for i,cohort in enumerate(COHORTS):
            ax=axes[i,j]
            obs=sorted((r for r in rows if r["dataset"]==cohort),key=lambda r:r["representation"])
            for y,key in enumerate(metrics):
                values=[float(r[key]) for r in obs]
                ax.plot(values,[y,y],color="#9ba9b2",zorder=1)
                for k,value in enumerate(values):
                    ax.scatter(value,y,color=COLORS[k],marker=SHAPES[k],s=28,zorder=2)
            ax.set_yticks(range(4),labels)
            ax.invert_yaxis()
            ax.set_xlim(0,1)
            ax.set_title(f"{chr(65+2*i+j)}   {cohort} · "+["pooled residues","mean over proteins"][j],loc="left")
            if i==1: ax.set_xlabel(["Secondary-structure score","Contact average precision"][j])
    legend(axes[0,1],["ESM-2 layer 33","ISM-UC30"])
    write(fig,"PSProbeAtlas")

def porter_channels():
    pooled, by_class=records("PS45",raw=True),records("PS46",raw=True)
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.8),layout="constrained",sharex=True)
    for i,cohort in enumerate(("pdb","cameo")):
        for j,labels in enumerate((["q3","q5","q8"],list("HEGTC"))):
            ax=axes[i,j]
            for y,key in enumerate(labels):
                for k,version in enumerate(("old","corrected")):
                    target=[r for r in (by_class if j else pooled) if r["cohort"]==cohort and r["channel_order"]==version
                            and (r["task"]==key if not j else r["task"]=="q5" and r["label"]==key)]
                    assert len(target)==1
                    ax.scatter(float(target[0]["f1" if j else "macro_f1"]),y+(k-.5)*.18,
                               marker=SHAPES[k],color=COLORS[k],s=29)
            ax.set_yticks(range(len(labels)),[q.upper() for q in labels]); ax.invert_yaxis()
            ax.set_xlim(-.025,1)
            ax.set_title(f"{chr(65+2*i+j)}   {cohort.upper()} · "+["pooled macro-F1","Q5 class F1"][j],loc="left")
    legend(axes[0,1],["Original mapping","Corrected mapping"])
    write(fig,"PSPorterAtlas")

def interval(ax, point, low, high, y, color, symbol="o"):
    if low not in ("", None) and high not in ("", None):
        ax.hlines(y, float(low), float(high), color=color, linewidth=1.3)
    ax.plot(float(point), y, marker=symbol, ms=4, color=color, ls="none")

def fixed_checkpoints(current_seed_intervals):
    if current_seed_intervals is None: raise ValueError("S6 requires paired per-protein intervals")
    current_by_cohort = None
    if current_seed_intervals is not None:
        names = ("pdb_timesplit_2025_02_nr25", "cameo_timesplit_2025_02_nr25")
        sizes = (369, 2869)
        seeds = ("123", "2024", "3407")
        contrasts = ("E11 − D01", "I02 − D01", "I02 − E11")
        known = {(name, seed, contrast) for name in names for seed in seeds for contrast in contrasts}
        records_by_key = {(r["cohort"], r["seed"], r["contrast"]):r for r in current_seed_intervals}
        if len(current_seed_intervals) != len(known) or records_by_key.keys() != known:
            raise ValueError("Figure S6 needs the full cohort-by-seed-by-contrast grid")
        current_by_cohort = {}
        for cohort, name, size in zip(COHORTS, names, sizes, strict=True):
            panel = []
            for seed in seeds:
                for contrast in contrasts:
                    r = records_by_key[name, seed, contrast]
                    low, point, high = [float(r[f]) for f in ("ci95_low", "point", "ci95_high")]
                    if not (-1 <= low <= point <= high <= 1):
                        raise ValueError(f"Invalid Figure S6 interval for {name}/{seed}/{contrast}")
                    if (int(r["proteins"]) != size or int(r["bootstrap_draws"]) != 5000
                            or r["resampling_unit"] != "individual_paired_proteins"
                            or r["estimand"] != "equal-protein mean of paired fixed-label SS3 macro-F1 differences"):
                        raise ValueError(f"Unexpected Figure S6 support or estimand for {name}/{seed}/{contrast}")
                    panel.append(dict(endpoint_or_stratum=contrast, series="Seed " + seed, estimate=point,
                                      lower_display=low, upper_display=high))
            current_by_cohort[cohort] = panel
    fig,axes=plt.subplots(2,2,figsize=(7.05 if current_by_cohort is not None else 7.2,5.0),layout="constrained")
    for i,cohort in enumerate(COHORTS):
        left,right=axes[i]
        cluster=[r for r in records("PS5") if r["panel"].startswith(cohort)]
        for y,r in enumerate(cluster):
            interval(left,r["estimate"],r["lower_display"],r["upper_display"],y,COLORS[0])
        left.set_yticks(range(3),[r["endpoint_or_stratum"].replace("-"," − ") for r in cluster])
        seed_rows=current_by_cohort[cohort]
        contrasts=list(dict.fromkeys(r["endpoint_or_stratum"] for r in seed_rows))
        for r in seed_rows:
            k=["Seed 123","Seed 2024","Seed 3407"].index(r["series"])
            y=contrasts.index(r["endpoint_or_stratum"])+(k-1)*.17
            interval(right,r["estimate"],r["lower_display"],r["upper_display"],y,COLORS[k],SHAPES[k])
        right.set_yticks(range(3),contrasts)
        for j,ax in enumerate((left,right)):
            ax.invert_yaxis()
            ax.axvline(0,color="#999",ls=":",zorder=0)
            ax.set_title(f"{chr(65+2*i+j)}   {cohort} · "+["accession clusters","individual proteins"][j],loc="left")
            if i==1: ax.set_xlabel(["Historical SS5 harmonic score, Δ","Fixed-label SS3 macro-F1, Δ"][j])
            sparse_x(ax)
    fig.legend([Line2D([],[],color=COLORS[k],marker=SHAPES[k]) for k in range(3)],
               ["Seed 123","Seed 2024","Seed 3407"],ncol=3,frameon=False,loc="outside lower center")
    write(fig,"PSFixedAtlas",check=True)

def distance_weights():
    src=records("PS33",raw=True)
    bins=records("PS34",raw=True)
    datasets=list(dict.fromkeys(r["dataset"] for r in src))
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.9),layout="constrained")
    for i,(ax,ds) in enumerate(zip(axes.flat,datasets)):
        values=[r for r in src if r["dataset"]==ds and r["metric"]=="contact_ap_long_range"]
        values.sort(key=lambda r:r["config"])
        assert len(values)==2
        ax.set_title(f"{chr(65+i)}   {DATASETS[ds]}",loc="left",pad=16)
        ax.text(0,1.01,"Long AP: "+ " → ".join(f"{float(r['protein_macro']):.3f}" for r in values),
                transform=ax.transAxes,fontsize=8)
        rows=[r for r in bins if r["dataset"]==ds and r["metric"]=="contact_ap_long_range"]
        assert len(rows)==4
        for j,r in enumerate(rows):
            single=int(r["n_paired"])==1
            interval(ax,r["delta_candidate_minus_reference"],r["bootstrap_ci95_low"],r["bootstrap_ci95_high"],j,
                     COLORS[1] if single else COLORS[0],"x" if single else "o")
        ax.set_yticks(range(4),[r["length_bin"]+"  (n="+r["n_paired"]+")" for r in rows])
        ax.invert_yaxis();ax.axvline(0,color="#999",ls=":",zorder=0)
        ax.set_xlabel("Δ long-range AP (s200/m150 − s150/m125)")
    write(fig,"PSDistanceAtlas")

def components():
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.9),layout="constrained")
    endpoints=[("PS35","ss_macro_f1","SS5 macro-F1"),("PS35","ss5_G_f1","G-class F1"),
               ("PS36","contact_ap_short_range","Short-range AP"),("PS36","contact_ap_long_range","Long-range AP")]
    for i,(ax,(code,metric,title)) in enumerate(zip(axes.flat,endpoints)):
        rows=[r for r in records(code,raw=True) if r["metric"]==metric]
        for y,r in enumerate(rows):
            interval(ax,r["cohort_equal_weighted_mean_difference"],r["family_cluster_bootstrap_95ci_low"],
                     r["family_cluster_bootstrap_95ci_high"],y,COLORS[i//2])
        ax.set_yticks(range(len(rows)),[r["contrast"].replace("_minus_"," − ") for r in rows])
        ax.invert_yaxis();ax.axvline(0,color="#999",ls=":",zorder=0)
        ax.set_title(f"{chr(65+i)}   {title}",loc="left");ax.set_xlabel("Equal-cohort difference")
        sparse_x(ax)
    write(fig,"PSComponentAtlas",check=True)

def turn_events(absolute, paired):
    current=True
    fig,axes=plt.subplots(2,2,figsize=(7.05 if current else 7.2,5.1),layout="constrained")
    for i,cohort in enumerate(COHORTS):
        left,right=axes[i]
        for r in absolute:
            if not r["dataset"].startswith(cohort.lower()):continue
            route=r["run"].split("_")[2]
            j=["d01","e11","i02"].index(route)
            # Masks share a route symbol; open markers indicate the common positions.
            common=r["mask"]=="three-route intersection"
            x=int(r["endpoint_tolerance"])+(j-1)*.15+(.032 if common else -.032)
            if current:
                seed_number=("123", "2024", "3407").index(r["run"].rsplit("_seed",1)[1])
                x += .014*(seed_number-1)
            left.scatter(x,float(r["F1"]),s=16,marker=SHAPES[j],facecolor="white" if common else COLORS[j],
                         edgecolor=COLORS[j],lw=.8)
        rows=[r for r in paired if r["dataset"].startswith(cohort.lower())]
        pairs=list(dict.fromkeys((r["route_a"],r["route_b"]) for r in rows))
        tolerances=sorted({int(r["tolerance"]) for r in rows})
        for r in rows:
            k=tolerances.index(int(r["tolerance"]));y=pairs.index((r["route_a"],r["route_b"]))+(k-1)*.16
            # Tolerance has its own encoding (grey ramp + D/v/P), distinct from the route colours of A/C.
            interval(right,r["point_delta_F1_seed_pooled"],r["ci95_low"],r["ci95_high"],y,TOL_COLORS[k],TOL_SHAPES[k])
        left.set_xticks(tolerances);left.set_xlabel("Endpoint tolerance (residues)");left.set_ylabel("Merged turn/bend event F1" if current else "Contiguous T-event F1")
        right.set_yticks(range(3),[a.split("_")[2].upper()+" − "+b.split("_")[2].upper() for a,b in pairs])
        right.axvline(0,color="#999",ls=":",zorder=0);right.set_xlabel("Paired difference in event F1");right.invert_yaxis()
        sparse_x(right)
        for j,ax in enumerate((left,right)):ax.set_title(f"{chr(65+2*i+j)}   {cohort} · "+["absolute F1","entry-cluster interval"][j],loc="left")
    route_handles=[Line2D([],[],color=COLORS[j],marker=SHAPES[j],ls="none",ms=5) for j in range(3)]
    mask_handles=[Line2D([],[],color="#555",marker="o",ls="none",ms=5),
                  Line2D([],[],color="#555",marker="o",mfc="white",ls="none",ms=5)]
    tol_handles=[Line2D([],[],color=TOL_COLORS[k],marker=TOL_SHAPES[k],ms=5) for k in range(3)]
    fig.legend(route_handles+mask_handles+tol_handles,
               ["D01","E11","I02","route mask","three-route intersection","tolerance 0","tolerance 1","tolerance 2"],
               ncol=4,frameon=False,loc="outside lower center",fontsize=7.5,handletextpad=.3,columnspacing=1.0)
    write(fig,"PSEventAtlas",check=True)

def quarter_overlap():
    rows=records("PS30",raw=True)
    overlaps=records("PS29",raw=True)
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.5),layout="constrained")
    for i,cohort in enumerate(COHORTS):
        left,right=axes[i]
        data=[r for r in rows if r["dataset"].startswith(cohort.lower())]
        x=range(len(data))
        for k,field in enumerate(("candidate_rows","cluster_representatives","targets_after_filter","exported_targets")):
            left.plot(x,[int(r[field]) for r in data],marker=("o","s","^","D")[k],ls=("-","--",":","-.")[k],
                      color=(*COLORS,"#454545")[k],label=["Candidates","Representatives","After training filter","Exported"][k],ms=4)
        left.set_yscale("log")
        left.set_ylabel("Number of targets (log scale)")
        for k,field in enumerate(("distinct_exact_sequences_shared","shared_target_identifiers")):
            counts=[]
            for q in data:
                matches=[r for r in overlaps if q["dataset"] in (r["left_dataset"],r["right_dataset"])
                         and any(n.startswith(cohort.lower()+"_timesplit_2025_02") for n in (r["left_dataset"],r["right_dataset"]))]
                assert len(matches)==1
                counts.append(int(matches[0][field]))
            right.plot(x,counts,color=COLORS[k],marker=SHAPES[k],ls=["-","--"][k],ms=4,label=["Exact sequences","Target identifiers"][k])
        right.set_ylabel("Shared with frozen "+cohort)
        for j,ax in enumerate((left,right)):
            ax.set_xticks(list(x),[r["dataset"].split("_")[2].upper().replace("20","",1) for r in data],rotation=25)
            ax.set_title(f"{chr(65+2*i+j)}   {cohort} · "+["cohort construction","overlap with reference"][j],loc="left")
            if i==0:ax.legend(fontsize=6.7,frameon=False)
    write(fig,"PSQuarterAtlas")

def rank_examples():
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.gridspec import GridSpec
    distribution=records("P5"); windows=records("PS9")
    letters="HEGTC"
    palette=["#20718b","#ce8233","#7452a1","#cb6580","#b8c2c7"]
    fig=plt.figure(figsize=(7.3,8.2),layout="constrained")
    grid=GridSpec(4,2,figure=fig,height_ratios=[1.2,1,1,1])
    fields=["truth_HEGTC"]+[f"{route}_{seed}" for route in ("D01","E11","I02") for seed in (123,2024,3407)]
    for j,cohort in enumerate(COHORTS):
        ax=fig.add_subplot(grid[0,j])
        rows=sorted((r for r in distribution if r["panel"]==cohort+" distribution"),key=lambda r:float(r["x"]))
        ax.step([float(r["x"]) for r in rows],[float(r["y"]) for r in rows],where="post",color=COLORS[0],lw=1.3)
        ax.axvline(0,color="#999",ls=":",lw=.8)
        ax.set_title(f"{chr(65+j)}   {cohort} · {len(rows):,} proteins",loc="left")
        ax.set_xlabel("I02 − D01 SS5 accuracy (percentage points)")
        ax.set_ylabel("Fraction of proteins")
        for k,rank in enumerate(("10","50","90")):
            w=[r for r in windows if r["cohort"].startswith(cohort.lower()) and r["rank_percent"]==rank]
            assert len(w)==24 and len({r["target"] for r in w})==1
            target=w[0]["target"]
            marker=next(r for r in rows if r["target_id"]==target)
            ax.plot(float(marker["x"]),float(marker["y"]),marker=SHAPES[k],color=COLORS[k],ls="none",ms=4)
            ax.text(float(marker["x"]),float(marker["y"]),f"  {rank}%",fontsize=7)
            panel=fig.add_subplot(grid[k+1,j])
            data=[[letters.index(r[f]) for r in w] for f in fields]
            panel.imshow(data,cmap=ListedColormap(palette),vmin=-.5,vmax=4.5,aspect="auto",interpolation="nearest")
            panel.set_yticks([0,2,5,8],["Reference","D01","E11","I02"])
            panel.set_xticks([0,7,15,23],[w[q]["position1"] for q in (0,7,15,23)])
            panel.set_title(f"{rank}th rank · {target}   Δ {float(marker['x']):+.2f} pp",loc="left",fontsize=9)
            for y in [.5,3.5,6.5]:panel.axhline(y,color="white",lw=1)
    fig.legend([Patch(facecolor=c) for c in palette],list(letters),ncol=5,frameon=False,loc="outside lower center")
    write(fig,"PSRankAtlas")

def calibration_and_errors(reliability=None, confusion=None):
    """Render the historical display or accept both current D01 seed-123 inputs."""
    if (reliability is None) != (confusion is None):
        raise ValueError("Figure S8 requires both current calibration and Viterbi inputs")
    current = reliability is not None
    if current:
        labels = ("pdb_timesplit_2025_02_nr25", "cameo_timesplit_2025_02_nr25")
        scope = ("common_369_or_2869", "next_p1_d01_ss_seed123")
        if any((r["subset"],r["model"]) != scope for r in (*reliability,*confusion)):
            raise ValueError("Figure S8 requires a single D01 seed-123 checkpoint on common support")
        key_bins={(r["cohort"],r["probability_type"],int(r["bin_index"])):r for r in reliability}
        key_counts={(r["cohort"],r["true_state"],r["decoded_state"]):r for r in confusion}
        if (len(reliability)!=60 or len(confusion)!=50 or key_bins.keys()!={
                (d,p,j) for d in labels for p in ("CRF_marginal","emission_softmax") for j in range(15)}
                or key_counts.keys()!={(d,a,b) for d in labels for a in "HEGTC" for b in "HEGTC"}):
            raise ValueError("Figure S8 requires 15 bins for each probability source and both 5 by 5 matrices")
        curve_data={}
        error_data={}
        for cohort,dataset in zip(COHORTS,labels,strict=True):
            decoded=[]
            for a in "HEGTC":
                block=[key_counts[dataset,a,b] for b in "HEGTC"]
                counts=[int(r["residues"]) for r in block]
                n=sum(counts)
                if n<=0 or min(counts)<0 or {int(r["true_support"]) for r in block}!={n}:
                    raise ValueError(f"Figure S8 inconsistent decoded support for {dataset}/{a}")
                error=n-counts["HEGTC".index(a)]
                decoded.append({"stratum":"HEGTC:"+a,"n":n,"error_rate":error/n})
            valid=sum(r["n"] for r in decoded)
            error_data[cohort]=decoded
            for method,native in (("emission","emission_softmax"),("crf","CRF_marginal")):
                points=[]
                total=0
                for j in range(15):
                    r=key_bins[dataset,native,j]
                    n,k=int(r["n"]),int(r["correct"])
                    if not 0<=k<=n or float(r["confidence_left"])!=j/15 or float(r["confidence_right"])!=(j+1)/15:
                        raise ValueError(f"Figure S8 invalid bin {dataset}/{native}/{j}")
                    total+=n
                    if n:
                        mean=float(r["sum_confidence"])/n
                        accuracy=k/n
                        if not j/15-1e-12<=mean<=(j+1)/15+1e-12:
                            raise ValueError(f"Figure S8 confidence outside its bin: {dataset}/{native}/{j}")
                        points.append({"mean_confidence":mean,"accuracy":accuracy})
                    elif float(r["sum_confidence"])!=0:
                        raise ValueError(f"Figure S8 empty bin has nonzero confidence: {dataset}/{native}/{j}")
                if total!=valid:
                    raise ValueError(f"Figure S8 calibration and decoded supports differ for {dataset}/{native}")
                curve_data[cohort,method]=points
    fig, axes=plt.subplots(2,2,figsize=(7.1,5.3),layout="constrained")
    if current:
        fig.get_layout_engine().set(h_pad=.13,w_pad=.14)
    for i, cohort in enumerate(COHORTS):
        left,right=axes[i]
        def subset(code):
            return [r for r in records(code,True) if r["dataset"].startswith(cohort.lower()) and r["run_id"]=="next_p1_d01_ss_seed123"]
        left.plot([0,1],[0,1],ls=":",color="0.5")
        for j,method in enumerate(("emission","crf")):
            rows=curve_data[cohort,method] if current else [r for r in subset("PS40") if r["method"]==method and int(r["support"])]
            left.plot([float(r["mean_confidence"]) for r in rows],[float(r["accuracy"]) for r in rows],marker=SHAPES[j],color=COLORS[j],ms=4,label=method.upper() if j else "Emission")
        left.legend(frameon=False);left.set(xlabel="Mean confidence",ylabel="Observed accuracy",xlim=(0,1),ylim=(0,1))
        if current:
            data=error_data[cohort]
        else:
            rows={r["stratum"]:r for r in subset("PS41")}
            data=[rows["HEGTC:"+k] for k in "HEGTC"]
        bars=right.bar(list("HEGTC"),[float(r["error_rate"]) for r in data],color=COLORS[0])
        right.bar_label(bars,labels=[f"{int(r['n']):,}" for r in data],fontsize=7,padding=2)
        right.set(xlabel="True five-state label",ylabel="Decoded error fraction",ylim=(0,1))
        left.set_title(cohort+" · reliability",loc="left");right.set_title(cohort+" · errors and support",loc="left")
    write(fig,"PSCalibrationErrors")

def reviewer_figures():
    """Render the four compact displays from the archived observations."""
    import pymupdf
    with pymupdf.open(OUTPUT / "PSExternalSS.pdf") as base:
        rect = base[0].rect
        out = pymupdf.open()
        page = out.new_page(width=rect.width, height=rect.height+70)
        page.show_pdf_page(rect, base, 0)
        page.insert_text((12, rect.height+13), "Porter 6 output-channel sensitivity: pooled residue accuracy", fontsize=11, fontname="hebo")
        for i, cohort in enumerate(COHORTS):
            for j, task in enumerate(("q3", "q5")):
                vals={r["channel_order"]:r for r in records("PS45",True) if r["cohort"]==cohort.lower() and r["task"]==task}
                old, corrected = vals["old"], vals["corrected"]
                label=f"{cohort}  {task.upper()}    {float(old['accuracy']):.4f}  to  {float(corrected['accuracy']):.4f}    ({int(corrected['valid_residues']):,} residues)"
                page.insert_text((12, rect.height+27+(2*i+j)*12.6), label, fontsize=9)
        out.save(OUTPUT/"PSReadout.pdf",garbage=4,deflate=True,no_new_id=True)
        page.get_pixmap(dpi=220).save(OUTPUT/"PSReadout.png")
        out.close()



def _replay_approved_figure(name):
    """Rebuild the exact reviewed asset set before writing any requested output."""
    import hashlib
    import shutil
    import subprocess
    import tempfile

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    manifest_path = ROOT / "build/approved_supplementary_figure_replay.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = manifest[name]
    script = (ROOT / spec["script"]).resolve()
    receipt = (ROOT / spec["source_receipt"]).resolve()
    if not all(p.is_relative_to(ROOT) for p in (script,receipt)):
        raise ValueError("Unsafe manifest path")
    for path, expected in ((script, spec["script_sha256"]),
                           (receipt, spec["source_receipt_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"{name}: approved input hash mismatch for {path}")

    output = OUTPUT.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".approved-figure-", dir=output) as temp:
        stage = Path(temp) / "render"
        env = _os.environ.copy()
        env.pop("SI_FIG_OUT", None)
        subprocess.run(
            [_sys.executable, "-B", str(script), spec["argument"], str(receipt),
             "--output", str(stage)],
            check=True, cwd=ROOT, env=env,
        )
        expected = spec["outputs"]
        actual = {file.name: digest(file) for file in stage.iterdir()}
        if actual != expected:
            raise ValueError(f"{name}: replay differs from the reviewed hashes")
        for filename, checksum in expected.items():
            target = output / filename
            if target.exists() and digest(target) != checksum:
                raise FileExistsError(f"{name}: existing output differs: {target}")
        for filename in expected:
            target = output / filename
            if not target.exists():
                shutil.copy2(stage / filename, Path(temp) / filename)
                _os.replace(Path(temp) / filename, target)


def candidate_ranks():
    _replay_approved_figure("FigS4_candidate_ranks")


def seed_dataset_heatmap():
    _replay_approved_figure("FigS5_seed_dataset_heatmap")


def full_distributions():
    _replay_approved_figure("FigS10_full_distributions")


def sac3_ss_track():
    _replay_approved_figure("FigS12_sac3_ss_track")



import hashlib, math
import numpy as np
CURRENT = ['FigureS6_BD_current_fixed_SS3_checkpoints_per_seed.tsv', 'FigureS8_current_P1_D01_seed123_reliability.tsv', 'FigureS8_current_P1_D01_seed123_Viterbi_confusion.tsv', 'FigureS9_current_absolute_T_event_F1.tsv', 'FigureS9_current_paired_T_event_F1_intervals.tsv']
INPUT_HASHES = {'FigureS6_BD_current_fixed_SS3_checkpoints_per_seed.tsv': 'dceeec4ba2a28fc047a051e20c171244a17c72565aa3c06d9047fe95adcfe6c0', 'FigureS9_current_absolute_T_event_F1.tsv': 'bbc2e128f3465e9bc8066a20a79984ab9bd2d95631b22cec7399c3a86adbfc61', 'FigureS9_current_paired_T_event_F1_intervals.tsv': '2113c1a666b481a2f315e11d96f476b4007b3aa2c479054052728a8784c952e9'}
def read_current(i):
    if CURRENT[i] in INPUT_HASHES and hashlib.sha256((ROOT/"figures/inputs"/CURRENT[i]).read_bytes()).hexdigest()!=INPUT_HASHES[CURRENT[i]]:
        raise ValueError("Input digest mismatch: "+CURRENT[i])
    with (ROOT/'figures/inputs'/CURRENT[i]).open(encoding='utf-8') as fp:
        return list(csv.DictReader(fp,delimiter='\t'))

def current_events():
    a=read_current(3)
    b=read_current(4)
    names={"D01":"d01_ss","E11":"e11_joint","I02":"i02_contact"}
    absolute=[]
    paired=[]
    for r in a:
        truth,called,matched=(int(r[x]) for x in ("truth_events","called_events","matched_events"))
        f1=2*matched/(truth+called)
        assert 0<=matched<=min(truth,called) and abs(f1-float(r["F1"]))<=1e-12
        absolute.append(dict(dataset=r["cohort"],run="next_p1_"+names[r["route"]]+"_seed"+r["seed"],
                             mask=r["mask"],endpoint_tolerance=int(r["tolerance"]),F1=f1))
    for r in b:
        if r["resampling_unit"]!="PDB_entry_accession" or r["estimand"]!="seed_pooled":continue
        point,lo,hi=[float(r[x]) for x in ("paired_F1_difference","ci95_low","ci95_high")]
        assert lo<=point<=hi and all(math.isfinite(v) for v in (point,lo,hi))
        assert r["sampled_draws"]=="5000"
        paired.append(dict(dataset=r["cohort"],route_a="next_p1_"+names[r["route_a"]],route_b="next_p1_"+names[r["route_b"]],
                           tolerance=int(r["tolerance"]),point_delta_F1_seed_pooled=point,ci95_low=lo,ci95_high=hi))
    assert len(absolute)==len({(r["dataset"],r["run"],r["mask"],r["endpoint_tolerance"]) for r in absolute})==108
    assert len(paired)==len({(r["dataset"],r["route_a"],r["route_b"],r["tolerance"]) for r in paired})==18
    turn_events(absolute,paired)

def write_values(output,name,rows):
 keys=sorted(set().union(*(r.keys() for r in rows)))
 p=output/(name+'_values.tsv')
 with p.open('x',newline='') as f:
  w=csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
 return p
def write_figure(fig,name,output,audit,minimum):
 audit(fig,name,minimum=minimum)
 fig.savefig(output/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
 fig.savefig(output/(name+'.png'),dpi=240,facecolor='white')
 plt.close(fig)
def quarters(output,root,audit):
 ref={'path':'tables/main/quarterly_contact_delta_by_seed.tsv'}
 ref['sha256']=hashlib.sha256((root/ref['path']).read_bytes()).hexdigest()
 with (root/ref['path']).open() as fp:rows=list(csv.DictReader(fp,delimiter='\t'))
 seeds=('123','2024','3407')
 selected=[r for r in rows if r['seed'] in seeds and r['metric']=='AP_grouped' and r['range']=='Long' and r['subset'] in ('original','strict_non_overlapping')]
 lookup={(r['cohort'],r['seed'],r['subset']):r for r in selected}
 assert len(selected)==len(lookup)==72
 from draw_main_figures import SEED_COLOR as colors, SEED_MARK as marks
 fig,axes=plt.subplots(2,2,figsize=(7.05,5.2),layout='constrained')
 fig.get_layout_engine().set(h_pad=.055,w_pad=.06,hspace=.12,wspace=.10)
 accounting=[]
 for col,prefix in enumerate(('pdb','cameo')):
  cohorts=sorted({r['cohort'] for r in selected if r['cohort'].startswith(prefix+'_')})
  assert len(cohorts)==6
  labels=[c.split('_')[2].upper()[2:] for c in cohorts]
  for seed in seeds:
   for route,field,style in (('E11','e11','-'),('I02','i02','--')):
    chosen=[lookup[c,seed,'original'] for c in cohorts]
    vals=[float(r[field]) for r in chosen]
    line,=axes[0,col].plot(range(6),vals,color=colors[seed],marker=marks[seed],ls=style,lw=1.05,ms=3.6,mfc='white' if route=='E11' else colors[seed])
    np.testing.assert_array_equal(line.get_ydata(),vals)
    for i,(c,r,v) in enumerate(zip(cohorts,chosen,vals)):
     accounting.append(dict(panel=chr(65+col),kind='absolute_Long_AP',cohort=c,seed=seed,subset='original',route=route,source_field=field,x=i,plotted_value=repr(v),n_targets=r['n_targets'],metric='AP_grouped',range='Long',source_path=ref['path'],source_sha256=ref['sha256'],source_selector=json.dumps({'cohort':c,'seed':seed,'subset':'original','metric':'AP_grouped','range':'Long'},sort_keys=True)))
   for subset,style in (('original','-'),('strict_non_overlapping','--')):
    chosen=[lookup[c,seed,subset] for c in cohorts]
    vals=[100*float(r['delta_i02_minus_e11']) for r in chosen]
    for r in chosen:assert abs(float(r['i02'])-float(r['e11'])-float(r['delta_i02_minus_e11']))<1e-12
    line,=axes[1,col].plot(range(6),vals,color=colors[seed],marker=marks[seed],ls=style,lw=1.05,ms=3.6,mfc=colors[seed] if subset=='original' else 'white')
    np.testing.assert_array_equal(line.get_ydata(),vals)
    for i,(c,r,v) in enumerate(zip(cohorts,chosen,vals)):
     accounting.append(dict(panel=chr(67+col),kind='overlap_sensitivity_Long_AP_delta',cohort=c,seed=seed,subset=subset,route='I02 - E11',source_field='delta_i02_minus_e11',x=i,plotted_value=repr(v),n_targets=r['n_targets'],metric='AP_grouped',range='Long',source_path=ref['path'],source_sha256=ref['sha256'],source_selector=json.dumps({'cohort':c,'seed':seed,'subset':subset,'metric':'AP_grouped','range':'Long'},sort_keys=True)))
  for ri in range(2):
   ax=axes[ri,col];ax.set_xticks(range(6),labels,rotation=45)
   ax.tick_params(labelsize=8);ax.yaxis.set_major_locator(MaxNLocator(nbins=4));ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:format(x,'.3f').rstrip('0').rstrip('.')))
   ax.set_title(chr(65+col+2*ri)+'  '+prefix.upper()+(' absolute Long AP' if ri==0 else ' overlap sensitivity'),loc='left',fontsize=8.5)
   ax.set_ylabel('Mean per-protein Long AP' if ri==0 else 'I02 - E11 Long AP (pp)',fontsize=8)
   if ri==1:ax.axhline(0,color='.5',lw=.7)
 handles=[Line2D([],[],ls='',color=colors[s],marker=marks[s],ms=4,label='seed '+s) for s in seeds]
 fig.legend(handles=handles,loc='outside upper center',ncols=3,frameon=False,fontsize=8)
 handles=[Line2D([],[],color='#3b4652',ls=st,label=label) for st,label in (('-','A/B: E11'),('--','A/B: I02'),('-','C/D: common'),('--','C/D: strict non-overlapping'))]
 fig.legend(handles=handles,loc='outside lower center',ncols=2,frameon=False,fontsize=8)
 assert len(accounting)==144 and {r['seed'] for r in accounting}==set(seeds)
 write_figure(fig,'PSQuarterSensitivity',output,audit,7.5)
 write_values(output,'PSQuarterSensitivity',accounting)

HANDLERS = {
    'PSReadout':reviewer_figures,
    'PSFixedAtlas':lambda:fixed_checkpoints(read_current(0)),
    'PSComponentAtlas':components,
    'PSCalibrationErrors':lambda:calibration_and_errors(read_current(1),read_current(2)),
    'PSEventAtlas':current_events,
    'PSQuarterSensitivity':lambda:quarters(OUTPUT, ROOT, audit),
    'FigS4_candidate_ranks':candidate_ranks,
    'FigS5_seed_dataset_heatmap':seed_dataset_heatmap,
    'FigS10_full_distributions':full_distributions,
    'FigS12_sac3_ss_track':sac3_ss_track,
}
if __name__ == '__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--only',choices=list(HANDLERS),nargs='+')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    OUTPUT=args.output.resolve()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for name in (args.only or HANDLERS):
        plt.rcParams.update(BASE_STYLE)
        HANDLERS[name]()
