"""Draw Figure S13 from the three integrity-checked contact case tables."""
import argparse
import csv
import gzip
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

S = Path(__file__).resolve().parents[2]
DATA = S / "tables/main"
TARGET = "9NH1_A"
STEM = "FigS13_9nh1a_contact_case"
OVERLAY = "sac3_8u8d_contact_overlay.tsv"
C4 = "C4_cameo_contact_case_selection.tsv"
PROTEINS = "per_protein_contact_delta_i02_e11.tsv.gz"
HASH = {
    OVERLAY: "4e736f04e0d75848246937889aba8b6223abdae230c0651d63a66c67fe4a75db",
    C4: "c6c078ec458e387765feb5d6df5278732bc350a05c30717eb67a99343daaef17",
    PROTEINS: "ecde46a6dd4da3e95272f788f342ff10399fe916303e20f5418130b55155abc4",
}
GROUPS = [(m, r) for m in ("E11", "I02") for r in ("All", "Long")]
LAYERS = [("coordinate_truth", "All"), ("E11", "All"), ("I02", "All")]
W_IN, H_IN, DPI = 7.05, 4.20, 240
W_PT, H_PT = W_IN * 72, H_IN * 72
TICK, BODY, SUBHEAD, TITLE, LETTER = 7.2, 7.4, 7.8, 9.0, 11.0
INK, MUTED, RULE = "#202B32", "#41535E", "#CCD6DA"
COLOR = {"coordinate_truth": "#788891", "E11": "#A54823", "I02": "#146982"}
C4_ROWS = [("Percentile", "percentile"), ("Interpolated quantile", "interpolated_quantile"),
           ("Seed 123", "long_ap_delta_seed_123"), ("Seed 2024", "long_ap_delta_seed_2024"),
           ("Seed 3407", "long_ap_delta_seed_3407"), ("Three-seed mean", "three_seed_mean_delta")]
VALUE_FIELDS = ("panel", "series", "key", "value", "source_file", "source_sha256", "selector", "row_count")
STYLE_FIELDS = ("item", "measured", "limit", "verdict")


def output_directory(value):
    out = value.resolve()
    if out.is_relative_to(S):
        raise ValueError("Choose an output directory outside the release tree")
    return out

def source_rows(name, target_column):
    path = DATA / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[name]:
        raise ValueError(f"Input hash mismatch: {name}")
    with (gzip.open(path, "rt") if name == PROTEINS else path.open()) as stream:
        return [r for r in csv.DictReader(stream, delimiter="\t") if r[target_column] == TARGET]


def load_inputs():
    rows = source_rows(OVERLAY, "target_id")
    choice, = source_rows(C4, "target_id")
    proteins = source_rows(PROTEINS, "protein_id")
    length = int(choice["length"])
    assert length == 288 and len(rows) == 1905
    groups = defaultdict(list)
    for r in rows:
        i, j = int(r["position_i0"]) + 1, int(r["position_j0"]) + 1
        if not 1 <= i < j <= length:
            raise ValueError(f"Invalid A coordinates: {i}, {j}")
        assert r["length"] == str(length) and r["layer"] == r["seed"] == ""
        groups[r["overlay"], r["range"]].append(r)
    assert set(groups) == {("coordinate_truth", "All"), *GROUPS}
    assert len(groups["coordinate_truth", "All"]) == 753
    for key in GROUPS:
        group = groups[key]
        group.sort(key=lambda r: int(r["rank"]))
        assert [int(r["rank"]) for r in group] == list(range(1, length + 1))
        assert all(0 <= float(r["prediction_probability"]) <= 1 for r in group)
    selected = [r for r in proteins if r["cohort"] == "cameo_timesplit_2025_02_nr25"
                and r["seed"] == "123" and r["range"] in ("All", "Long")]
    assert len(selected) == 2 and {r["range"] for r in selected} == {"All", "Long"}
    return groups, choice, {r["range"]: r for r in selected}


def save_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(stage, groups, choice, proteins):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    from PIL import Image

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": BODY, "text.color": INK,
        "axes.labelsize": BODY, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.55,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.major.pad": 2.2, "ytick.major.pad": 2.2, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "path.simplify": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    length = int(choice["length"])
    values = []

    def value(panel, group, key, v, source, selector, row_count=1):
        values.append(dict(zip(VALUE_FIELDS, (panel, group, key, v, source, HASH[source], selector, row_count))))

    def label(x, y, s, size=BODY, weight="normal", color=INK, align="left"):
        return fig.text(x/W_PT, y/H_PT, s, size=size, weight=weight, color=color, ha=align, va="center")

    def rule(x1, x2, y):
        fig.add_artist(Line2D([x1/W_PT, x2/W_PT], [y/H_PT, y/H_PT], transform=fig.transFigure,
                              color=RULE, linewidth=0.55, solid_capstyle="butt"))

    def axes(x, y, w, h):
        return fig.add_axes([x/W_PT, y/H_PT, w/W_PT, h/H_PT])

    def legend(x, y, handles, names, columns):
        fig.legend(handles, names, ncol=columns, frameon=False, fontsize=TICK, loc="center left",
                   bbox_to_anchor=(x/W_PT, y/H_PT), bbox_transform=fig.transFigure, borderaxespad=0,
                   borderpad=0, columnspacing=0.95, handlelength=1.55, handletextpad=0.35)

    def selector(model, region):
        return f"target_id={TARGET};overlay={model};range={region}"

    label(10, 293, "A", LETTER, "bold")
    label(25, 293, "Residue contacts", TITLE, "bold")
    label(223, 293, "B", LETTER, "bold")
    label(238, 293, "Contact probability by rank", TITLE, "bold")
    label(10, 113.5, "C", LETTER, "bold")
    label(25, 113.5, f"Contact counts and average precision (L = {length})", TITLE, "bold")
    a = axes(51, 149, 122.5, 122.5)
    a.set(xlim=(0.5, length+0.5), ylim=(length+0.5, 0.5), aspect="equal",
          xlabel="Residue position", ylabel="Residue position")
    ticks = [1, 72, 144, 216, length]
    a.set_xticks(ticks)
    a.set_yticks(ticks)
    a.plot([1, length], [1, length], color=RULE, lw=0.5, zorder=0)
    for model, region in LAYERS:
        group = groups[model, region]
        ij = [(int(r["position_i0"])+1, int(r["position_j0"])+1) for r in group]
        xy = [(i, j) if model == "I02" else (j, i) for i, j in ij]
        xx, yy = zip(*xy)
        if model == "coordinate_truth":
            art = a.scatter(xx, yy, s=4.8, marker="o", facecolors="none", edgecolors=COLOR[model],
                            linewidths=0.35, zorder=1)
        else:
            art = a.scatter(xx, yy, s=1.95, marker="s" if model == "I02" else "o",
                            color=COLOR[model], linewidths=0, zorder=2)
        offsets = art.get_offsets()
        assert len(offsets) == len(xy)
        for (i, j), expected_xy, (px, py) in zip(ij, xy, offsets):
            assert (px, py) == expected_xy
            sel = selector(model, region) + f";position_i0={i-1};position_j0={j-1}"
            value("A", f"{model}|{region}", f"i={i},j={j}", f"{int(px)},{int(py)}", OVERLAY, sel)
    a_handles = [Line2D([], [], color=COLOR[m], marker=k, linestyle="none", markersize=3.7,
                        markerfacecolor="none" if m == "coordinate_truth" else COLOR[m],
                        markeredgewidth=0.65 if m == "coordinate_truth" else 0)
                 for m, k in (("E11", "o"), ("I02", "s"), ("coordinate_truth", "o"))]
    legend(10, 280, a_handles, ["E11 upper", "I02 lower", "Coordinate truth"], 3)

    b = axes(257, 149, 236, 122.5)
    b.set(xlim=(-2, length+3), ylim=(0.875, 1.002), xlabel="Rank", ylabel="Prediction probability")
    b.set_xticks(ticks)
    b.set_yticks([0.88, 0.91, 0.94, 0.97, 1.00], labels=["0.88", "0.91", "0.94", "0.97", "1.00"])
    b.spines[["top", "right"]].set_visible(False)
    b.grid(axis="y", color=RULE, lw=0.45)
    b.set_axisbelow(True)
    curves = []
    for model, region in GROUPS:
        group = groups[model, region]
        ranks = [int(r["rank"]) for r in group]
        probs = [float(r["prediction_probability"]) for r in group]
        line, = b.plot(ranks, probs, color=COLOR[model], linewidth=1.05,
                       linestyle="-" if region == "All" else (0, (3.0, 1.7)))
        curves.append(line)
        assert len(line.get_xdata()) == len(group) == len(line.get_ydata())
        for rank, prob, row in zip(line.get_xdata(), line.get_ydata(), group):
            assert rank == int(row["rank"]) and prob == float(row["prediction_probability"])
            value("B", f"{model}|{region}", f"rank={rank}", row["prediction_probability"], OVERLAY,
                  selector(model, region) + f";rank={rank}")
    legend(225, 280, curves, [f"{model} {region}" for model, region in GROUPS], 4)

    label(12, 98, "Top-L pairs · seed 123", SUBHEAD, "bold")
    label(148, 98, "E11", SUBHEAD, "bold", COLOR["E11"], "center")
    label(233, 98, "I02", SUBHEAD, "bold", COLOR["I02"], "center")
    label(12, 86, "Range", TICK, color=MUTED)
    columns = {"E11": (132, 164), "I02": (217, 249)}
    for left, right in columns.values():
        label(left, 86, "True", TICK, color=MUTED, align="center")
        label(right, 86, "False", TICK, color=MUTED, align="center")
    rule(12, 269, 80)
    for region, y in (("All", 73), ("Long", 61)):
        label(12, y, region)
        for model in ("E11", "I02"):
            group = groups[model, region]
            n = sum(int(r["positive_contact"]) for r in group)
            assert n == float(proteins[region]["p_at_l_"+model.lower()])*length
            for x, k, number in zip(columns[model], ("true_count", "false_count"), (n, length-n)):
                text = label(x, y, str(number), align="center")
                value("C", f"{model}|{region}", k, text.get_text(), OVERLAY, selector(model, region), len(group))

    label(12, 43.5, "Average precision · seed 123", SUBHEAD, "bold")
    ap_columns = {"E11": 167, "I02": 269}
    for model, x in ap_columns.items():
        label(x, 43.5, model, SUBHEAD, "bold", COLOR[model], "right")
    rule(12, 269, 37)
    for region, y in (("All", 29), ("Long", 15.5)):
        label(12, y, region)
        for model, x in ap_columns.items():
            rec = proteins[region]
            k = "ap_"+model.lower()
            text = label(x, y, rec[k], align="right")
            value("C", f"{model}|{region}", k, text.get_text(), PROTEINS,
                  f"cohort={rec['cohort']};protein_id={TARGET};seed=123;range={region};field={k}")

    label(290, 98, "C4 selection · Long ΔAP (I02 − E11)", SUBHEAD, "bold")
    rule(290, 495, 92)
    for (description, k), y in zip(C4_ROWS, [84.5, 72, 59.5, 47, 34.5, 16]):
        label(290, y, description)
        text = label(495, y, choice[k], weight="bold" if k == "three_seed_mean_delta" else "normal", align="right")
        value("C", "C4", k, text.get_text(), C4, f"target_id={TARGET};case_role={choice['case_role']};field={k}")
    rule(290, 495, 25)
    value("C", "C4", "length", choice["length"], C4, f"target_id={TARGET};case_role={choice['case_role']};field=length")
    fig.canvas.draw()
    visible_text = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    minimum = min(t.get_fontsize() for t in visible_text)
    pdf = stage / (STEM + ".pdf")
    png = stage / (STEM + ".png")
    fig.savefig(pdf, format="pdf", metadata={"Title": "Figure S13. 9NH1_A contact case",
                "Creator": "Figure S13 renderer", "CreationDate": None, "ModDate": None})
    fig.savefig(png, format="png", dpi=DPI, metadata={"Software": "Figure S13 renderer"})
    save_table(stage/"FigS13_values.tsv", VALUE_FIELDS, values)

    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    width, height = map(float, re.search(r"^Page size:\s+([\d.]+) x ([\d.]+) pts", info, re.M).groups())
    dates = re.findall(r"^(?:CreationDate|ModDate):\s*(\S.*)$", info, flags=re.M)
    extracted = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    marks = re.findall(r"\b(?:watermark|draft|preview|provisional|pre[- ]?freeze)\b", extracted, re.I)
    with Image.open(png) as img:
        wpx, hpx = img.size
        dx, dy = img.info["dpi"]
    items = []

    def measured(k, v, limit, ok):
        items.append(dict(zip(STYLE_FIELDS, (k, v, limit, "PASS" if ok else "FAIL"))))

    measured("figure_size_in", " x ".join(f"{x:.2f}" for x in fig.get_size_inches()), "7.05 x 4.20",
             tuple(fig.get_size_inches()) == (W_IN, H_IN))
    measured("pdf_width_pt", f"{width:.2f}", "507.60 +/- 0.50", abs(width-W_PT) <= 0.5)
    measured("pdf_height_pt", f"{height:.2f}", "302.40 +/- 0.50; 220..320", abs(height-H_PT) <= 0.5 and 220 <= height <= 320)
    measured("visible_text_min_pt", f"{minimum:.2f}", ">= 7.00", minimum >= 7)
    for panel, ax in (("A", a), ("B", b)):
        for axis, positions in (("x", ax.get_xticks()), ("y", ax.get_yticks())):
            measured(f"{panel}_{axis}_major_ticks", len(positions), "4..5", 4 <= len(positions) <= 5)
    measured("png_size_px", f"{wpx} x {hpx}", "1692 x 1008", (wpx,hpx) == (1692,1008))
    measured("png_dpi_xy", f"{dx:.4f} x {dy:.4f}", "240 +/- 0.02 (PNG pixels/metre)",
             all(abs(d-DPI)<0.02 for d in (dx,dy)))
    measured("nonempty_pdf_date_entries", len(dates), "0", not dates)
    measured("visible_watermark_words", len(marks), "0", not marks)
    save_table(stage/"FIGURE_COMPLIANCE_S13.tsv", STYLE_FIELDS, items)
    plt.close(fig)
    assert all(r["verdict"] == "PASS" for r in items), items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    out = output_directory(parser.parse_args().outdir)
    groups, choice, proteins = load_inputs()
    out.mkdir(parents=True, exist_ok=True)
    names = [STEM+".pdf", STEM+".png", "FigS13_values.tsv", "FIGURE_COMPLIANCE_S13.tsv"]
    with tempfile.TemporaryDirectory(dir=out, prefix=".render-") as dirname:
        stage = Path(dirname)
        os.environ.update(MPLCONFIGDIR=str(stage/"mpl"), XDG_CACHE_HOME=str(stage/"cache"),
                          XDG_CONFIG_HOME=str(stage/"config"), TMPDIR=str(stage), SOURCE_DATE_EPOCH="0", LC_ALL="C")
        tempfile.tempdir = str(stage)
        draw(stage, groups, choice, proteins)
        for name in names:
            dest = out/name
            if dest.is_symlink() or (dest.exists() and dest.read_bytes() != (stage/name).read_bytes()):
                raise FileExistsError(f"Conflicting output: {dest}")
        for name in names:
            dest = out/name
            if not dest.exists():
                os.replace(stage/name, dest)
            print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
