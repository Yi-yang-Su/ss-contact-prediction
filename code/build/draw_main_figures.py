"""Rebuild Figures 2–6 from the r17 inputs. --check validates only. --preview and --synthetic watermark outputs."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[2]
from publication_style import prepare_figure, ROUTES as ROUTE_COLOR, INK, EDGE, GRID  # noqa: E402

OUT = ROOT / 'tables/main'
PUB = ROOT / 'figures/publication'
WIDTH = 7.05
PAGES = {'A4': 11.69, 'Letter': 11.0}
MAX_PAGE_FRACTION = 0.43
MIN_PT = 7.75
T975_DF2 = 4.302652729696142   # identical to compute_track_20261127_C2_paired_statistics.T_975_DF2

MAIN = ('pdb_timesplit_2025_02_nr25', 'cameo_timesplit_2025_02_nr25')
COHORT_LABEL = {MAIN[0]: 'PDB', MAIN[1]: 'CAMEO'}
QUARTERS = ('2025q2', '2025q3', '2025q4', '2026q1', '2026q2', '2026q3')
QCOHORT = {k: tuple('{}_future_{}_nr25'.format(k, q) for q in QUARTERS) for k in ('pdb', 'cameo')}
COMMON = 'common_369_or_2869'
SEEDS = ('123', '2024', '3407')
P1 = {'D01': 'next_p1_d01_ss_seed', 'E11': 'next_p1_e11_joint_seed', 'I02': 'next_p1_i02_contact_seed'}
ROUTE_LABEL = {'D01': 'SS D01', 'E11': 'Joint E11', 'I02': 'Contact I02'}
ROUTE_MARK = {'D01': 'o', 'E11': 's', 'I02': '^'}
SEED_COLOR = {'123': '#2f6db5', '2024': '#b8860b', '3407': '#c0392b'}   # validated: dataviz validate_palette.js
SEED_MARK = {'123': 'v', '2024': 'D', '3407': 'P'}
SEED_LINE = {'123': '-', '2024': '--', '3407': ':'}
CLASSES = ('H', 'E', 'G', 'T', 'C')
RANGES = ('Short', 'Medium', 'Long')
RANGE_LABEL = {'Short': 'Short (6–11)', 'Medium': 'Medium (12–23)', 'Long': 'Long (≥24)'}
RANGE_SHORT = {'Short': 'short 6–11', 'Medium': 'medium 12–23', 'Long': 'long ≥24'}
signed = lambda x, d=3: ('{:+.%df}' % d).format(x).replace('-', '−')
CONTRASTS = (('E11_minus_D01', 'E11 − D01'), ('I02_minus_D01', 'I02 − D01'), ('I02_minus_E11', 'I02 − E11'))
EXTERNAL = (('ESM-2 native', 'd'), ('SPOT-Contact-LM', 'x'), ('PCP-GC-LM', '*'))
HISTORICAL = ('next_i02_contact_esm_attention_res2d_triangle_c64_b4',
              'next_i01_contact_embedding_pair_res2d_triangle_c64_b4', 'I02 − I01\n(seed 42)')
MECH_FULL_4P0 = (HISTORICAL,
                 ('dora_i02_all33_seed', P1['I02'], 'All-33 − I02\n(3 seeds)'),
                 ('i02_plus_rel_dist_seed', P1['I02'], '+rel. dist. − I02\n(3 seeds)'))
NOCRF, D01REF = 'ss_no_crf_seed', 'reference_d01_ss_seed'
CONFUSION_ROUTE = 'E11'   # Fig 3C route; mean of per-seed row-normalized matrices (no pooling of counts)

CONTRACT = {
    'main_ss_matched_summary.tsv': dict(status='codex_assemble_v2', columns=(
        'model', 'cohort', 'subset', 'seed_or_agg', 'result_kind', 'SS3_fixed_macro_F1', 'SS5_fixed_macro_F1',
        'n_targets', 'ECE', 'metric', 'effect', 'mean', 't_ci95_low', 't_ci95_high')),
    'main_ss_per_class_and_confusion.tsv': dict(status='codex_assemble_v2', columns=(
        'model', 'cohort', 'subset', 'label_space', 'true_label', 'predicted_label', 'kind', 'support',
        'row_proportion', 'f1')),
    'main_contact_matched_summary.tsv': dict(status='codex_assemble_v2', columns=(
        'model', 'cohort', 'subset', 'distance_range', 'seed_or_agg', 'result_kind', 'AP_grouped',
        'n_valid_proteins', 'metric', 'mean', 't_ci95_low', 't_ci95_high')),
    'per_protein_contact_delta_i02_e11.tsv.gz': dict(status='codex_assemble_v2', columns=(
        'cohort', 'protein_id', 'seed', 'range', 'delta_i02_minus_e11')),
    'mechanistic_decoupling_i01_i02_and_a4.tsv': dict(status='codex_assemble_v2', columns=(
        'model', 'cohort', 'subset', 'task', 'distance_range', 'endpoint', 'value')),
    'quarterly_contact_delta_by_seed.tsv': dict(status='codex_assemble_v2', columns=(
        'cohort', 'subset', 'seed', 'range', 'metric', 'delta_i02_minus_e11', 'n_targets', 'mean')),
    'external_matched_frozen_and_public.tsv': dict(status='r17_verified', columns=(
        'method', 'cohort', 'subset', 'distance_range', 'metric', 'value')),
    'sac3_8u8d_contact_overlay.tsv': dict(status='r17_verified', columns=(
        'target_id', 'length', 'residue_i', 'residue_j', 'layer', 'seed')),
}
FIG_FILES = {
    'Fig2_matched_ss': ('main_ss_matched_summary.tsv',),
    'Fig3_class_confusion_contact': ('main_ss_per_class_and_confusion.tsv', 'main_contact_matched_summary.tsv',
                                     'external_matched_frozen_and_public.tsv'),
    'Fig4_ecdf_matrix': ('per_protein_contact_delta_i02_e11.tsv.gz',),
    'Fig5_mechanism_sac3': ('main_contact_matched_summary.tsv', 'mechanistic_decoupling_i01_i02_and_a4.tsv', 'main_ss_per_class_and_confusion.tsv',
                            'main_ss_matched_summary.tsv', 'sac3_8u8d_contact_overlay.tsv'),
    'Fig6_quarterly_trends': ('quarterly_contact_delta_by_seed.tsv',),
}
HEIGHT = {'Fig2_matched_ss': 3.85, 'Fig3_class_confusion_contact': 4.70, 'Fig4_ecdf_matrix': 4.20,
          'Fig5_mechanism_sac3': 3.90, 'Fig6_quarterly_trends': 3.20}


# ------------------------------------------------------------------ table access
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Source:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.cache, self.sha = {}, {}

    def rows(self, name):
        if name not in self.cache:
            path = self.tier2 if name == self.tier2.name else self.folder / name
            opener = gzip.open if name.endswith('.gz') else open
            with opener(path, 'rt', encoding='utf-8', newline='') as f:
                self.cache[name] = list(csv.DictReader(f, delimiter='\t'))
            self.sha[name] = sha256(path)
        return self.cache[name]

    def pick(self, name, **where):
        return [r for r in self.rows(name) if all(r.get(k) == v for k, v in where.items())]

    def one(self, name, field, **where):
        hits = self.pick(name, **where)
        assert len(hits) == 1, (name, where, len(hits))
        value = hits[0][field]
        assert value not in ('', 'None', 'nan'), (name, where, field, value)
        return float(value), hits[0]


def check_contract(folder, names=None):
    report, ok = [], True
    for name in names or CONTRACT:
        spec = CONTRACT[name]
        path = Path(folder) / name
        if not path.exists():
            report.append((name, spec['status'], 'MISSING', ''))
            ok = False
            continue
        opener = gzip.open if name.endswith('.gz') else open
        with opener(path, 'rt', encoding='utf-8', newline='') as f:
            header = next(csv.reader(f, delimiter='\t'))
        missing = [c for c in spec['columns'] if c not in header]
        report.append((name, spec['status'], 'OK' if not missing else 'MISSING_COLUMNS', ','.join(missing)))
        ok &= not missing
    return ok, report


# ------------------------------------------------------------------ value log and statistics
class Log:
    def __init__(self, figure, src):
        self.figure, self.src, self.rows = figure, src, []

    def add(self, panel, series, key, value, source, selector, lo=None, hi=None, n=None):
        self.rows.append(dict(figure=self.figure, panel=panel, series=series, key=key, value=repr(value),
                              ci_low='' if lo is None else repr(lo), ci_high='' if hi is None else repr(hi),
                              n='' if n is None else str(n), source_file=source,
                              selector=json.dumps(selector, sort_keys=True), source_sha256=self.src.sha.get(source, '')))

    def write(self, path):
        fields = ['figure', 'panel', 'series', 'key', 'value', 'ci_low', 'ci_high', 'n', 'source_file', 'selector',
                  'source_sha256']
        with path.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fields, delimiter='\t', lineterminator='\n')
            w.writeheader()
            w.writerows(self.rows)


def seed_stats(values):
    v = np.asarray(values, dtype=float)
    assert v.shape == (3,) and np.isfinite(v).all()
    mean = math.fsum(v) / 3
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in v) / 2)
    half = T975_DF2 * sd / math.sqrt(3)
    return mean, sd, mean - half, mean + half


# ------------------------------------------------------------------ geometry and audit
def new_figure(stem):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.65})
    return plt.figure(figsize=(WIDTH, HEIGHT[stem]))


def axes_in(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.grid(axis='x', color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return ax


def title(ax, letter, text):
    ax.set_title((letter + '  ' if letter else '') + text, loc='left', pad=4)


def visible_ticks(axis, view):
    lo, hi = sorted(view)
    eps = 1e-9 * max(1.0, abs(hi - lo))
    return [t for t, loc in zip(axis.get_majorticklabels(), axis.get_majorticklocs()) if lo - eps <= loc <= hi + eps]


def layout_texts(fig):
    out = [t for t in fig.texts if t.get_gid() != 'watermark']
    for a in fig.axes:
        out += list(a.texts)
        if a.axison:
            out += visible_ticks(a.xaxis, a.get_xlim()) + visible_ticks(a.yaxis, a.get_ylim())
            out += [a.xaxis.label, a.yaxis.label, a.title, a._left_title, a._right_title]
        if a.get_legend():
            out += list(a.get_legend().get_texts())
    for leg in fig.legends:
        out += list(leg.get_texts())
    return [t for t in out if t.get_visible() and t.get_text().strip() and t.get_gid() != 'watermark']


def audit(fig, stem):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    texts = layout_texts(fig)
    boxes = [t.get_window_extent(rend) for t in texts]
    issues = []
    for t, b in zip(texts, boxes):
        if t.get_fontsize() < MIN_PT - 1e-9:
            issues.append(('font', t.get_text(), round(t.get_fontsize(), 2)))
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fw or b.y1 > fh:
            issues.append(('canvas', t.get_text()))
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = boxes[i], boxes[j]
            if a.x0 < b.x1 + 2 and b.x0 < a.x1 + 2 and a.y0 < b.y1 + 1 and b.y0 < a.y1 + 1:
                issues.append(('overlap', texts[i].get_text(), texts[j].get_text()))
    for ax in fig.axes:
        if ax.axison and len(ax.get_xticks()) > 6:
            issues.append(('ticks>6', ax.get_title(loc='left')))
    if issues:
        raise ValueError(stem + ' layout check failed: ' + json.dumps(issues, ensure_ascii=False))
    return min(t.get_fontsize() for t in texts), len(texts)


def finish(fig, stem, outdir, log, watermark=None):
    h = HEIGHT[stem]
    for page, ph in PAGES.items():
        assert h / ph <= MAX_PAGE_FRACTION, (stem, page, h / ph)
    prepare_figure(fig, minimum_text_size=MIN_PT)
    fig.set_size_inches(WIDTH, h, forward=True)
    if watermark:
        fig.text(0.5, 0.5, watermark, gid='watermark', ha='center', va='center', rotation=18, fontsize=26,
                 color='#d0d0d0', alpha=0.55, weight='bold', zorder=100)
    min_font, n = audit(fig, stem)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / (stem + '.png'), dpi=600)
    plt.rcParams['svg.hashsalt'] = stem
    fig.savefig(outdir / (stem + '.svg'), metadata={'Date': None})
    fig.savefig(outdir / (stem + '.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    values_path = outdir / (stem + '_values.tsv')
    log.write(values_path)
    if stem == 'Fig5_mechanism_sac3':
        assert all(prefix+seed in values_path.read_text() for prefix, _, _ in MECH_FULL_4P0[1:] for seed in SEEDS)
    print('{}: {:.2f} x {:.2f} in (A4 {:.1%}, Letter {:.1%}); min font {} pt over {} labels; {} value rows'.format(
        stem, WIDTH, h, h / PAGES['A4'], h / PAGES['Letter'], min_font, n, len(log.rows)))


def sparse_ticks(ax, lo, hi, most=3):
    """Two or three ticks at the finest 1-2-5 step that keeps labels apart."""
    for exp in range(-4, 2):
        for m in (1, 2, 5):
            step = m * 10.0 ** exp
            ticks = [k * step for k in range(math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9) + 1)]
            if 2 <= len(ticks) <= most:
                digits = max(0, -exp)
                ax.set_xticks(ticks)
                ax.set_xticklabels([('{:.%df}' % digits).format(t).replace('-', '−') for t in ticks])
                return
    ax.xaxis.set_major_locator(MaxNLocator(nbins=2))


def nice_xlim(ax, values, pad=0.08, include=None, nbins=4):
    v = [x for x in values if x is not None and np.isfinite(x)]
    if include is not None:
        v.append(include)
    lo, hi = min(v), max(v)
    span = hi - lo or abs(hi) or 1.0
    ax.set_xlim(lo - pad * span, hi + pad * span)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))


# ------------------------------------------------------------------ Figure 2
def fig2(src, outdir, watermark):
    stem = 'Fig2_matched_ss'
    F = 'main_ss_matched_summary.tsv'
    log = Log('Fig2', src)
    fig = new_figure(stem)
    xs = [0.70, 2.20, 4.09, 5.59]
    aw = 1.18
    metrics = (('SS3_fixed_macro_F1', 'SS3'), ('SS5_fixed_macro_F1', 'SS5'))
    routes = list(P1)
    for m_i, (metric, mlabel) in enumerate(metrics):
        level_axes, per_axis = [], []
        for c_i, cohort in enumerate(MAIN):
            ax = axes_in(fig, xs[2 * m_i + c_i], 2.45, aw, 1.00)
            level_axes.append(ax)
            values = []
            per_axis.append(values)
            n = None
            for r_i, route in enumerate(routes):
                y = len(routes) - 1 - r_i
                seeds = []
                for s_i, seed in enumerate(SEEDS):
                    sel = dict(model=P1[route] + seed, cohort=cohort, subset=COMMON, result_kind='checkpoint_score')
                    val, row = src.one(F, metric, **sel)
                    n = int(row['n_targets'])
                    seeds.append(val)
                    log.add('A' if m_i == 0 else 'B', route, '{} {} seed {}'.format(COHORT_LABEL[cohort], mlabel, seed),
                            val, F, sel, n=n)
                    ax.plot(val, y - 0.22 + 0.11 * s_i, SEED_MARK[seed], ms=3.6, mfc='white', mec=SEED_COLOR[seed],
                            mew=0.8, zorder=3)
                mean, sd, _, _ = seed_stats(seeds)
                values += seeds + [mean - sd, mean + sd]
                ax.errorbar(mean, y + 0.18, xerr=sd, fmt=ROUTE_MARK[route], ms=5, color=ROUTE_COLOR[route],
                            elinewidth=1.0, capsize=2, zorder=4)
                log.add('A' if m_i == 0 else 'B', route, '{} {} mean (SD)'.format(COHORT_LABEL[cohort], mlabel), mean,
                        F, dict(models=P1[route] + '*', cohort=cohort, subset=COMMON), lo=mean - sd, hi=mean + sd, n=n)
                if route == 'D01':
                    # merged from Codex 11-29 handoff: full cohort (diamond) and 769-1,024 aa chains (triangle);
                    # both sit on their own row above the D01 mean so they never cover it.
                    for name, subset, marker in (('D01 full cohort', 'original', 'D'),
                                                 ('D01 >768 aa', 'additional_769_1024', '^')):
                        scope = [src.one(F, metric, model=P1['D01'] + s, cohort=cohort, subset=subset,
                                         result_kind='checkpoint_score') for s in SEEDS]
                        n_scope, = {int(row['n_targets']) for _, row in scope}
                        scoped_mean = math.fsum(value for value, _ in scope) / len(scope)
                        values.append(scoped_mean)
                        ax.plot(scoped_mean, y + 0.40, marker, ms=4.2, mfc='none', mec='#8a8a8a', mew=0.9, zorder=2)
                        log.add('AB'[m_i], name, '{} {} mean'.format(COHORT_LABEL[cohort], mlabel),
                                scoped_mean, F, dict(model=P1['D01'] + '*', cohort=cohort, subset=subset), n=n_scope)
            ax.set_ylim(-0.6, len(routes) - 0.4)
            ax.set_yticks(range(len(routes)))
            ax.set_yticklabels([ROUTE_LABEL[r] for r in reversed(routes)] if c_i == 0 else [])
            ax.tick_params(axis='y', length=0)
            ax.set_xlabel('Macro-F1 (n = {:,})'.format(n))
            title(ax, 'AB'[m_i] if c_i == 0 else '', '{} · {}'.format(mlabel, COHORT_LABEL[cohort]))
        # per-panel centring with a common span, so route spread is comparable across cohorts
        span = max(max(v) - min(v) for v in per_axis) * 1.16 or 0.01
        for ax, v in zip(level_axes, per_axis):
            mid = (max(v) + min(v)) / 2
            ax.set_xlim(mid - span / 2, mid + span / 2)
            sparse_ticks(ax, mid - span / 2, mid + span / 2)
        # contrasts
        cvals, caxes = [], []
        for c_i, cohort in enumerate(MAIN):
            ax = axes_in(fig, xs[2 * m_i + c_i], 0.98, aw, 0.82)
            caxes.append(ax)
            for k, (name, label) in enumerate(CONTRASTS):
                y = len(CONTRASTS) - 1 - k
                sel = dict(model=name, cohort=cohort, subset=COMMON, result_kind='paired_seed_t', metric=metric)
                mean, row = src.one(F, 'mean', **sel)
                lo, hi = float(row['t_ci95_low']), float(row['t_ci95_high'])
                cvals += [lo, hi]
                ax.plot([lo, hi], [y, y], color=INK, lw=1.1, solid_capstyle='butt', zorder=3)
                ax.plot(mean, y, 'o', ms=4.2, color=INK, zorder=4)
                log.add('CD'[m_i], label, '{} {} paired-seed mean, 95% t-CI'.format(COHORT_LABEL[cohort], mlabel), mean,
                        F, sel, lo=lo, hi=hi, n=3)
                for s_i, seed in enumerate(SEEDS):
                    sel_s = dict(model=name, cohort=cohort, subset=COMMON, seed_or_agg=seed,
                                 result_kind='fixed_checkpoint_paired_delta', metric=metric)
                    eff, _ = src.one(F, 'effect', **sel_s)
                    cvals.append(eff)
                    ax.plot(eff, y - 0.26, SEED_MARK[seed], ms=3.2, mfc='white', mec=SEED_COLOR[seed], mew=0.7, zorder=3)
                    log.add('CD'[m_i], label, '{} {} seed {} difference'.format(COHORT_LABEL[cohort], mlabel, seed), eff,
                            F, sel_s)
            ax.axvline(0, color=EDGE, lw=0.8, zorder=1)
            ax.set_ylim(-0.6, len(CONTRASTS) - 0.4)
            ax.set_yticks(range(len(CONTRASTS)))
            ax.set_yticklabels([l for _, l in reversed(CONTRASTS)] if c_i == 0 else [])
            ax.tick_params(axis='y', length=0)
            ax.set_xlabel('Δ macro-F1')
            title(ax, 'CD'[m_i] if c_i == 0 else '', '{} · {}'.format(mlabel, COHORT_LABEL[cohort]))
        for ax in caxes:
            nice_xlim(ax, cvals, include=0.0, nbins=3)
    handles = [Line2D([], [], ls='', marker=ROUTE_MARK[r], color=ROUTE_COLOR[r], ms=5, label=ROUTE_LABEL[r]) for r in P1]
    handles += [Line2D([], [], ls='', marker=SEED_MARK[s], mfc='white', mec=SEED_COLOR[s], ms=4, label='seed ' + s)
                for s in SEEDS]
    handles += [Line2D([], [], ls='', marker='D', mfc='none', mec='#8a8a8a', ms=4, label='D01 full cohort'),
                Line2D([], [], ls='', marker='^', mfc='none', mec='#8a8a8a', ms=4, label='D01 >768 aa'),
                Line2D([], [], color=INK, marker='o', ms=4, lw=1.1, label='mean, 95% t-CI')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False,
               handlelength=1.0, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
    finish(fig, stem, outdir, log, watermark)


# ------------------------------------------------------------------ Figure 3
def fig3(src, outdir, watermark):
    stem = 'Fig3_class_confusion_contact'
    FC, FT, FX = ('main_ss_per_class_and_confusion.tsv', 'main_contact_matched_summary.tsv',
                  'external_matched_frozen_and_public.tsv')
    log = Log('Fig3', src)
    fig = new_figure(stem)
    routes = list(P1)
    f1_axes, f1_vals = [], []
    for c_i, cohort in enumerate(MAIN):
        ax = axes_in(fig, 0.42 + c_i * 2.12, 2.78, 1.78, 1.52)
        f1_axes.append(ax)
        for k, cls in enumerate(CLASSES):
            y = len(CLASSES) - 1 - k
            for r_i, route in enumerate(routes):
                off = (1 - r_i) * 0.26
                vals = []
                for seed in SEEDS:
                    sel = dict(model=P1[route] + seed, cohort=cohort, subset=COMMON, label_space='5', kind='class',
                               true_label=cls)
                    val, row = src.one(FC, 'f1', **sel)
                    vals.append(val)
                    log.add('AB'[c_i], route, '{} {} F1 seed {}'.format(COHORT_LABEL[cohort], cls, seed), val, FC, sel,
                            n=row['support'])
                mean, sd, _, _ = seed_stats(vals)
                f1_vals += [mean - sd, mean + sd] + vals
                ax.errorbar(mean, y + off, xerr=sd, fmt=ROUTE_MARK[route], ms=4.2, color=ROUTE_COLOR[route],
                            elinewidth=0.9, capsize=1.5, zorder=4)
                log.add('AB'[c_i], route, '{} {} F1 mean (SD)'.format(COHORT_LABEL[cohort], cls), mean, FC,
                        dict(models=P1[route] + '*', cohort=cohort, class_=cls), lo=mean - sd, hi=mean + sd)
        ax.set_ylim(-0.6, len(CLASSES) - 0.4)
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels(list(reversed(CLASSES)))
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Per-class F1')
        title(ax, 'AB'[c_i], 'Five-state F1 · ' + COHORT_LABEL[cohort])
    for ax in f1_axes:
        nice_xlim(ax, f1_vals, pad=0.05)
    # C: confusion matrix (CAMEO), mean of per-seed row-normalized proportions
    cohort = MAIN[1]
    mat = np.zeros((5, 5))
    for i, t in enumerate(CLASSES):
        for j, p in enumerate(CLASSES):
            vals = []
            for seed in SEEDS:
                sel = dict(model=P1[CONFUSION_ROUTE] + seed, cohort=cohort, subset=COMMON, label_space='5',
                           kind='confusion', true_label=t, predicted_label=p)
                vals.append(src.one(FC, 'row_proportion', **sel)[0])
            mat[i, j] = math.fsum(vals) / 3
            log.add('C', CONFUSION_ROUTE, 'CAMEO true {} predicted {} row proportion (mean of seeds)'.format(t, p),
                    mat[i, j], FC, dict(model=P1[CONFUSION_ROUTE] + '*', cohort=cohort, true=t, predicted=p))
    assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-9)
    ax = axes_in(fig, 5.30, 2.78, 1.52, 1.52)
    ax.grid(False)
    edges = np.arange(len(CLASSES) + 1) - 0.5
    ax.pcolormesh(edges, edges, mat, cmap='Blues', vmin=0, vmax=1, shading='flat')
    ax.set_aspect('equal')
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[-1], edges[0])
    for i in range(5):
        for j in range(5):
            ax.text(j, i, '{:.0f}'.format(100 * mat[i, j]), ha='center', va='center', fontsize=MIN_PT,
                    color='white' if mat[i, j] > 0.55 else INK)
    ax.set_xticks(range(5))
    ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(5))
    ax.set_yticklabels(CLASSES)
    ax.tick_params(length=0)
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)
    ax.set_xlabel('Predicted (row %)')
    ax.set_ylabel('DSSP state')
    title(ax, 'C', 'CAMEO · ' + CONFUSION_ROUTE)
    # D, E: contact AP by range with external baselines
    c_axes, c_vals = [], []
    for c_i, cohort in enumerate(MAIN):
        ax = axes_in(fig, 0.95 + c_i * 2.55, 0.62, 2.15, 1.55)
        c_axes.append(ax)
        n = None
        for k, rng in enumerate(RANGES):
            y = len(RANGES) - 1 - k
            for r_i, route in enumerate(('E11', 'I02')):
                off = 0.2 - 0.4 * r_i
                vals = []
                for s_i, seed in enumerate(SEEDS):
                    sel = dict(model=P1[route] + seed, cohort=cohort, subset=COMMON, distance_range=rng,
                               result_kind='checkpoint_score')
                    val, row = src.one(FT, 'AP_grouped', **sel)
                    n = int(row['n_valid_proteins'])
                    vals.append(val)
                    ax.plot(val, y + off - 0.08 + 0.08 * s_i, SEED_MARK[seed], ms=3.0, mfc='white',
                            mec=SEED_COLOR[seed], mew=0.7, zorder=3)
                    log.add('DE'[c_i], route, '{} {} AP seed {}'.format(COHORT_LABEL[cohort], rng, seed), val, FT, sel, n=n)
                mean, sd, _, _ = seed_stats(vals)
                c_vals += vals + [mean - sd, mean + sd]
                ax.errorbar(mean, y + off, xerr=sd, fmt=ROUTE_MARK[route], ms=4.6, color=ROUTE_COLOR[route],
                            elinewidth=0.9, capsize=1.5, zorder=4)
                log.add('DE'[c_i], route, '{} {} AP mean (SD)'.format(COHORT_LABEL[cohort], rng), mean, FT,
                        dict(models=P1[route] + '*', cohort=cohort, range=rng), lo=mean - sd, hi=mean + sd, n=n)
            for method, mark in EXTERNAL:
                sel = dict(method=method, cohort=cohort, subset=COMMON, distance_range=rng, metric='AP_grouped')
                val, _ = src.one(FX, 'value', **sel)
                c_vals.append(val)
                ax.plot(val, y, mark, ms=5, color='#5f6b73', mfc='white' if mark == 'd' else '#5f6b73', mew=0.9,
                        zorder=2)
                log.add('DE'[c_i], method, '{} {} AP'.format(COHORT_LABEL[cohort], rng), val, FX, sel)
        ax.set_ylim(-0.6, len(RANGES) - 0.4)
        ax.set_yticks(range(len(RANGES)))
        ax.set_yticklabels([RANGE_LABEL[r] for r in reversed(RANGES)] if c_i == 0 else [])
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Contact AP (n = {:,})'.format(n))
        title(ax, 'DE'[c_i], 'Contact AP · ' + COHORT_LABEL[cohort])
    for ax in c_axes:
        nice_xlim(ax, c_vals, pad=0.06)
    handles = [Line2D([], [], ls='', marker=ROUTE_MARK[r], color=ROUTE_COLOR[r], ms=5, label=ROUTE_LABEL[r]) for r in P1]
    handles += [Line2D([], [], ls='', marker=SEED_MARK[s], mfc='white', mec=SEED_COLOR[s], ms=4, label='seed ' + s)
                for s in SEEDS]
    handles += [Line2D([], [], ls='', marker=m, ms=5, color='#5f6b73', mfc='white' if m == 'd' else '#5f6b73', label=l)
                for l, m in EXTERNAL]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(5.75 / WIDTH, 1.40 / HEIGHT[stem]), ncol=1,
               frameon=False, handlelength=1.0, handletextpad=0.35, labelspacing=0.35, borderaxespad=0)
    finish(fig, stem, outdir, log, watermark)


# ------------------------------------------------------------------ Figure 4
def fig4(src, outdir, watermark):
    stem = 'Fig4_ecdf_matrix'
    F = 'per_protein_contact_delta_i02_e11.tsv.gz'
    log = Log('Fig4', src)
    fig = new_figure(stem)
    data = {}
    for r in src.rows(F):
        if r['range'] in RANGES and r['delta_i02_minus_e11'] not in ('', 'None', 'nan'):
            data.setdefault((r['cohort'], r['range'], r['seed']), []).append(float(r['delta_i02_minus_e11']))
    letters = 'ABCDEF'
    for c_i, cohort in enumerate(MAIN):
        for k, rng in enumerate(RANGES):
            ax = axes_in(fig, 0.55 + k * 2.22, 2.42 - c_i * 1.70, 1.95, 1.25)
            ax.grid(axis='y', color=GRID, linewidth=0.55)
            pooled = np.concatenate([data[(cohort, rng, s)] for s in SEEDS])
            lo, hi = np.percentile(pooled, [1, 99])
            span = max(abs(lo), abs(hi))
            lines = []
            for seed in SEEDS:
                v = np.sort(np.asarray(data[(cohort, rng, seed)]))
                y = np.arange(1, len(v) + 1) / len(v)
                x_curve = np.r_[min(-span, v[0]), v, max(span, v[-1])]
                y_curve = np.r_[0.0, y, 1.0]
                ax.step(x_curve, y_curve, where='post', color=SEED_COLOR[seed], ls=SEED_LINE[seed], lw=1.1)
                med = float(np.median(v))
                win = float(np.mean(v > 0))
                ax.plot(med, 0.5, SEED_MARK[seed], ms=3.8, mfc='white', mec=SEED_COLOR[seed], mew=0.8, zorder=4)
                sel = dict(cohort=cohort, range=rng, seed=seed)
                log.add(letters[3 * c_i + k], 'seed ' + seed, 'median ΔAP', med, F, sel, n=len(v))
                log.add(letters[3 * c_i + k], 'seed ' + seed, 'fraction ΔAP > 0', win, F, sel, n=len(v))
                log.add(letters[3 * c_i + k], 'seed ' + seed, 'fraction outside displayed 1–99% range',
                        float(np.mean(np.abs(v) > span)), F, sel, n=len(v))
                lines.append('{}: {}, {:.0f}%'.format(seed, signed(med), 100 * win))
            ax.axvline(0, color=EDGE, lw=0.8)
            ax.set_xlim(-span, span)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(['0', '0.5', '1'] if k == 0 else [])
            if k == 0:
                ax.set_ylabel('Cumulative fraction')
            if c_i == 1:
                ax.set_xlabel('ΔAP (I02 − E11) per protein')
            n = len(data[(cohort, rng, SEEDS[0])])
            title(ax, letters[3 * c_i + k], '{} · {}'.format(COHORT_LABEL[cohort], RANGE_SHORT[rng]))
            ax.text(0.03, 0.97, 'median, I02 > E11\n' + '\n'.join(lines), transform=ax.transAxes, ha='left', va='top',
                    fontsize=MIN_PT, color=INK, linespacing=1.15, zorder=5,
                    bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85))
            ax.text(0.97, 0.04, 'n = {:,}'.format(n), transform=ax.transAxes, ha='right', va='bottom', fontsize=MIN_PT,
                    color=INK)
    handles = [Line2D([], [], color=SEED_COLOR[s], ls=SEED_LINE[s], marker=SEED_MARK[s], mfc='white', ms=4, lw=1.1,
                      label='seed ' + s + ' (marker: median)') for s in SEEDS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               handlelength=2.0, columnspacing=1.2, borderaxespad=0.1)
    finish(fig, stem, outdir, log, watermark)


# ------------------------------------------------------------------ Figure 5
def fig5(src, outdir, watermark):
    stem = 'Fig5_mechanism_sac3'
    FM, FC, FS, FO = ('mechanistic_decoupling_i01_i02_and_a4.tsv', 'main_ss_per_class_and_confusion.tsv',
                      'main_ss_matched_summary.tsv', 'sac3_8u8d_contact_overlay.tsv')
    log = Log('Fig5', src)
    fig = new_figure(stem)
    # Panel A uses the historical pair once and contemporaneous paired refits for each ablation.
    ax = axes_in(fig, 1.29, 0.75, 1.38, 2.70)
    vals, labels = [], []
    for group, (model_prefix, reference, label) in enumerate(MECH_FULL_4P0):
        seeds = ('42',) if group == 0 else SEEDS
        for distance_index, distance in enumerate(RANGES):
            y = 8 - 3 * group - distance_index
            labels.append(distance[0])
            for j, cohort in enumerate(MAIN):
                differences, bindings = [], []
                for seed in seeds:
                    model = model_prefix if group == 0 else model_prefix + seed
                    common = dict(cohort=cohort, subset=COMMON, distance_range=distance)
                    left = dict(common, model=model, task='Contact', endpoint='AP_grouped')
                    if group == 0:
                        right = dict(left, model=reference)
                        ref_file, ref_field = FM, 'value'
                    else:
                        right = dict(common, model=reference+seed, batch_size='1',
                                     seed_or_agg=seed, result_kind='checkpoint_score')
                        ref_file, ref_field = 'main_contact_matched_summary.tsv', 'AP_grouped'
                    left_file, field = FM, 'value'
                    if group and seed != '123':
                        left_file = src.tier2.name
                        field = distance + '_AP_grouped'
                        left = dict(job=model, seed=seed, cohort=cohort, targets='369' if cohort==MAIN[0] else '2869')
                    a, _ = src.one(left_file, field, **left)
                    b, _ = src.one(ref_file, ref_field, **right)
                    binding = dict(seed=seed, minuend=dict(table=Path(left_file).name, sha256=src.sha[left_file], selector=left, field=field),
                                   subtrahend=dict(table=ref_file, sha256=src.sha[ref_file], selector=right, field=ref_field))
                    source_label = Path(left_file).name
                    src.sha[source_label] = src.sha[left_file]
                    delta = a - b
                    differences.append(delta)
                    bindings.append(binding)
                    key = f'{COHORT_LABEL[cohort]} {distance}'
                    log.add('A', label.replace('\n',' '), f'{key} seed {seed}', delta, source_label, binding, n=1)
                yy = y + (.14 if j == 0 else -.14)
                mean = differences[0]
                if group:
                    mean, _, lo, hi = seed_stats(differences)
                    ax.plot([lo,hi], [yy,yy], color=INK, lw=1)
                    vals.extend([lo,hi])
                    log.add('A', label.replace('\n',' '), f'{key} mean', mean, FM, dict(pairs=bindings), lo, hi, 3)
                vals.append(mean)
                ax.plot(mean, yy, 'o', ms=4.1, color=INK, mfc=INK if j == 0 else 'white', mew=.9)
        ax.text(-.18, 7-3*group, label, transform=ax.get_yaxis_transform(),
                ha='right', va='center', fontsize=MIN_PT, color=INK)
        if group < 2:
            ax.axhline(5.5-3*group,color=GRID,lw=.7)
    ax.axvline(0,color=EDGE,lw=.8)
    ax.set_ylim(-.6,8.6)
    ax.set_yticks(range(9),list(reversed(labels)))
    ax.tick_params(axis='y',length=0)
    nice_xlim(ax, vals, include=0.0)
    ax.set_xlabel('Δ grouped AP')
    title(ax, 'A', 'Contact ΔAP')
    # B: No-CRF minus D01 per-class F1 (three seeds) and ECE
    bx = axes_in(fig, 3.17, 1.50, 1.45, 1.95)
    vals = []
    for k, cls in enumerate(CLASSES):
        y = len(CLASSES) - 1 - k
        for c_i, cohort in enumerate(MAIN):
            diffs = []
            for seed in SEEDS:
                sel = dict(cohort=cohort, subset=COMMON, label_space='5', kind='class', true_label=cls)
                a, _ = src.one(FC, 'f1', model=NOCRF + seed, **sel)
                b, _ = src.one(FC, 'f1', model=D01REF + seed, **sel)
                diffs.append(a - b)
            mean, sd, lo, hi = seed_stats(diffs)
            vals += [lo, hi]
            yy = y + (0.15 if c_i == 0 else -0.15)
            bx.plot([lo, hi], [yy, yy], color=INK, lw=1.0, zorder=2)
            bx.plot(mean, yy, 'o', ms=4.2, color=INK, mfc=INK if c_i == 0 else 'white', mew=0.9, zorder=3)
            log.add('B', 'No-CRF − D01', '{} {} ΔF1 mean, 95% t-CI'.format(COHORT_LABEL[cohort], cls), mean, FC,
                    dict(models=[NOCRF + '*', D01REF + '*'], cohort=cohort, class_=cls), lo=lo, hi=hi, n=3)
    bx.axvline(0, color=EDGE, lw=0.8)
    bx.set_ylim(-0.6, len(CLASSES) - 0.4)
    bx.set_yticks(range(len(CLASSES)))
    bx.set_yticklabels(list(reversed(CLASSES)))
    bx.tick_params(axis='y', length=0)
    nice_xlim(bx, vals, include=0.0)
    bx.set_xlabel('Δ F1 (No-CRF − D01)')
    title(bx, 'B', 'No-CRF − D01')
    ex = axes_in(fig, 3.17, 0.62, 1.45, 0.30)
    evals = []
    for c_i, cohort in enumerate(MAIN):
        diffs = []
        for seed in SEEDS:
            sel = dict(cohort=cohort, subset=COMMON, result_kind='checkpoint_score')
            a, _ = src.one(FS, 'ECE', model=NOCRF + seed, **sel)
            b, _ = src.one(FS, 'ECE', model=D01REF + seed, **sel)
            diffs.append(a - b)
        mean, sd, lo, hi = seed_stats(diffs)
        evals += [lo, hi]
        yy = 0.15 if c_i == 0 else -0.15
        ex.plot([lo, hi], [yy, yy], color=INK, lw=1.0)
        ex.plot(mean, yy, 'o', ms=4.2, color=INK, mfc=INK if c_i == 0 else 'white', mew=0.9)
        log.add('B', 'No-CRF − D01', '{} top-label ECE (15 bins) difference, 95% t-CI'.format(COHORT_LABEL[cohort]),
                mean, FS, dict(models=[NOCRF + '*', D01REF + '*'], cohort=cohort, subset=COMMON), lo=lo, hi=hi, n=3)
    ex.set_ylim(-0.5, 0.5)
    ex.set_yticks([0])
    ex.set_yticklabels(['ECE'])
    ex.tick_params(axis='y', length=0)
    ex.axvline(0, color=EDGE, lw=0.8)
    nice_xlim(ex, evals, include=0.0)
    # C: Sac3 contact map
    cx = axes_in(fig, 5.05, 1.25, 1.90, 1.90)
    cx.grid(False)
    rows = src.pick(FO, target_id='8U8D_A')
    length, = {int(r['length']) for r in rows}
    native = {(int(r['residue_i']), int(r['residue_j'])) for r in rows if r['layer'] == 'native'}
    cx.scatter([j for i, j in native], [i for i, j in native], s=0.6, color='#c9ced2', linewidths=0, zorder=1)
    cx.scatter([i for i, j in native], [j for i, j in native], s=0.6, color='#c9ced2', linewidths=0, zorder=1)
    precision = {}
    for route, layer, upper in (('E11', 'E11_topL', True), ('I02', 'I02_topL', False)):
        pred = {(int(r['residue_i']), int(r['residue_j'])) for r in rows if r['layer'] == layer and r['seed'] == '123'}
        hit = [p for p in pred if p in native]
        miss = [p for p in pred if p not in native]
        for group, filled in ((hit, True), (miss, False)):
            xs_ = [j if upper else i for i, j in group]
            ys_ = [i if upper else j for i, j in group]
            cx.scatter(xs_, ys_, s=2.2, marker=ROUTE_MARK[route], facecolors=ROUTE_COLOR[route] if filled else 'none',
                       edgecolors=ROUTE_COLOR[route], linewidths=0.35, zorder=3 if filled else 2)
        precision[route] = len(hit) / len(pred)
        log.add('C', route, 'Sac3 top-L precision (seed 123, all ranges ≥6)', precision[route], FO,
                dict(layer=layer, seed='123'), n=len(pred))
    cx.text(0.5, -0.32, 'Top-L precision, seed 123:\nE11 (upper) {:.2f} · I02 (lower) {:.2f}'.format(
        precision['E11'], precision['I02']), transform=cx.transAxes, ha='center', va='top', fontsize=MIN_PT, color=INK)
    log.add('C', 'native', 'Sac3 native contacts drawn', len(native), FO, dict(layer='native'))
    cx.set_xlim(0.5, length + 0.5)
    cx.set_ylim(length + 0.5, 0.5)
    cx.set_aspect('equal')
    cx.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    cx.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    cx.set_xlabel('Residue')
    title(cx, 'C', 'Sac3 8U8D_A ({} aa)'.format(length))
    handles = [Line2D([], [], ls='', marker='o', color=INK, ms=4.2, label='PDB'),
               Line2D([], [], ls='', marker='o', mfc='white', color=INK, ms=4.2, label='CAMEO'),
               Line2D([], [], color=INK, lw=1.0, label='95% t-CI (3 seeds)'),
               Line2D([], [], ls='', marker='s', color='#c9ced2', ms=4, label='native contact'),
               Line2D([], [], ls='', marker='s', color=ROUTE_COLOR['E11'], ms=4, label='E11 top-L (open: false)'),
               Line2D([], [], ls='', marker='^', color=ROUTE_COLOR['I02'], ms=4, label='I02 top-L (open: false)')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.1)
    finish(fig, stem, outdir, log, watermark)


# ------------------------------------------------------------------ Figure 6
def fig6(src, outdir, watermark):
    stem = 'Fig6_quarterly_trends'
    F = 'quarterly_contact_delta_by_seed.tsv'
    log = Log('Fig6', src)
    fig = new_figure(stem)
    axes, vals = [], []
    for c_i, kind in enumerate(('pdb', 'cameo')):
        ax = axes_in(fig, 0.72 + c_i * 3.39, 1.10, 2.83, 1.70)
        ax.grid(axis='y', color=GRID, linewidth=0.55)
        ax.grid(axis='x', visible=False)
        axes.append(ax)
        subsets = ('original', 'strict_non_overlapping') if kind == 'cameo' else ('original',)
        ns = {}
        for q_i, cohort in enumerate(QCOHORT[kind]):
            for sub_i, subset in enumerate(subsets):
                shift = -0.17 if (len(subsets) == 2 and sub_i == 0) else (0.17 if len(subsets) == 2 else 0.0)
                for rng in ('Short', 'Long'):
                    for s_i, seed in enumerate(SEEDS):
                        sel = dict(cohort=cohort, subset=subset, seed=seed, range=rng, metric='AP_grouped')
                        val, row = src.one(F, 'delta_i02_minus_e11', **sel)
                        ns.setdefault(subset, []).append(int(row['n_targets']))
                        vals.append(val)
                        x = q_i + shift + (s_i - 1) * 0.07
                        ax.plot(x, val, SEED_MARK[seed], ms=3.6, mec=SEED_COLOR[seed], mew=0.8,
                                mfc=SEED_COLOR[seed] if sub_i == 0 else 'white', zorder=3)
                        log.add('AB'[c_i], 'seed ' + seed, '{} {} {} ΔAP'.format(cohort, subset, rng), val, F, sel,
                                n=row['n_targets'])
                    sel_m = dict(cohort=cohort, subset=subset, seed='across_3_seeds', range=rng, metric='AP_grouped')
                    mean, _ = src.one(F, 'mean', **sel_m)
                    ax.plot([q_i + shift - 0.13, q_i + shift + 0.13], [mean, mean], color=INK, lw=1.3,
                            ls='-' if sub_i == 0 else (0, (2, 1)), zorder=4)
                    log.add('AB'[c_i], 'three-seed mean', '{} {} {} ΔAP'.format(cohort, subset, rng), mean, F, sel_m)
        ax.axhline(0, color=EDGE, lw=0.8)
        ax.set_xlim(-0.55, len(QUARTERS) - 0.45)
        ax.set_xticks(range(len(QUARTERS)))
        ax.set_xticklabels(['{}\nQ{}'.format(q[:4], q[-1]) for q in QUARTERS])
        ax.tick_params(axis='x', length=0)
        if c_i == 0:
            ax.set_ylabel('ΔAP (I02 − E11)')
        nrange = '; '.join('{}: n = {:,}–{:,}'.format('all' if k == 'original' else 'non-overlapping', min(v), max(v))
                           for k, v in ns.items())
        title(ax, 'AB'[c_i], '{} quarterly cohorts'.format(kind.upper() if kind == 'pdb' else 'CAMEO'))
        ax.text(0.0, -0.30, nrange, transform=ax.transAxes, ha='left', va='top', fontsize=MIN_PT, color=INK)
    lo, hi = min(vals), max(vals)
    pad = 0.24 * (hi - lo)
    for ax in axes:
        ax.set_ylim(min(lo, 0) - pad, max(hi, 0) + pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.text(0.95, 0.97, 'long ≥24 (above zero)', transform=ax.transAxes, ha='right', va='top',
                fontsize=MIN_PT, color=INK)
        ax.text(0.95, 0.03, 'short 6–11 (below zero)', transform=ax.transAxes, ha='right', va='bottom', fontsize=MIN_PT,
                color=INK)
    handles = [Line2D([], [], ls='', marker=SEED_MARK[s], color=SEED_COLOR[s], ms=4, label='seed ' + s) for s in SEEDS]
    handles += [Line2D([], [], ls='', marker='o', mfc='white', mec=INK, ms=4, label='open: strict non-overlapping'),
                Line2D([], [], color=INK, lw=1.3, label='three-seed mean'),
                Line2D([], [], color=INK, lw=1.3, ls=(0, (2, 1)), label='mean, non-overlapping')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               handlelength=1.2, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
    finish(fig, stem, outdir, log, watermark)


DRAW = {'Fig2_matched_ss': fig2, 'Fig3_class_confusion_contact': fig3, 'Fig4_ecdf_matrix': fig4,
        'Fig5_mechanism_sac3': fig5, 'Fig6_quarterly_trends': fig6}


# ------------------------------------------------------------------ synthetic fixture (layout tests only)
def synthetic_fixture(folder, seed=20261127):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        cols = list(dict.fromkeys(k for r in rows for k in r))
        opener = gzip.open if name.endswith('.gz') else open
        with opener(folder / name, 'wt', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, cols, delimiter='\t', lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    u = lambda a, b: float(rng.uniform(a, b))
    ss, cls, ct, mech = [], [], [], []
    ss_models = [P1[r] + s for r in P1 for s in SEEDS] + [NOCRF + s for s in SEEDS] + [D01REF + s for s in SEEDS]
    for cohort, n in zip(MAIN, (369, 2869)):
        base = {}
        for model in ss_models:
            for subset in ('original', COMMON, 'additional_769_1024'):
                v3, v5 = u(0.80, 0.86), u(0.66, 0.73)
                base[model, subset] = (v3, v5)
                ss.append(dict(model=model, cohort=cohort, batch_size='1', subset=subset, SS3_fixed_macro_F1=v3,
                               SS5_fixed_macro_F1=v5, n_targets=n, ECE=u(0.01, 0.08), seed_or_agg=model[-4:].lstrip('d'),
                               result_kind='checkpoint_score'))
                if subset != COMMON:
                    continue
                for t in CLASSES:
                    f1 = {'H': u(.86, .90), 'E': u(.80, .85), 'G': u(.38, .50), 'T': u(.58, .64), 'C': u(.66, .70)}[t]
                    cls.append(dict(model=model, cohort=cohort, subset=subset, label_space='5', true_label=t,
                                    predicted_label='', kind='class', support=1000, row_proportion='', f1=f1))
                    p = rng.dirichlet(np.where(np.array(CLASSES) == t, 12.0, 1.0))
                    for j, q in enumerate(CLASSES):
                        cls.append(dict(model=model, cohort=cohort, subset=subset, label_space='5', true_label=t,
                                        predicted_label=q, kind='confusion', support=1000, row_proportion=float(p[j]), f1=''))
        for name, _ in CONTRASTS + (('NoCRF_minus_refit_D01', ''),):
            for metric in ('SS3_fixed_macro_F1', 'SS5_fixed_macro_F1', 'ECE'):
                effects = [u(-0.004, 0.004) for _ in SEEDS]
                for s, e in zip(SEEDS, effects):
                    ss.append(dict(model=name, cohort=cohort, subset=COMMON, seed_or_agg=s,
                                   result_kind='fixed_checkpoint_paired_delta', metric=metric, effect=e))
                m, sd, lo, hi = seed_stats(effects)
                for subset in (COMMON, 'original'):
                    ss.append(dict(model=name, cohort=cohort, subset=subset, seed_or_agg='across_3_seeds',
                                   result_kind='paired_seed_t', metric=metric, mean=m, sample_sd=sd, t_ci95_low=lo,
                                   t_ci95_high=hi))
        for route in ('E11', 'I02'):
            for s in SEEDS:
                for rr, (a, b) in zip(RANGES, ((.70, .76), (.60, .66), (.44, .52))):
                    ct.append(dict(model=P1[route] + s, cohort=cohort, subset=COMMON, distance_range=rr,
                                   batch_size='1', seed_or_agg=s, result_kind='checkpoint_score', AP_grouped=u(a, b), n_valid_proteins=n))
        for rr in RANGES:
            m, sd, lo, hi = seed_stats([u(-0.03, 0.07) for _ in SEEDS])
            ct.append(dict(model='I02_minus_E11', cohort=cohort, subset=COMMON, distance_range=rr,
                           seed_or_agg='across_3_seeds', result_kind='paired_seed_t', metric='AP_grouped', mean=m,
                           t_ci95_low=lo, t_ci95_high=hi))
        for m in [*HISTORICAL[:2], *(prefix+s for prefix, _, _ in MECH_FULL_4P0[1:] for s in SEEDS)]:
            for rr in RANGES:
                mech.append(dict(model=m, cohort=cohort, subset=COMMON, task='Contact', distance_range=rr,
                                 endpoint='AP_grouped', value=u(0.45, 0.75)))
    ext = [dict(method=m, cohort=c, subset=COMMON, distance_range=rr, metric='AP_grouped', value=u(0.30, 0.65))
           for m, _ in EXTERNAL for c in MAIN for rr in RANGES]
    per = []
    for cohort, n in zip(MAIN, (369, 2869)):
        for s in SEEDS:
            for rr, mu in zip(RANGES + ('All',), (-0.02, 0.0, 0.06, 0.01)):
                for i in range(n):
                    per.append(dict(cohort=cohort, protein_id='SYN{:05d}'.format(i), seed=s, range=rr,
                                    delta_i02_minus_e11=float(rng.normal(mu, 0.05))))
    quart = []
    for kind in ('pdb', 'cameo'):
        for cohort in QCOHORT[kind]:
            for subset in ('original', 'strict_non_overlapping'):
                for rr, mu in (('Short', -0.02), ('Medium', 0.0), ('Long', 0.06)):
                    d = [float(rng.normal(mu, 0.01)) for _ in SEEDS]
                    for s, x in zip(SEEDS, d):
                        quart.append(dict(cohort=cohort, subset=subset, seed=s, range=rr, metric='AP_grouped',
                                          delta_i02_minus_e11=x, n_targets=int(rng.integers(60, 1000))))
                    m, sd, lo, hi = seed_stats(d)
                    quart.append(dict(cohort=cohort, subset=subset, seed='across_3_seeds', range=rr, metric='AP_grouped',
                                      mean=m, t_ci95_low=lo, t_ci95_high=hi))
    L = 497
    native = set()
    while len(native) < 2600:
        i = int(rng.integers(1, L - 6))
        j = int(min(L, i + 6 + rng.geometric(0.03)))
        native.add((i, j))
    sac = [dict(target_id='8U8D_A', length=L, residue_i=i, residue_j=j, layer='native', seed='')
           for i, j in sorted(native)]
    nat = sorted(native)
    for layer in ('E11_topL', 'I02_topL'):
        picks = set()
        while len(picks) < L:
            if rng.random() < 0.6:
                picks.add(nat[int(rng.integers(len(nat)))])
            else:
                i = int(rng.integers(1, L - 6))
                picks.add((i, int(rng.integers(i + 6, L + 1))))
        sac += [dict(target_id='8U8D_A', length=L, residue_i=i, residue_j=j, layer=layer, seed='123')
                for i, j in sorted(picks)]
    for name, rows in (('main_ss_matched_summary.tsv', ss), ('main_ss_per_class_and_confusion.tsv', cls),
                       ('main_contact_matched_summary.tsv', ct), ('per_protein_contact_delta_i02_e11.tsv.gz', per),
                       ('mechanistic_decoupling_i01_i02_and_a4.tsv', mech), ('quarterly_contact_delta_by_seed.tsv', quart),
                       ('external_matched_frozen_and_public.tsv', ext), ('sac3_8u8d_contact_overlay.tsv', sac)):
        write(name, rows)
    write(TIER, [dict(job=pref+seed, seed=seed, cohort=cohort, targets=str(n),
                      **{d+'_AP_grouped':u(.3,.6) for d in RANGES})
                 for pref,_,_ in MECH_FULL_4P0[1:] for seed in SEEDS[1:]
                 for cohort,n in zip(MAIN,(369,2869))])
    (folder / 'SYNTHETIC_TEST_DATA_NOT_RESULTS.txt').write_text('Random layout fixture generated by draw_main_figures.py.\n')



TIER = 'S6_block05_Tier2_TableS6_common_metrics.tsv'

def verify_inputs(root):
    files = json.loads((root/'tables/main/FREEZE_MANIFEST.json').read_text())['inputs']
    required = {'tables/main/'+k for k in CONTRACT} | {'tables/supplementary/'+TIER}
    assert {item['path'] for item in files} == required and len(files) == len(required)
    for item in files:
        path = (root/item['path']).resolve()
        assert path.is_relative_to(root) and sha256(path) == item['sha256'], item['path']

def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--only',nargs='+',choices=list(DRAW))
    ap.add_argument('--output',type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--check',action='store_true')
    g.add_argument('--synthetic',type=Path)
    g.add_argument('--preview',type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.synthetic or args.preview or args.output or root/'figures/generated').resolve()
    if args.synthetic:
        folder = out/'fixture'
        synthetic_fixture(folder)
        tier = folder/TIER
        mark = 'SYNTHETIC TEST DATA — NOT RESULTS'
    else:
        folder = root/'tables/main'
        tier = root/'tables/supplementary'/TIER
        verify_inputs(root)
        mark = 'OFFLINE PREVIEW' if args.preview else None
    ok, report = check_contract(folder)
    assert ok, report
    src = Source(folder)
    src.tier2 = tier
    for pref, _, _ in MECH_FULL_4P0[1:]:
        for seed in SEEDS[1:]:
            for cohort,n in zip(MAIN, ('369','2869')):
                for dist in RANGES:
                    src.one(TIER,dist+'_AP_grouped',job=pref+seed,seed=seed,cohort=cohort,targets=n)
    if args.check:
        print('Verified eight main tables and the S6 block 5 input. No figures drawn.')
        return
    for stem in (args.only or DRAW):
        DRAW[stem](src,out,mark)

if __name__ == '__main__':
    main()
