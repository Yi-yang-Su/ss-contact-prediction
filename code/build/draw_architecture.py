"""Figure 1. Read architecture descriptors and recorded parameter counts for nine checkpoints."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Text

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('root', nargs='?', type=Path)
parser.add_argument('legacy_output', nargs='?', type=Path)
parser.add_argument('--outdir', type=Path)
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[2]
OUT = args.outdir or args.legacy_output or ROOT / 'figures/publication'
sys.path.insert(0, str(ROOT / 'build'))
from publication_style import prepare_figure, ROUTES, INK, EDGE, GRID  # noqa: E402

DATA = ROOT / 'figures/inputs'
STEM = 'Fig1_architecture'
WIDTH, HEIGHT = 7.05, 4.65          # inches; full-column width
PAGES = {'A4': 11.69, 'Letter': 11.0}
MAX_PAGE_FRACTION = 0.43
MIN_PT = 7.75
BODY = MIN_PT                          # box text
SMALL = MIN_PT                         # workflow descriptions
LABEL = {'D01': 'SS D01', 'E11': 'Joint E11', 'I02': 'Contact I02'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_tsv(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def num(pattern, text):
    m = re.search(pattern, text)
    assert m, (pattern, text)
    return int(m.group(1))


def grouped(n):
    return '{:,}'.format(n)


# ---------------------------------------------------------------- source data
SRC = {name: DATA / name for name in ('p1_retained_implementation.tsv',
                                       'p1_architecture_components.tsv', 'p1_execution_parameters.tsv')}
SRC['PS11_values.tsv'] = ROOT / 'figures/values/PS11_values.tsv'
SRC_SHA = {k: sha256(p) for k, p in SRC.items()}
REL = {k: str(p.relative_to(ROOT)) for k, p in SRC.items()}

impl = read_tsv(SRC['p1_retained_implementation.tsv'])
code_sha = next(r['sha256'] for r in impl if r['member'] == 'models/ss_model.py')

components = read_tsv(SRC['p1_architecture_components.tsv'])
assert {r['retained_model_source_sha256'] for r in components} == {code_sha}
COMP = {(r['route'], r['module']): r for r in components}
assert len(COMP) == len(components) == 18

params = read_tsv(SRC['p1_execution_parameters.tsv'])
assert len(params) == 9
EXPECTED = {'D01': 3486280, 'E11': 3954313, 'I02': 2645001}
GROUPS, LAYERS, SEEDS = {}, {}, set()
for route, count in EXPECTED.items():
    rows = [r for r in params if r['route'] == route]
    assert len(rows) == 3
    assert {int(r['optimized_parameters']) for r in rows} == {count}
    g = {json.dumps(json.loads(r['optimizer_parameter_counts_json']), sort_keys=True) for r in rows}
    assert len(g) == 1
    GROUPS[route] = json.loads(g.pop())
    assert sum(GROUPS[route].values()) == count
    lay = {r['adapter_layers_zero_based'] for r in rows}
    assert len(lay) == 1
    lay = json.loads(lay.pop())
    assert lay == list(range(lay[0], lay[-1] + 1))
    LAYERS[route] = (lay[0], lay[-1])
    assert {r['adapter_rank'] for r in rows} == {'8'} and {r['adapter_alpha'] for r in rows} == {'16'}
    SEEDS |= {int(r['seed']) for r in rows}
SEEDS = sorted(SEEDS)
assert len(SEEDS) == 3 and len(params) == len(EXPECTED) * len(SEEDS)

# Architecture facts, each cross-checked between the component table and the checkpoint records.
enc = COMP[('All', 'ESM-2 residue encoder')]
N_LAYERS = num(r'(\d+) transformer layers', enc['operations'])
WIDTH_D = num(r'x (\d+)$', enc['output_shape'])
dora_full = COMP[('D01/E11', 'Trainable DoRA q/v adapters')]
dora_i02 = COMP[('I02', 'Trainable DoRA q/v adapters')]
assert num(r'rank (\d+)', dora_full['operations']) == 8 and num(r'alpha (\d+)', dora_full['operations']) == 16
assert 'trainable layers {}-{}'.format(*LAYERS['D01']) in dora_full['operations']
assert LAYERS['D01'] == LAYERS['E11'] == (0, N_LAYERS - 1)
assert 'trainable layers {}-{}'.format(*LAYERS['I02']) in dora_i02['operations']
assert num(r'(\d+) parameters', dora_full['parameter_or_scope_note']) == GROUPS['D01']['lora'] == GROUPS['E11']['lora']
assert num(r'(\d+) parameters', dora_i02['parameter_or_scope_note']) == GROUPS['I02']['lora']
LSTM_UNITS = num(r'(\d+) hidden units per direction', COMP[('All', 'Bidirectional LSTM')]['operations'])
assert num(r'x (\d+)$', COMP[('All', 'Bidirectional LSTM')]['output_shape']) == 2 * LSTM_UNITS
DROPOUT_IN = re.search(r'dropout ([0-9.]+)', COMP[('All', 'SS input normalization')]['operations']).group(1)
vec = COMP[('All', 'Learned vector-style channels')]
N_TRIP = num(r'reshaped (\d+)x3', vec['operations'])
local_mlp = COMP[('All', 'Local residual MLP')]
MLP_IN = num(r'Linear (\d+)->', local_mlp['operations'])
assert MLP_IN == 2 * LSTM_UNITS + N_TRIP
assert 'initialized to zero' in local_mlp['parameter_or_scope_note']
assert COMP[('All', 'Local scalar processing')]['parameter_or_scope_note'] == 'No coordinate input'
out_mlp = COMP[('All', 'SS output MLP')]
N_STATES = num(r'Linear 256->(\d+)$', out_mlp['operations'])
SS_HEAD = num(r'(\d+) parameters', out_mlp['parameter_or_scope_note'])
crf = COMP[('All', 'Linear-chain CRF')]
CRF_P = num(r'(\d+) parameters', crf['parameter_or_scope_note'])
assert CRF_P == N_STATES * N_STATES + 2 * N_STATES
for route in EXPECTED:
    assert GROUPS[route]['ss_head'] == SS_HEAD and GROUPS[route]['crf'] == CRF_P
e11_pair = COMP[('E11', 'Embedding pair construction')]
E11_CH = num(r'B x (\d+) x L x L', e11_pair['output_shape'])
E11_Z = num(r'Linear 1280->(\d+)', e11_pair['operations'])
assert E11_CH == 4 * E11_Z + 1 and 'relative separation' in e11_pair['operations']
i02_pair = COMP[('I02', 'Attention pair construction')]
ATT_L = num(r'^(\d+) layers', i02_pair['input_shape'])
ATT_H = num(r'x (\d+) heads', i02_pair['input_shape'])
I02_CH = num(r'B x (\d+) x L x L', i02_pair['output_shape'])
assert I02_CH == ATT_L * ATT_H and 'No added relative-separation channel' in i02_pair['parameter_or_scope_note']
ATT_FIRST = N_LAYERS - ATT_L
BOTTLENECK = num(r'B x (\d+) x L x L', COMP[('E11', 'Pair bottleneck')]['output_shape'])
assert BOTTLENECK == num(r'B x (\d+) x L x L', COMP[('I02', 'Pair bottleneck')]['output_shape'])
N_RES2D = num(r'(\d+) instances', COMP[('E11/I02', 'Res2D subblock')]['parameter_or_scope_note'])
N_TRI = num(r'(\d+) instances', COMP[('E11/I02', 'Triangle-lite subblock')]['parameter_or_scope_note'])
assert N_RES2D == N_TRI
assert 'not full triangle' in COMP[('E11/I02', 'Triangle-lite subblock')]['parameter_or_scope_note']
contact_note = COMP[('E11/I02', 'Contact output')]['parameter_or_scope_note']
CONTACT_HEAD = num(r'Contact head: (\d+) parameters', contact_note)
BN_BUFFERS = num(r'plus (\d+) BN buffer', contact_note)
E11_PROJ = num(r'Projection: (\d+) parameters', e11_pair['parameter_or_scope_note'])
E11_BOT = num(r'(\d+) parameters', COMP[('E11', 'Pair bottleneck')]['parameter_or_scope_note'])
I02_BOT = num(r'(\d+) parameters', COMP[('I02', 'Pair bottleneck')]['parameter_or_scope_note'])
assert GROUPS['E11']['contact'] == CONTACT_HEAD + E11_PROJ + E11_BOT
assert GROUPS['I02']['contact'] == CONTACT_HEAD + I02_BOT
assert 'contact' not in GROUPS['D01']
for r in params:
    assert int(r['nonparameter_buffer_elements']) == (0 if r['route'] == 'D01' else BN_BUFFERS)

workflow = {r['branch']: r for r in read_tsv(SRC['PS11_values.tsv'])}
P00 = workflow['P00 current inputs']
P4 = workflow['P4 matched comparison']
P5 = workflow['P5 quarterly evaluation']
assert (P00['unit_a'], P00['unit_b']) == ('checkpoints', 'datasets')
assert (P4['unit_a'], P4['unit_b']) == ('component arms', 'datasets')
assert (P5['unit_a'], P5['unit_b']) == ('panels', 'quarters')
assert int(P5['support_a']) == 2 * int(P5['support_b'])   # PDB and CAMEO per quarter

VALUES = []


def v(panel, element, shown, source, field):
    VALUES.append(dict(panel=panel, element=element, displayed=str(shown), source_file=REL.get(source, source),
                       source_field=field, source_sha256=SRC_SHA.get(source, '')))
    return shown


# ---------------------------------------------------------------- drawing
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'mathtext.fontset': 'dejavusans', 'svg.hashsalt': 'fig1-architecture'})
fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
ax.axis('off')
PALE = {'blue': '#eaf3f8', 'green': '#edf5ed', 'orange': '#fcf1e6', 'grey': '#f4f6f7', 'purple': '#f1edf7'}


def box(x, y, w, h, text, color='blue', size=BODY, ha='center', weight='normal', pad=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05',
                                facecolor=PALE.get(color, color), edgecolor=EDGE, linewidth=0.7))
    tx = x + w / 2 if ha == 'center' else x + pad
    return ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=size, color=INK, linespacing=1.3,
                   weight=weight)


def frame(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                facecolor='#fbfcfc', edgecolor=GRID, linewidth=0.7))
    ax.text(x + 0.08, y + h - 0.06, title, ha='left', va='top', fontsize=8, weight='bold', color=INK)


def arrow(a, b, text=None):
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, shrinkA=0, shrinkB=0,
                                                     mutation_scale=7))
    if text:
        ax.text(a[0] + 0.05, (a[1] + b[1]) / 2, text, ha='left', va='center', fontsize=BODY, color=INK)


def heading(x, y, letter, text):
    ax.text(x, y, letter, ha='left', va='top', fontsize=10, weight='bold', color=INK)
    ax.text(x + 0.22, y - 0.01, text, ha='left', va='top', fontsize=9, weight='bold', color=INK)


# Panel A ------------------------------------------------------------
heading(0.05, HEIGHT - 0.02, 'A', 'Shared encoder, secondary-structure head and route-specific contact branches')
d_lo, d_hi = LAYERS['D01']
i_lo, i_hi = LAYERS['I02']
band_y, band_h = 3.93, 0.43
box(0.05, band_y, 1.25, band_h, 'Sequence tokens\nB × (L + 2)')
arrow((1.30, band_y + band_h / 2), (1.45, band_y + band_h / 2))
box(1.45, band_y, 5.55, band_h,
    'ESM-2 650M encoder: {} layers, width {}, frozen base weights; CLS/EOS removed\n'
    'DoRA on q, v (rank 8, α = 16); trainable layers D01, E11: {}–{}; I02: {}–{}'.format(
        v('A', 'encoder layers', N_LAYERS, 'p1_architecture_components.tsv', 'ESM-2 residue encoder:operations'),
        v('A', 'embedding width', grouped(WIDTH_D), 'p1_architecture_components.tsv',
          'ESM-2 residue encoder:output_shape'),
        *(v('A', 'DoRA layers ' + k, x, 'p1_execution_parameters.tsv', 'adapter_layers_zero_based')
          for k, x in (('D01/E11 first', d_lo), ('D01/E11 last', d_hi), ('I02 first', i_lo), ('I02 last', i_hi)))))
v('A', 'DoRA rank/alpha', 'rank 8, alpha 16', 'p1_execution_parameters.tsv', 'adapter_rank;adapter_alpha (9 rows)')

f_y, f_h = 1.70, 2.10
frame(0.05, f_y, 3.33, f_h, 'Secondary-structure head (all routes)')
frame(3.52, f_y, 3.48, f_h, 'Contact branch (E11 and I02 only)')
arrow((2.20, band_y), (2.20, f_y + f_h), r'$\mathit{H}$ (emb.)')
arrow((4.42, band_y), (4.42, f_y + f_h), r'$\mathit{H}$ (E11)')
arrow((6.12, band_y), (6.12, f_y + f_h), r'$\mathit{A}$ (I02 attn)')

sx, sw, cx = 0.15, 3.13, 1.715
s1 = (3.20, 0.36)
s2 = (2.58, 0.52)
s3 = (2.23, 0.25)
s4 = (1.78, 0.35)
box(sx, s1[0], sw, s1[1], 'LayerNorm, dropout {}\nBiLSTM: 1 layer, {} units per direction → {}'.format(
    DROPOUT_IN, v('A', 'BiLSTM units', LSTM_UNITS, 'p1_architecture_components.tsv', 'Bidirectional LSTM:operations'),
    2 * LSTM_UNITS), color='green')
box(sx, s2[0], sw, s2[1],
    'Local refiner: sequence only, no 3D coordinate input\nConv1D k5, k1 + {} learned gated triplets → {} norms\n'
    'MLP {} → 256 → 256, zero-initialized residual'.format(
        v('A', 'learned triplets', N_TRIP, 'p1_architecture_components.tsv', 'Learned vector-style channels:operations'),
        N_TRIP, v('A', 'local MLP input', MLP_IN, 'p1_architecture_components.tsv', 'Local residual MLP:operations')),
    color='green')
box(sx, s3[0], sw, s3[1], 'Output MLP 256 → 256 → {} emissions'.format(
    v('A', 'SS states', N_STATES, 'p1_architecture_components.tsv', 'SS output MLP:operations')), color='green')
box(sx, s4[0], sw, s4[1], 'Linear-chain CRF: {0} × {0} transitions + start/end\nViterbi decoding → per-residue HEGTC labels'.format(
    N_STATES), color='green')
for (ya, ha_), (yb, hb_) in ((s1, s2), (s2, s3), (s3, s4)):
    arrow((cx, ya), (cx, yb + hb_))

c1_y, c1_h = 2.75, 0.81
box(3.57, c1_y, 1.72, c1_h, 'E11: embedding pairs\nzᵢ = GELU(Linear 1,280 → {})\n'
    '[zᵢ, zⱼ, zᵢ ⊙ zⱼ, |zᵢ − zⱼ|]\n+ |i − j| / max(1, L − 1)\n→ {} channels'.format(
        v('A', 'E11 projection width', E11_Z, 'p1_architecture_components.tsv', 'Embedding pair construction:operations'),
        v('A', 'E11 pair channels', E11_CH, 'p1_architecture_components.tsv', 'Embedding pair construction:output_shape')),
    color='green')
box(5.32, c1_y, 1.60, c1_h, 'I02: attention pairs\nlayers {}–{} × {} heads\nsymmetrized, no CLS/EOS\nno separation channel\n→ {} channels'.format(
    v('A', 'I02 first attention layer', ATT_FIRST, 'p1_architecture_components.tsv',
      'Attention pair construction:operations (last 8 of 33, zero-based)'),
    N_LAYERS - 1, v('A', 'attention heads', ATT_H, 'p1_architecture_components.tsv', 'Attention pair construction:input_shape'),
    v('A', 'I02 pair channels', I02_CH, 'p1_architecture_components.tsv', 'Attention pair construction:output_shape')),
    color='orange')
c3_y, c3_h = 2.26, 0.40
box(3.62, c3_y, 3.30, c3_h, '1 × 1 conv → {} ch → stem → [Res2D + Triangle-lite] × {}\n'
    '1 × 1 conv → symmetric logits → sigmoid → B × L × L'.format(
        v('A', 'pair bottleneck channels', BOTTLENECK, 'p1_architecture_components.tsv', 'Pair bottleneck:output_shape'),
        v('A', 'Res2D/Triangle-lite groups', N_RES2D, 'p1_architecture_components.tsv', 'Res2D subblock:parameter_or_scope_note')),
    color='orange')
arrow((4.42, c1_y), (4.42, c3_y + c3_h))
arrow((6.12, c1_y), (6.12, c3_y + c3_h))
ax.text(3.57, 2.22, 'E11 L: padded length; historical evaluation batch size 2.\n'
        'Current clean reevaluation: batch size 1 for all routes.\n'
        'Triangle-lite: row/column means, not triangle multiplication.\n'
        'No pair-to-SS feedback; sequence-only inference.',
        ha='left', va='top', fontsize=SMALL, color=INK, linespacing=1.12)

# Panel B ------------------------------------------------------------
heading(0.05, 1.58, 'B', 'Empirical workflow')
stages = [
    ('1  Screening',
     '8-state classifiers, then 5-state multi-task batches A–M\nP00 replay: {} checkpoints × {} datasets; P2/P3 loss designs'.format(
         v('B', 'P00 checkpoints', P00['support_a'], 'PS11_values.tsv', 'P00 current inputs:support_a'),
         v('B', 'P00 datasets', P00['support_b'], 'PS11_values.tsv', 'P00 current inputs:support_b'))),
    ('2  Routes (P1)',
     'D01, E11, I02 × seeds {} ({} checkpoints)\nepoch chosen on each seed\'s internal validation split'.format(
         v('B', 'P1 seeds', ', '.join(str(s) for s in SEEDS), 'p1_execution_parameters.tsv', 'seed'),
         v('B', 'P1 checkpoints', len(params), 'p1_execution_parameters.tsv', 'rows'))),
    ('3  Mechanisms',
     'P4: {} component arms × {} datasets; I01 vs I02 feature source\nNo-CRF and Last-5 DoRA refits; A4 single-factor ablations'.format(
         v('B', 'P4 arms', P4['support_a'], 'PS11_values.tsv', 'P4 matched comparison:support_a'),
         v('B', 'P4 datasets', P4['support_b'], 'PS11_values.tsv', 'P4 matched comparison:support_b'))),
    ('4  Robustness',
     '25% identity / 80% coverage homology filter (CATH ∪ AFDB)\nexternal predictors; P5: {} quarters × PDB and CAMEO'.format(
         v('B', 'P5 quarters', P5['support_b'], 'PS11_values.tsv', 'P5 quarterly evaluation:support_b'))),
]
row_h, row_gap, top = 0.305, 0.035, 1.38
for k, (name, text) in enumerate(stages):
    y = top - k * (row_h + row_gap) - row_h
    box(0.05, y, 1.13, row_h, name, color='#1f4757', size=SMALL, ha='left', weight='bold', pad=0.07)
    ax.texts[-1].set_color('white')
    box(1.21, y, 3.68, row_h, text, color='grey', size=SMALL, ha='left', pad=0.07)

# Panel C ------------------------------------------------------------
heading(4.96, 1.58, 'C', 'Trainable parameters (M)')
cax = fig.add_axes([5.80 / WIDTH, 0.55 / HEIGHT, 1.15 / WIDTH, 0.88 / HEIGHT])
routes = list(EXPECTED)
seg = [('DoRA', 'lora', '#8aa4b8', None), ('SS head+CRF', ('ss_head', 'crf'), '#cfdbe3', None),
       ('Contact', 'contact', '#e9c7a4', '////')]
for i, route in enumerate(routes):
    y = len(routes) - 1 - i
    left = 0.0
    for name, keys, color, hatch in seg:
        keys = keys if isinstance(keys, tuple) else (keys,)
        val = sum(GROUPS[route].get(k, 0) for k in keys)
        if val:
            cax.barh(y, val / 1e6, left=left, height=0.62, color=color, edgecolor='white', linewidth=0.5, hatch=hatch,
                     label=name if i == 1 else None)
            v('C', '{} {}'.format(route, name), val, 'p1_execution_parameters.tsv', 'optimizer_parameter_counts_json')
        left += val / 1e6
    assert abs(left * 1e6 - EXPECTED[route]) < 1
cax.set_yticks(range(len(routes)))
cax.set_yticklabels(['{}\n{}'.format(LABEL[r], v('C', r + ' total', grouped(EXPECTED[r]), 'p1_execution_parameters.tsv',
                                                 'optimized_parameters')) for r in reversed(routes)])
for lab, r in zip(cax.get_yticklabels(), reversed(routes)):
    lab.set_color(ROUTES[r])
cax.set_xlim(0, 4.2)
cax.set_xticks([0, 1, 2, 3, 4])
cax.set_xticklabels(['0', '1', '2', '3', '4 M'])
cax.tick_params(axis='y', length=0)
cax.grid(axis='x')
cax.set_axisbelow(True)
for side in ('top', 'right'):
    cax.spines[side].set_visible(False)
cax.legend(loc='lower center', bbox_to_anchor=(5.95 / WIDTH, 0.055 / HEIGHT), bbox_transform=fig.transFigure, ncol=3,
           frameon=False, handlelength=0.8, handletextpad=0.3, columnspacing=0.5, borderaxespad=0)


# ---------------------------------------------------------------- checks
def layout_texts(figure):
    out = list(figure.texts)
    for a in figure.axes:
        out += list(a.texts)
        if a.axison:
            out += [t for t in a.get_xticklabels() + a.get_yticklabels()]
            out += [a.xaxis.label, a.yaxis.label, a.title]
        if a.get_legend():
            out += list(a.get_legend().get_texts())
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def audit(figure):
    figure.canvas.draw()
    rend = figure.canvas.get_renderer()
    fw, fh = figure.bbox.width, figure.bbox.height
    issues = []
    texts = layout_texts(figure)
    boxes = [p.get_window_extent(rend) for p in ax.patches if isinstance(p, FancyBboxPatch)]
    for bb in boxes:
        if bb.x0 < 1 or bb.y0 < 1 or bb.x1 > fw - 1 or bb.y1 > fh - 1:
            issues.append(('patch_canvas_clip', round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1)))
    ext = []
    for t in texts:
        b = t.get_window_extent(rend)
        ext.append(b)
        if t.get_fontsize() < MIN_PT - 1e-9:
            issues.append(('font<{}pt'.format(MIN_PT), t.get_text(), t.get_fontsize()))
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fw or b.y1 > fh:
            issues.append(('canvas', t.get_text()))
        if t.axes is ax:
            xy = t.get_transform().transform(t.get_position())
            inside = [bb for bb in boxes if bb.contains(*xy)]
            if inside:
                bb = min(inside, key=lambda e: e.width * e.height)
                if b.x0 < bb.x0 + 2 or b.x1 > bb.x1 - 2 or b.y0 < bb.y0 + 1 or b.y1 > bb.y1 - 1:
                    issues.append(('box', t.get_text()))
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = ext[i], ext[j]
            if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                issues.append(('overlap', texts[i].get_text(), texts[j].get_text()))
    for t, b in zip(texts, ext):
        if t.axes is ax:
            xy = t.get_transform().transform(t.get_position())
            inside = [bb for bb in boxes if bb.contains(*xy)]
            enclosing = min(inside, key=lambda e: e.width * e.height) if inside else None
            for bb in boxes:
                if bb is enclosing or bb.contains(*xy):
                    continue
                if b.x0 < bb.x1 and bb.x0 < b.x1 and b.y0 < bb.y1 and bb.y0 < b.y1:
                    issues.append(('box_border_overlap', t.get_text()))
    if issues:
        raise ValueError('Fig 1 layout check failed: ' + json.dumps(issues, ensure_ascii=False))
    return min(t.get_fontsize() for t in texts), len(texts)


prepare_figure(fig, minimum_text_size=MIN_PT)
fig.set_size_inches(WIDTH, HEIGHT, forward=True)   # shared style widens to 7.1 in; Fig 1 is set at 7.05 in
w_in, h_in = fig.get_size_inches()
assert abs(w_in - WIDTH) < 1e-6 and abs(h_in - HEIGHT) < 1e-6
for page, ph in PAGES.items():
    assert h_in / ph <= MAX_PAGE_FRACTION, (page, h_in / ph)
min_font, n_text = audit(fig)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / (STEM + '.png'), dpi=600)
fig.savefig(OUT / (STEM + '.svg'), metadata={'Date': None})
fig.savefig(OUT / (STEM + '.pdf'), metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)
for r in VALUES:
    r['figure'] = 'Fig1'
    r['stable_id'] = 'P7_v2'
fields = ['figure', 'stable_id', 'panel', 'element', 'displayed', 'source_file', 'source_field', 'source_sha256']
with (OUT / (STEM + '_values.tsv')).open('w', encoding='utf8', newline='') as f:
    w = csv.DictWriter(f, fields, delimiter='\t', lineterminator='\n')
    w.writeheader()
    w.writerows(VALUES)
print('Fig1: {:.2f} x {:.2f} in; A4 {:.1%}, Letter {:.1%}; min font {} pt over {} labels; {} value rows; '
      'retained model source {}'.format(w_in, h_in, h_in / PAGES['A4'], h_in / PAGES['Letter'], min_font, n_text,
                                         len(VALUES), code_sha[:12]))
