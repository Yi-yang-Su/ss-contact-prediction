"""Shared publication appearance; never changes data, limits, masks or uncertainty.

All current figure builders call prepare_figure immediately before export. Physical
width, typography, axes and diagram borders are shared; geometry and semantic
colors are retained. Dense matrices use an explicitly smaller annotation tier.
"""
import matplotlib as mpl
from matplotlib.text import Text, Annotation
from matplotlib.patches import FancyBboxPatch

WIDTH = 7.1
INK = '#243746'
EDGE = '#81909b'
GRID = '#dce2e6'
ROUTES = {'D01': '#474b75', 'E11': '#06745c', 'I02': '#b45617'}
STRUCTURES = {'single': '#474b75', 'msa': '#06745c', 'esmfold': '#b45617'}


def _fit(text, renderer, width, height=None, minimum=7):
    """Fit complete existing text; no ellipses or dropped scientific qualifiers."""
    while text.get_fontsize() > minimum:
        box = text.get_window_extent(renderer)
        if box.width <= width and (height is None or box.height <= height):
            break
        text.set_fontsize(max(minimum, text.get_fontsize() - .2))
    return text.get_window_extent(renderer)


def prepare_figure(fig, minimum_text_size=None):
    if getattr(fig, '_publication_style_applied', False):
        return fig
    fig._publication_style_applied = True
    # Journal raster floor: every PNG is written at >= 300 dpi regardless of caller.
    _save = fig.savefig
    def _savefig(*args, **kw):
        kw['dpi'] = max(300, kw.get('dpi') or 0) if isinstance(kw.get('dpi', 0), (int, float)) else 300
        return _save(*args, **kw)
    fig.savefig = _savefig
    mpl.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
    w, h = fig.get_size_inches()
    fig.set_size_inches(WIDTH, h * WIDTH / w, forward=True)
    fig.set_facecolor('white')
    diagram = all(not ax.axison for ax in fig.axes)
    dense = any(len(ax.texts) >= 15 and ax.images for ax in fig.axes)
    for text in fig.findobj(Text):
        text.set_fontfamily('DejaVu Sans')
    if diagram:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            boxes = [p for p in ax.patches if isinstance(p, FancyBboxPatch)]
            for p in boxes:
                p.set_linewidth(.7)
                p.set_edgecolor(EDGE)
            for t in ax.texts:
                if not t.get_text() or isinstance(t, Annotation):
                    continue
                original_size = t.get_fontsize()
                bold = t.get_fontweight() in ('bold', 'semibold', 700, 600)
                t.set_fontsize(10 if bold else 8)
                if original_size < 8.3 and not bold:
                    t.set_fontsize(7.5)
                if str(t.get_color()).lower() not in ('white', '#ffffff', 'w'):
                    t.set_color(INK)
                xy = t.get_transform().transform(t.get_position())
                enclosing = [p.get_window_extent(renderer) for p in boxes
                             if p.get_window_extent(renderer).contains(*xy)]
                if enclosing:
                    b = min(enclosing, key=lambda b: b.width*b.height)
                    _fit(t, renderer, b.width - 8, b.height - 5)
                else:
                    # Footer and source qualifications remain legible at final size.
                    if t.get_ha() == 'center':
                        avail = 2 * min(xy[0]-6, fig.bbox.width-xy[0]-6)
                    else:
                        avail = fig.bbox.width-xy[0]-7
                    _fit(t, renderer, avail, minimum=7)
            for table in ax.tables:
                table.auto_set_font_size(False)
                table.set_fontsize(8)
                for (row, _), cell in table.get_celld().items():
                    cell.set_edgecolor(GRID)
                    cell.set_linewidth(.5)
                    cell.set_facecolor('#eaf0f4' if row == 0 else 'white')
                    cell.get_text().set_color(INK)
    else:
        for ax in fig.axes:
            ax.tick_params(labelsize=7.2 if dense else 8)
            for title in (ax.title, ax._left_title, ax._right_title):
                title.set_fontsize(8.2 if len(fig.axes) >= 10 else 9 if dense else 10)
                title.set_fontweight('bold')
                title.set_color(INK)
            for label in (ax.xaxis.label, ax.yaxis.label):
                label.set_fontsize(8)
                label.set_color(INK)
            for spine in ax.spines.values():
                spine.set_color(EDGE)
                spine.set_linewidth(.65)
            for line in ax.get_xgridlines() + ax.get_ygridlines():
                line.set_color(GRID)
                line.set_linewidth(.55)
            if dense:
                for t in ax.texts:
                    t.set_fontsize(6.8)
            legend = ax.get_legend()
            if legend:
                for t in legend.get_texts():
                    t.set_fontsize(8)
        for legend in fig.legends:
            for t in legend.get_texts():
                t.set_fontsize(8)
        for t in fig.texts:
            t.set_fontsize(7.5 if dense else 8)
    # Some dense panels are reduced further when placed beside their captions.
    # Callers can set a source-font floor while preserving all text and data.
    if minimum_text_size is not None:
        fig.canvas.draw()  # Populate formatter offsets before setting their size.
        for text in fig.findobj(Text):
            if text.get_visible() and text.get_text():
                text.set_fontsize(max(text.get_fontsize(), minimum_text_size))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues = []
    for ax in fig.axes:
        for t in list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]:
            if not t.get_visible() or not t.get_text() or isinstance(t, Annotation):
                continue
            b = t.get_window_extent(renderer)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.width+1 or b.y1 > fig.bbox.height+1:
                issues.append(('canvas', t.get_text(), tuple(round(v, 1) for v in b.extents)))
        if diagram:
            boxes = [p for p in ax.patches if isinstance(p, FancyBboxPatch)]
            for t in ax.texts:
                if not t.get_text() or isinstance(t, Annotation):
                    continue
                xy = t.get_transform().transform(t.get_position())
                enclosing = [p.get_window_extent(renderer) for p in boxes
                             if p.get_window_extent(renderer).contains(*xy)]
                if enclosing:
                    b = min(enclosing, key=lambda b: b.width*b.height)
                    tb = t.get_window_extent(renderer)
                    if tb.x0 < b.x0-1 or tb.x1 > b.x1+1 or tb.y0 < b.y0-1 or tb.y1 > b.y1+1:
                        issues.append(('box', t.get_text(), round(t.get_fontsize(), 1)))
    if issues:
        import json
        raise ValueError('Publication labels exceed canvas or diagram box: '+json.dumps(issues, ensure_ascii=False))
    return fig
