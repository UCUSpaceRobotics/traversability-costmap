"""Shared poster style: one palette, one costmap scale, 12.5 cm column, text >= 14 pt, PNG 300 dpi + PDF.

ACCENT is a placeholder until the faculty's exact dark red is confirmed; change it here and re-run make_all.sh.
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / 'figures'

ACCENT = '#8B1C2C'        # faculty dark red: PLACEHOLDER, exact hex not in the repo
ACCENT_LIGHT = '#D9A3AB'  # lighter step of the accent (validation share in stacked bars)
GREY = '#8A8985'          # baselines
GREY_LIGHT = '#C8C7C3'    # second baseline / context shading
INK, INK2, GRID = '#1F1F1F', '#55544F', '#E4E3DF'

CMAP, VMIN, VMAX = 'RdYlGn_r', 0., 1.  # every costmap: 0 = green (smooth), 1 = red (rough / blocked)
COST_LABEL = 'вартість: 0 — гладко, 1 — непрохідно'

COL_W = 12.5 / 2.54       # inches; figures are sized for a 12.5 cm poster column
FS = 14                   # minimum text size, pt
NOTE = 'Валідація = тест; ті самі локації, що й у навчанні'
LOWER, HIGHER = '↓ краще', '↑ краще'

TERRAIN_UA = {'ground': 'ґрунт', 'stones': 'каміння', 'leaves': 'листя', 'grass': 'трава', 'asphalt': 'асфальт'}
SITE_UA = {'cinema': 'кінотеатр', 'park': 'Стрийський парк'}

plt.rcParams.update({
    'font.family': ['Noto Sans', 'DejaVu Sans'], 'font.size': FS,
    'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
    'legend.fontsize': FS, 'figure.titlesize': FS + 2,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'grid.color': GRID,
    'axes.formatter.use_locale': False, 'axes.unicode_minus': True,
    'legend.frameon': False, 'savefig.dpi': 300, 'pdf.fonttype': 42,
})


def num(x, d=2):
    """Ukrainian decimal comma."""
    return f'{x:.{d}f}'.replace('.', ',')


def comma_axis(ax, which='both', d=1):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: num(v, d) if d else f'{v:.0f}')
    if which in ('x', 'both'):
        ax.xaxis.set_major_formatter(f)
    if which in ('y', 'both'):
        ax.yaxis.set_major_formatter(f)


def note(fig, extra=None, caveat=True):
    """Footnote block below the figure (never over the axes): optional extra lines, then the evaluation caveat
    (left out for figures that show no evaluation on the validation recordings). wrap=True keeps it in the column."""
    text = '\n'.join(x for x in (extra, NOTE if caveat else None) if x)
    fig.text(0.01, -0.01, text, ha='left', va='top', fontsize=FS, color=INK2, linespacing=1.2, wrap=True)


def save(fig, name):
    """PNG 300 dpi + PDF. Fails if wider than the 12.5 cm column (scaling down would shrink text below FS)."""
    OUT.mkdir(exist_ok=True)
    fig.canvas.draw()  # runs constrained layout before measuring
    r = fig.canvas.get_renderer()
    w = fig.get_tightbbox(r).width + 0.04
    if w > COL_W * 1.01:
        W = fig.bbox.width
        out = [t.get_text()[:30] for t in fig.findobj(matplotlib.text.Text)
               if t.get_visible() and t.get_text() and (t.get_window_extent(r).x0 < -1 or t.get_window_extent(r).x1 > W + 1)]
        raise AssertionError(f'{name}: {w * 2.54:.1f} cm wide, column is {COL_W * 2.54:.1f} cm; outside: {out}')
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def cost_colorbar(fig, cax, mappable):
    """Horizontal colour bar of the shared costmap scale in its own axes."""
    cb = fig.colorbar(mappable, cax=cax, orientation='horizontal')
    cb.set_ticks([0, .5, 1], labels=['0', '0,5', '1'])
    cb.outline.set_visible(False)
    cb.set_label(COST_LABEL)
    return cb


def cost_image(ax, m, ext, **kw):
    return ax.imshow(m, extent=ext, cmap=CMAP, vmin=VMIN, vmax=VMAX, origin='upper', **kw)


def load_frame(n):
    import numpy as np
    return dict(np.load(HERE / 'cache' / f'frame_{n}.npz'))


def costmap_panel(ax, m, ext, st=None, xlim=(3.5, -3.5), ylim=(-0.7, 8), axes=True):
    """Top-down costmap on the shared scale; up = ahead, left = left; rover = black triangle at the origin."""
    im = cost_image(ax, m, ext)
    if st is not None:
        ax.plot(st[:, 1], st[:, 0], color=INK, lw=1.6, alpha=.75, solid_capstyle='round')
    ax.plot(0, 0, marker='^', color=INK, ms=11, mec='white', mew=1.2, zorder=5)
    ax.set(xlim=xlim, ylim=ylim, aspect='equal')
    if axes:
        ax.set_xticks([2, 0, -2], labels=['2', '0', '−2'])
        ax.set_xlabel('вбік, м')
        ax.set_ylabel('вперед, м')
    else:
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    return im


def scale_bar(ax, x=-1.0, y=-0.4, length=2):
    """Metric scale bar for axis-free costmaps (x axis is inverted: left = +y)."""
    ax.plot([x, x - length], [y, y], color=INK, lw=3, solid_capstyle='butt', zorder=6)
    ax.text(x - length / 2, y + .15, f'{length} м', ha='center', va='bottom', zorder=6)
