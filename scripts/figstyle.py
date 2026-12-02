"""Shared figure style: one design system for every figure of the paper.

Colour does one job per figure (identity, order or emphasis) and is taken from a fixed,
validated palette.  The categorical order below passes the lightness, chroma,
colour-vision-deficiency and normal-vision checks on a white surface for the first
three slots in any pairing and for all eight slots between neighbours; orange, aqua and
yellow sit below 3:1 contrast on white, so every series also has its own marker shape
and a legend or direct label (figures remain readable in greyscale).  Text is always
drawn in the ink colours, never in a series colour.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FuncFormatter

# ---------------------------------------------------------------- palette (light surface)
C = dict(
    blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600',
    magenta='#ee7fac', green='#008a17', violet='#6a4ce2', red='#ec4647',
    ink='#191919', ink2='#4a4a4a', mute='#666666', deemph='#8c8c8c',
    grid='#e7e7e7', axis='#b3b3b3', surface='#ffffff', wash='#f4f6f8',
)
CATEGORICAL = ['blue', 'orange', 'aqua', 'yellow', 'magenta', 'green', 'violet', 'red']
# one-hue ordinal ramp (light -> dark), steps far enough apart to be told apart
BLUES = ['#84b9f3', '#519ced', '#257de0', '#1757ac', '#0e3d7e']
ORANGES = ['#f9b48e', '#f47230', '#b9480f']
MARKERS = ['o', 's', 'D', '^', 'v', 'P', 'X', '*']

MM = 1 / 25.4
FULL = 180 * MM            # full text width of a single-column article
WIDE = 136 * MM
SINGLE = 88 * MM
FS = 7.0                   # base font size (pt) at final size


def apply():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
        'mathtext.bf': 'Liberation Sans:bold', 'mathtext.fallback': 'stixsans',
        'font.size': FS, 'axes.labelsize': FS + .5, 'axes.titlesize': FS + .5, 'legend.fontsize': FS - .5,
        'xtick.labelsize': FS - .3, 'ytick.labelsize': FS - .3,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'axes.edgecolor': C['axis'],
        'axes.labelcolor': C['ink'], 'text.color': C['ink'], 'xtick.color': C['ink2'], 'ytick.color': C['ink2'],
        'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.minor.width': .4, 'ytick.minor.width': .4,
        'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'lines.linewidth': 1.4, 'lines.markersize': 4.6, 'lines.markeredgewidth': .7, 'lines.markeredgecolor': C['surface'],
        'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
        'legend.frameon': False, 'legend.handlelength': 1.5, 'legend.handletextpad': .5, 'legend.borderaxespad': .3,
        'legend.labelspacing': .35, 'legend.columnspacing': 1.2,
        'axes.titleweight': 'regular', 'axes.titlepad': 4, 'axes.labelpad': 3,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.constrained_layout.h_pad': .04, 'figure.constrained_layout.w_pad': .04,
    })


def grid(ax, axis='y'):
    """Recessive solid hairline grid behind the data."""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=C['grid'], lw=.5, ls='-')
    ax.grid(False, which='minor')


def panel(ax, letter, x=-.16, y=1.04, **kw):
    """Bold lower-case panel letter in the top-left corner (Nature-portfolio convention)."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS + 2.5, fontweight='bold', va='bottom', ha='left', color=C['ink'], **kw)


def logy(ax, lo, hi, decades=None):
    ax.set_yscale('log'); ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * .1, numticks=40))
    ax.yaxis.set_minor_formatter(NullFormatter())


def logx(ax, lo, hi):
    ax.set_xscale('log'); ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * .1, numticks=40))
    ax.xaxis.set_minor_formatter(NullFormatter())


def threshold(ax, y, text, x=.985, ha='right', va='bottom', dy=1.18, orientation='h', **kw):
    """A genuine threshold (error budget): thin dashed rule with a label in muted ink."""
    if orientation == 'h':
        ax.axhline(y, color=C['mute'], lw=.7, ls=(0, (4, 2.5)), zorder=1.5)
        ax.text(x, y * dy if ax.get_yscale() == 'log' else y + dy, text, transform=ax.get_yaxis_transform(), ha=ha, va=va,
                fontsize=FS - .8, color=C['mute'], **kw)
    else:
        ax.axvline(y, color=C['mute'], lw=.7, ls=(0, (4, 2.5)), zorder=1.5)


def note(ax, x, y, text, **kw):
    kw.setdefault('fontsize', FS - .8); kw.setdefault('color', C['mute'])
    return ax.text(x, y, text, **kw)


def tint(color, weight=.2, base=None):
    """Solid mixture of a colour with the surface.  Used instead of transparency, which EPS cannot represent."""
    from matplotlib.colors import to_rgb, to_hex
    c = np.array(to_rgb(color)); b = np.array(to_rgb(base or C['surface']))
    return to_hex(weight * c + (1 - weight) * b)


def marker_kw(color, marker='o', ms=None, hollow=False):
    if marker in ('_', '|', 'x', '+'):                      # line markers have no face: draw them in the series colour
        kw = dict(marker=marker, color=color, markeredgecolor=color, markeredgewidth=1.3)
    else:
        kw = dict(marker=marker, color=color, markerfacecolor=C['surface'] if hollow else color,
                  markeredgecolor=color if hollow else C['surface'], markeredgewidth=1.1 if hollow else .7)
    if ms:
        kw['markersize'] = ms
    return kw


def save(fig, folder, name, formats=('pdf', 'png', 'svg'), pad=.02):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(folder / f'{name}.{ext}', bbox_inches='tight', pad_inches=pad)
    plt.close(fig)


def percent(x, digits=3):
    return f'{100 * x:.{digits}f}%'
