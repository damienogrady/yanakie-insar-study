r"""Shared style for the paper figures (Advances in Space Research submission).

Figures are drawn at their printed width so font sizes are the on-page sizes (pt). The manuscript
(elsarticle, preprint 12 pt) has a 390 pt text width; figures are included at \\textwidth, except
the F5 time-series figures. In-figure titles/captions are omitted (the LaTeX captions carry them);
panel letters, units and legends stay. Vector PDF (TrueType-embedded text) + 300 dpi PNG preview.
"""

from pathlib import Path

import matplotlib

TEXTWIDTH_PT = 390.0
W = TEXTWIDTH_PT / 72.0  # full text width, inches
FS_TICK = 8
FS_LABEL = 9
FS_LEGEND = 8
FS_NOTE = 8
FS_TITLE = 9  # panel titles ("(a) name") via panel_title
OI = {"blue": "#0072B2", "orange": "#E69F00", "vermillion": "#D55E00", "green": "#009E73"}


def apply():
    """Set the shared rcParams (call after matplotlib.use('Agg'))."""
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": FS_TICK,
            "axes.titlesize": FS_TITLE,
            "axes.labelsize": FS_LABEL,
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "legend.fontsize": FS_LEGEND,
            "figure.dpi": 100,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "axes.labelpad": 2,
        }
    )


def panel_title(ax, letter, text="", **kw):
    """Left-aligned panel title '(a) text'."""
    ax.set_title(f"({letter}) {text}".rstrip(), fontsize=FS_TITLE, loc="left", **kw)


def save(fig, out, name):
    """Write name.pdf (vector) and name.png (300 dpi) at the drawn size (no cropping)."""
    out = Path(out)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
