"""Shared figure style: the blue/orange palette of the slides and docs, serif font to match the report."""

import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, LIGHT = "#2a78d6", "#eb6834", "#52514e", "#b9b8b2"
TEXTWIDTH = 6.3  # inches, about \textwidth of the report (A4, 2.3 cm margins)


def use_style(font_size=8.5):
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e4e3df", "grid.linewidth": 0.6, "font.size": font_size, "axes.titlesize": font_size + 0.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.bbox": "tight", "font.family": "serif",
    })


def save(fig, path):
    """Save a figure as PDF and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
