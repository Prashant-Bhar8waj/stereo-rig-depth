"""The look of my study notes for the figures: my handwriting font, a white page, dark ink and
four colours.

The font is not part of this repository. Point HANDWRITING_FONT at a .ttf file to use it; without
it the figures fall back to matplotlib's default font. Characters the handwriting font does not
have (Greek letters, superscripts) are taken from DejaVu Sans.
"""
import os
from pathlib import Path

import matplotlib
from matplotlib import font_manager

INK, BLUE, ORANGE, GREEN, RED, GREY, LIGHT = "#222222", "#2F80ED", "#E8590C", "#12936B", "#D62828", "#9A9A9A", "#F2C94C"
CYCLE = [BLUE, ORANGE, GREEN, RED, GREY, LIGHT]


def use():
    """Set matplotlib up like the notes. Call once, before drawing."""
    path = Path(os.environ.get("HANDWRITING_FONT", Path.home() / "ERA/handwriting_font/PrashantHandwriting.ttf"))
    families = ["DejaVu Sans"]
    if path.exists():
        font_manager.fontManager.addfont(str(path))
        families = [font_manager.FontProperties(fname=str(path)).get_name(), "DejaVu Sans"]
    matplotlib.rcParams.update({
        "font.family": families, "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 1.3, "lines.linewidth": 2.0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE), "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.titlelocation": "left",
    })
