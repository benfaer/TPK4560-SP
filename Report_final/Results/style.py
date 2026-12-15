"""Shared look of the figures: fonts, colours, the time axis with the turbid zones, and the top view.

The figures in the report use Latin Modern Roman. It is used here if it is installed, otherwise DejaVu Serif,
which comes with matplotlib. Only the font changes. Colours are the Okabe-Ito palette, which stays readable with colour blindness.
"""
import logging
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

warnings.filterwarnings("ignore", message="findfont")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
_HAS_LM = any(f.name == "Latin Modern Roman" for f in matplotlib.font_manager.fontManager.ttflist)
FONT = "Latin Modern Roman" if _HAS_LM else "DejaVu Serif"
plt.rcParams.update({
    "font.family": [FONT], "font.size": 7.5, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.solid_capstyle": "round", "savefig.dpi": 300, "pdf.fonttype": 42})

WIDTH = 150 / 25.4                     # text width of the report, 150 mm, in inches
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TRUTH = "#b5b5b5"                      # ground truth in the small top views
ZONE = "#efe9df"                       # turbid water
SMOOTH = "#009E73"                     # the smooth, self-similar stretch, as in the cave overview figure
COLOR = {"mmcn": "#0072B2", "sonar_only": "#E69F00", "mmcn_no_checks": "#009E73", "imu_orbslam3": "#D55E00",
         "svin2": "#CC79A7", "orbslam3_alone": "#9a6b1f"}
ZONE_NUMBER = {"branch": "1", "hall": "2", "wing": "3", "curve": "4"}


def time_axes(ax, rt, t_end):
    """Time axis with the turbid zones, the smooth stretch, the start of lap 2 and the zone numbers on top."""
    for a, b in rt["turbid"].values():
        ax.axvspan(a, b, color=ZONE, lw=0, zorder=0)
    for a, b in rt["stretch"]:
        ax.axvspan(a, b, color=SMOOTH, alpha=0.22, lw=0, zorder=0)
    ax.axvline(rt["lap2_start"], color=INK2, lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, t_end)
    top = ax.get_xaxis_transform()
    for name, (a, b) in rt["turbid"].items():
        ax.text((a + b) / 2, 1.01, ZONE_NUMBER[name.replace("_lap2", "")], transform=top, ha="center",
                va="bottom", fontsize=6, color=INK2)
    ax.text(rt["lap2_start"] + 4, 1.07, "lap 2 →", transform=top, ha="left", va="bottom", fontsize=5.8,
            color=INK2, fontweight="bold")


def top_view(ax, xlim=(-7, 53), ylim=(-22, 25)):
    """Equal axes without ticks or frame, for drawing the cave from above."""
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def scalebar(ax, x=0, y=-18, length=10):
    ax.plot([x, x + length], [y, y], color=INK, lw=1)
    ax.text(x + length / 2, y + 0.8, f"{length} m", ha="center", va="bottom", fontsize=6.5, color=INK2)


_WALLS = {}


def cave_walls(ax, color="#e4e4e4", size=0.04, share=0.25):
    """The cave walls at the depth of the vehicle, drawn as the FLS scans placed at the true pose."""
    if share not in _WALLS:
        _WALLS[share] = C.cave_walls(C.ground_truth(), share=share)
    w = _WALLS[share]
    ax.scatter(w[:, 0], w[:, 1], s=size, c=color, lw=0, rasterized=True, zorder=0)


def zone_paths(gt, rt):
    """The true route inside each turbid zone."""
    return [gt["p"][(gt["t"] >= a) & (gt["t"] <= b), :2] for a, b in rt["turbid"].values()]


def save(fig, name, pdf_dpi=None):
    """Save a figure as PDF for the report and as PNG for a quick look. pdf_dpi sets the resolution of the
    rasterised point clouds in the PDF."""
    C.OUT.mkdir(exist_ok=True)
    fig.savefig(C.OUT / f"{name}.pdf", **({"dpi": pdf_dpi} if pdf_dpi else {}))
    fig.savefig(C.OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", C.OUT / f"{name}.pdf")
