#!/usr/bin/env python3
"""Draw the wave-1 study design and TOC art. Run from any directory with python3."""

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D

from .paths import ProjectPaths
_PATHS = ProjectPaths.from_env()
OUT = _PATHS.figures_dir
DATA = _PATHS.results_dir / "figure1B_data.csv"
LINES = ("253J", "J82", "RT112", "SW780", "T24", "UMUC3")
EV, CELL = "EV preparation", "whole-cell"
INK, SLATE, RULE = "#1E293B", "#475569", "#DCE4EC"
BLUE, ICE, SKY = "#1D4E89", "#EBF4FF", "#8AB7D4"
ORANGE, CREAM, PEACH = "#C85A17", "#FFF4E6", "#F3BA87"
PLUM, LILAC, MAUVE = "#6B46C1", "#F5F3FF", "#B5A3DC"
TEAL, MINT, AQUA = "#0F766E", "#E6FFFA", "#83C4BB"
WHITE = "#FFFFFF"
# The master pipeline imports other plotting modules with their own rcParams.
# Start with the Matplotlib defaults so both entry points render identically.
STYLE = {
    **mpl.rcParamsDefault,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "wave1-ev-proteomes",
    "figure.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "savefig.bbox": None,
}


def smooth_path(points, closed, tension):
    """Cubic spline through the artist's contour landmarks."""
    points = np.asarray(points, dtype=float)
    if closed:
        extended = np.vstack((points[-1], points, points[:2]))
    else:
        extended = np.vstack((points[0], points, points[-1]))
    vertices, codes = [points[0]], [DrawPath.MOVETO]
    for a, b, c, d in zip(extended, extended[1:], extended[2:], extended[3:]):
        vertices.extend((b + (c - a) * tension, c - (d - b) * tension, c))
        codes.extend([DrawPath.CURVE4] * 3)
    if closed:
        vertices.append(points[0])
        codes.append(DrawPath.CLOSEPOLY)
    return DrawPath(vertices, codes)


class Art:
    """A local drawing surface in print points, with downward-positive y."""

    def __init__(self, ax, transform=None):
        self.ax = ax
        self.transform = ax.transData if transform is None else transform

    def at(self, x, y, scale=1, angle=0):
        local = Affine2D().scale(scale).rotate_deg(angle).translate(x, y)
        return Art(self.ax, local + self.transform)

    def patch(self, shape):
        shape.set_transform(self.transform)
        # Preserve painter's order for lines, membrane fills and fine inclusions.
        shape.set_zorder(2)
        self.ax.add_patch(shape)
        return shape

    def oval(self, x, y, rx, ry, fill, edge="none", lw=0.65, angle=0):
        self.patch(Ellipse((x, y), 2 * rx, 2 * ry, angle=angle, fc=fill, ec=edge, lw=lw))

    def poly(self, points, fill, edge="none", lw=0.65):
        self.patch(Polygon(points, facecolor=fill, edgecolor=edge, lw=lw, joinstyle="round"))

    def curve(self, points, edge, lw=0.8, fill=None, tension=0.14):
        path = smooth_path(points, fill is not None, tension)
        self.patch(
            PathPatch(
                path,
                fc="none" if fill is None else fill,
                ec=edge,
                lw=lw,
                capstyle="round",
                joinstyle="round",
            )
        )

    def line(self, points, color=SLATE, lw=0.8, dashed=False):
        path = DrawPath(points)
        self.patch(
            PathPatch(
                path,
                fc="none",
                ec=color,
                lw=lw,
                ls=(0, (2.6, 2)) if dashed else "-",
                capstyle="round",
                joinstyle="round",
            )
        )

    def rect(self, x, y, w, h, fill):
        return self.patch(Rectangle((x, y), w, h, fc=fill, ec="none"))

    def arrow(self, start, end, color=SLATE, dashed=False, bend=0, head=5, lw=None):
        self.patch(
            FancyArrowPatch(
                start,
                end,
                connectionstyle=f"arc3,rad={bend}",
                arrowstyle="-|>",
                mutation_scale=head,
                lw=lw or (1.1 if dashed else 1.2),
                color=color,
                shrinkA=0,
                shrinkB=0,
                linestyle=(0, (2, 2)) if dashed else "-",
                capstyle="round",
                joinstyle="round",
            )
        )

    def label(self, x, y, value, size=7.5, *, color=INK, bold=False, align="center"):
        return self.ax.text(
            x,
            y,
            value,
            transform=self.transform,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            color=color,
            ha=align,
            va="center",
            linespacing=1.05,
            zorder=4,
        )


def canvas(width, height):
    fig = Figure(figsize=(width / 72, height / 72), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return fig, Art(ax)


def nucleus(g, x, y, rx, ry, angle, edge, fill):
    n = g.at(x, y, angle=angle)
    n.oval(0, 0, rx, ry, fill, edge, 0.64)
    n.oval(-0.21 * rx, -0.15 * ry, rx * 0.24, ry * 0.30, edge)
    n.oval(0.33 * rx, 0.29 * ry, rx * 0.11, ry * 0.15, WHITE)


def parent_cell(g):
    g.curve(
        [
            (-16, 4),
            (-11, -1),
            (-9, -5),
            (-4, -6),
            (1, -8),
            (6, -7),
            (9, -4),
            (15, -3),
            (12, 0),
            (16, 4),
            (9, 4),
            (5, 6),
            (-1, 6),
            (-8, 9),
            (-8, 6),
        ],
        ORANGE,
        0.95,
        CREAM,
        0.12,
    )
    g.curve(
        [
            (-12.7, 3.3),
            (-8.4, 1.4),
            (-3.7, 2.6),
            (2, 3.3),
            (7.4, 2.3),
            (12.4, 3.4),
            (7.8, 3.8),
            (3.7, 5.4),
            (-0.9, 5.2),
            (-7.4, 7.5),
            (-6.9, 5),
        ],
        "none",
        0,
        "#F8D6AF",
    )
    g.curve([(-13, 4), (-7, 2), (-3, 3), (2, 4), (8, 3), (13, 4)], PEACH, 0.62)
    g.curve([(-8, -4), (-4, -4), (0, -5), (4, -6)], PEACH, 0.64)
    g.curve([(3, 2), (5, 1), (8, 0), (11, -2)], PEACH, 0.60)
    nucleus(g, -1, -0.7, 5.3, 3.35, -17, ORANGE, PEACH)
    for x, y, angle in [(-7, 2, 18), (6, -3, -32), (5, 3, -18)]:
        g.oval(x, y, 1.4, 0.58, ORANGE, angle=angle)
    for x, y in [(-9, 3), (-6, -2), (8, 1), (2, -5), (-3, 4)]:
        g.oval(x, y, 0.40, 0.40, PEACH)


def dish(g):
    g.curve(
        [(-17, -1), (-14, 2), (0, 4), (14, 2), (17, -1), (17, 3), (13, 6), (0, 8), (-13, 6), (-17, 3)],
        SLATE,
        0.85,
        "#DDE8EC",
        0.09,
    )
    g.oval(0, -1, 17, 5.2, "#FAFDFF", SLATE, 0.9)
    g.oval(0, -0.4, 15, 3.7, "#ECF0EC", "#B2C4CB", 0.43)
    for x, y, s, a in [(-7, -1, 0.35, 4), (2, -2, 0.30, -8), (7, 0.6, 0.32, 0), (-2, 1.6, 0.31, -4)]:
        c = g.at(x, y, s, a)
        c.curve(
            [
                (-9, 1),
                (-6, -1.5),
                (-3.8, -4.5),
                (-1.2, -4),
                (1.1, -4.8),
                (4, -2.1),
                (8, -1.2),
                (5, 0.6),
                (6, 2.2),
                (2.5, 2.6),
                (0, 4.1),
                (-3.2, 2.3),
            ],
            ORANGE,
            0.38,
            PEACH,
            0.12,
        )
        c.oval(0, 0, 2.4, 1.45, ORANGE)
    for x, y, r in [(8, -3.8, 0.8), (11, -5.3, 0.7), (9, -7.3, 0.5), (3, -5.1, 0.56)]:
        g.oval(x, y, r, r, ICE, BLUE, 0.55)
    g.curve([(-12, 4.2), (-5, 5.5), (5, 5.5)], WHITE, 0.8)


def tube(g, pellet=False):
    edge, fill = (BLUE, SKY) if pellet else (ORANGE, PEACH)
    g.curve(
        [(-3.9, -7), (3.9, -7), (3.1, 2), (0.9, 7.9), (-0.4, 8.3), (-3.4, 2)], SLATE, 0.85, WHITE, 0.035
    )
    g.poly([(-3, -1), (2.9, -1), (2.3, 2.4), (0.4, 7.1), (-0.3, 7.1), (-2.6, 2)], ICE if pellet else fill)
    g.oval(0, -0.9, 2.95, 0.83, fill)
    if pellet:
        g.oval(0.05, 6.2, 0.93, 1.18, BLUE, angle=18)
    g.line([(-2.4, -5.5), (-2.2, -2.3)], "#CBD5E1", 0.53)
    g.oval(0, -7.2, 4.5, 1.25, fill, edge, 0.77)


def sec_column(g):
    g.poly(
        [(-3.2, -7), (3.2, -7), (3.2, 4.6), (1, 6), (1, 8), (-1, 8), (-1, 6), (-3.2, 4.6)],
        WHITE,
        TEAL,
        0.76,
    )
    g.rect(-2.65, -3.6, 5.3, 7.5, "#CAEBE5")
    for row in range(4):
        for x in (-1.55, 0.65):
            g.oval(x + 0.48 * (row % 2), -2.8 + row * 1.8, 0.66, 0.66, AQUA, TEAL, 0.27)
    g.line([(-3.4, -7), (3.4, -7)], TEAL, 1.3)
    g.oval(0, 9.7, 0.68, 0.92, TEAL)


def rank_bars(g, color):
    for i, width in enumerate((9, 6.8, 5.1, 3.1)):
        g.line([(0, i * 2.25), (width, i * 2.25)], color, 1.05)


def fork(g, color, cup=False, lw=1.05):
    """Surface receptor with its membrane anchor at the local origin."""
    g.line([(0, 1), (0, -2.1)], color, lw)
    if cup:
        g.curve([(-2.3, -4.8), (-1.8, -2.8), (0, -2.1), (1.8, -2.8), (2.3, -4.8)], color, lw)
    else:
        g.line([(-2.2, -4.2), (0, -2.1), (2.2, -4.2)], color, lw)


def protein(g, x, y, scale, color, edge="none"):
    p = g.at(x, y, scale)
    p.curve(
        [
            (-1.8, 0.1),
            (-1.2, -1.25),
            (-0.3, -1),
            (1, -1.7),
            (2, -0.6),
            (1.35, 0.25),
            (1.6, 1.25),
            (0.6, 1.6),
            (-0.4, 0.85),
            (-1.55, 1.1),
        ],
        edge,
        0.38,
        color,
        0.15,
    )


def vesicle(g):
    """Bilayer leaflets, membrane-spanning proteins, cargo and external serum."""
    g.oval(0, 0, 10, 10, "#C1DCE8", BLUE, 0.72)
    g.oval(0, 0, 8.15, 8.15, "#F2F8FC", BLUE, 0.58)
    for theta in np.linspace(0, 360, 38, endpoint=False):
        lipid = g.at(0, 0, angle=theta)
        lipid.line([(-0.16, -9.6), (-0.32, -9.19), (-0.17, -8.9)], "#6999B7", 0.35)
        lipid.line([(0.06, -8.57), (0.26, -8.94)], "#6999B7", 0.35)
        lipid.oval(0, -9.88, 0.34, 0.31, BLUE)
        lipid.oval(0.10, -8.16, 0.26, 0.24, "#537F9D")
    for angle in (-49, 102):
        span = g.at(0, 0, angle=angle)
        span.curve(
            [
                (-1.8, -7.8),
                (-1.6, -10.4),
                (-1.1, -11.2),
                (-0.65, -10.2),
                (-0.6, -8.0),
                (0, -7.7),
                (0.22, -10.4),
                (1, -11.8),
                (1.65, -11.2),
                (1.4, -7.5),
            ],
            TEAL,
            1.16,
            tension=0.11,
        )
    for angle in (24, 155, 244):
        root = g.at(0, 0, angle=angle).at(0, -9.5)
        fork(root.at(0, 0, 0.79), BLUE, cup=(angle == 155), lw=1.02)
    club = g.at(0, 0, angle=74)
    club.line([(0, -8), (0, -11.7)], BLUE, 1.05)
    club.oval(0, -12.2, 1.2, 1.65, SKY, BLUE, 0.56, angle=15)
    for x, y, s, c in [(-3.4, -2.4, 0.78, SKY), (2.3, 2.7, 0.9, TEAL), (1.3, -5, 0.56, "#A2BED2")]:
        protein(g, x, y, s, c)
    g.curve([(-5, 2.5), (-3.9, 3.5), (-4.4, 4.3), (-3.1, 4.7)], BLUE, 0.70)
    for x, y, r in [(0.6, -0.9, 0.63), (4.7, -1.8, 0.49), (-0.9, 5.6, 0.58)]:
        g.oval(x, y, r, r, SKY)
    for x, y, s in [(-10.9, -4.6, 0.83), (4.9, 9.8, 0.72), (13.1, 5.7, 0.8), (15.1, 8.8, 0.64)]:
        protein(g, x, y, s, "#AFBAC5", "#647789")


def macrophage(g, color=PLUM, fill=LILAC, mid=MAUVE):
    rim = [
        (-9.4, -0.5),
        (-8, -3),
        (-8.9, -5.9),
        (-7.2, -6.1),
        (-6.4, -5.4),
        (-4.9, -7.6),
        (-2.1, -7.2),
        (0.3, -8.7),
        (2.5, -7.4),
        (4.4, -7.1),
        (6.6, -8),
        (7, -6.9),
        (5.9, -4.9),
        (7.9, -3.7),
        (8.1, -1.4),
        (10.3, 0.2),
        (9.8, 1.8),
        (7.8, 2.5),
        (7.3, 5.3),
        (4.6, 5.7),
        (2.4, 7.9),
        (0.2, 7.3),
        (-2.1, 8.3),
        (-4.2, 6.9),
        (-6.5, 7.3),
        (-7.1, 6.4),
        (-6.6, 4.6),
        (-8.9, 3.6),
        (-8.7, 1.7),
    ]
    g.curve(rim, color, 0.91, fill, 0.24)
    g.curve(
        [
            (-8.6, -0.3),
            (-7.4, 1.8),
            (-7.4, 3),
            (-5.6, 3.7),
            (-5.1, 5.6),
            (-2.3, 6.4),
            (0.2, 5.8),
            (2.1, 6.2),
            (4.1, 4.9),
            (6.6, 4.4),
            (5.4, 5.3),
            (4.1, 5.6),
            (2.2, 7.1),
            (0.2, 6.8),
            (-2, 7.4),
            (-4.2, 6.1),
            (-6.3, 6.6),
            (-5.9, 4.3),
            (-8, 3.2),
            (-7.9, 1.5),
        ],
        "none",
        0,
        "#DFD7F3",
    )
    g.curve(
        [
            (-2.8, -4.5),
            (0.1, -4.9),
            (1.5, -3.3),
            (0.2, -2),
            (-1.1, -0.9),
            (-0.6, 1),
            (1.2, 2.7),
            (-0.5, 4),
            (-3.8, 2.5),
            (-4.8, -0.4),
        ],
        color,
        0.65,
        mid,
    )
    for x, y, r in [(4.1, -2.4, 1.5), (4.1, 2.5, 1.0), (-5.6, 2, 0.83), (1, 5, 0.64)]:
        g.oval(x, y, r, r, WHITE, mid, 0.52)
    for x, y in [(5.8, -0.2), (2, -4.9), (-6.0, -2.1), (2.3, 0.5), (-3.2, 5.1)]:
        g.oval(x, y, 0.53, 0.53, mid)
    fork(g.at(-5.8, -6.5, 0.74, -32), color, cup=True, lw=0.75)
    fork(g.at(7.7, 4.8, 0.51, 116), color, lw=0.72)


def dendritic(g, color=PLUM, fill=LILAC, mid=MAUVE):
    rim = [
        (-4, -3.4),
        (-5.3, -6),
        (-8.8, -8.4),
        (-5.8, -7.5),
        (-6.1, -10),
        (-3.7, -6.4),
        (-1.4, -4.4),
        (0.3, -5.5),
        (2.1, -11),
        (2.6, -7.7),
        (5.1, -9.4),
        (3.5, -6.5),
        (2.6, -3.7),
        (4.6, -2.5),
        (7, -3.7),
        (10.3, -7),
        (8.6, -3.6),
        (12.4, -4.2),
        (8.7, -2.2),
        (5.6, -0.2),
        (4.8, 1.9),
        (7.7, 3),
        (10.8, 3.3),
        (8.5, 4.1),
        (10, 7),
        (6.3, 4.7),
        (3.1, 3.8),
        (2, 6.4),
        (3.3, 10.2),
        (1.3, 8.6),
        (0.4, 11.8),
        (-0.4, 7.5),
        (-1.8, 4.2),
        (-3.9, 4.5),
        (-6.1, 6.6),
        (-8.2, 10),
        (-7.8, 6.9),
        (-11.2, 8),
        (-7.7, 5.5),
        (-5.1, 2.6),
        (-5.7, 0.5),
        (-10, -0.5),
        (-12, -1.9),
        (-8.6, -1.4),
        (-10.4, -3.9),
        (-7.3, -2.4),
    ]
    g.curve(rim, color, 0.85, fill, 0.075)
    for points in [
        [(-7.8, -7.7), (-4, -4.8), (-2.4, -2.6)],
        [(8.7, -3.5), (5, -2), (2.2, -1.5)],
        [(-7.8, 6.7), (-4.8, 3.9), (-2.9, 2.5)],
        [(7.4, 4.5), (4.8, 3.1), (2.9, 2.4)],
    ]:
        g.curve(points, mid, 0.46)
    nucleus(g, -0.6, 0.0, 2.8, 2.1, -32, color, mid)
    for x, y in [(2.6, -2), (-2, 2.7), (3.4, 0.9), (-3.6, -2)]:
        g.oval(x, y, 0.49, 0.49, mid)
    fork(g.at(6.5, -3.3, 0.54, 44), color, cup=True, lw=0.72)


def lymphocyte(g, color=PLUM, fill=LILAC, mid=MAUVE):
    g.curve(
        [
            (-7.8, -2),
            (-5.6, -6.5),
            (-0.6, -8),
            (4.3, -7),
            (7.6, -3.9),
            (8.2, 0.5),
            (6.4, 5),
            (2, 7.4),
            (-3, 7.2),
            (-6.8, 4.2),
        ],
        color,
        0.95,
        fill,
    )
    nucleus(g, -1.0, -0.5, 5.2, 4.9, 17, color, mid)
    for x, y in [(4.6, 2.5), (2.6, 5.2), (5.7, -1.3)]:
        g.oval(x, y, 0.52, 0.52, color)
    fork(g.at(-4.7, -6.4, 0.62, -37), color, lw=0.82)
    fork(g.at(7.8, -1.2, 0.62, 81), color, cup=True, lw=0.82)
    g.line([(-6, 5.1), (-7.1, 6.5)], color, 1)


def lining_cell(g):
    g.curve(
        [
            (-14, 3.1),
            (-10, 1),
            (-7, -2),
            (-2, -4.7),
            (2, -4.2),
            (7, -2.5),
            (14, -3),
            (11, -0.2),
            (6, 2),
            (2, 4.5),
            (-3, 5),
            (-8, 3.9),
        ],
        PLUM,
        0.92,
        LILAC,
    )
    nucleus(g, -0.2, -0.1, 4.3, 2.0, -18, PLUM, MAUVE)
    g.curve([(-10, 2.6), (-6, 1.6), (-4, 0.6)], MAUVE, 0.56)
    g.curve([(4, -0.3), (7, -1.2), (10, -1.5)], MAUVE, 0.56)
    fork(g.at(4.8, -3.3, 0.66, 19), PLUM, cup=True, lw=0.79)
    fork(g.at(-5.4, 4.2, 0.56, 199), PLUM, lw=0.75)


def lungs(g):
    for sign in (-1, 1):
        lobe = Art(g.ax, Affine2D().scale(sign, 1) + g.transform)
        lobe.curve(
            [
                (1.2, -2.4),
                (3.9, -7.2),
                (6.4, -8.4),
                (8.7, -5.2),
                (10.9, 1.6),
                (11.6, 6.3),
                (10, 8.9),
                (5.5, 7.4),
                (2.1, 5.7),
                (1.1, 2.5),
            ],
            TEAL,
            0.89,
            "#C5E9E1",
        )
        lobe.curve(
            [
                (6.5, -7.7),
                (8.2, -4.5),
                (10.1, 1.5),
                (10.8, 5.7),
                (9.9, 7.6),
                (7.3, 7),
                (9, 5.7),
                (9.4, 3.5),
                (8.7, 0.1),
                (7.8, -4),
            ],
            "none",
            0,
            "#9ED3C8",
        )
        if sign > 0:
            lobe.curve([(3.2, 1.6), (5.7, 1.1), (8.2, -0.1), (9.8, -1)], "#64ABA0", 0.52)
        lobe.curve([(0.3, -4.8), (0.5, -1.7), (3.8, 0.2), (6.9, 3.8)], TEAL, 1.05)
        lobe.line([(3.6, 0.2), (4.2, -2.9), (5.7, -4.7)], TEAL, 0.62)
        lobe.line([(5.3, 2), (7.8, 1.1), (8.9, 1.5)], TEAL, 0.56)
        lobe.curve([(6.2, 3), (5.8, 5), (6.5, 5.9)], TEAL, 0.51)
        lobe.line([(4.4, -2.9), (3.2, -4.1)], "#4D998F", 0.44)
        lobe.line([(7.7, 1.1), (8.2, -0.2)], "#4D998F", 0.45)
        lobe.line([(6.6, 3.3), (8.5, 3.1)], "#4D998F", 0.43)
        lobe.curve([(10.9, 3.8), (9.3, 4.1), (8, 5.3), (7, 6.4)], "#529F96", 0.55)
    g.line([(0, -10.5), (0, -3.1)], TEAL, 2.5)
    for y in (-9.9, -8.4, -6.9, -5.4):
        g.line([(-0.72, y), (0.72, y)], MINT, 0.44)


def cell_cluster(g):
    for x, y, r in [(-4, -3.2, 3.9), (1.5, -4.1, 3.7), (4.7, 0.2, 4.6), (-4.4, 2.9, 4.2), (0.2, 3, 4.7)]:
        c = g.at(x, y, r / 4)
        c.curve(
            [
                (-3.8, -1.2),
                (-2.4, -3.8),
                (1.2, -4),
                (3.6, -2.1),
                (3.8, 1.8),
                (1.2, 3.8),
                (-2.1, 3.5),
                (-3.9, 1.5),
            ],
            ORANGE,
            0.64,
            CREAM,
        )
        c.oval(-0.3, -0.2, 1.65, 1.2, PEACH, ORANGE, 0.37, angle=-20)
    for x, y, r in [(8, -4, 1.6), (11, -6.1, 1.0), (10.5, -2.7, 0.65)]:
        g.oval(x, y, r, r, ICE, BLUE, 0.54)


def tcell_source(g):
    lymphocyte(g.at(-2, 1, 0.85), TEAL, MINT, AQUA)
    for x, y, r in [(4.9, -2.7, 1.35), (8.1, -4.4, 1.1), (9.4, -1.2, 0.77)]:
        g.oval(x, y, r, r, ICE, BLUE, 0.62)
    g.oval(-8, -5.2, 1.45, 1.45, TEAL)


def fbs_control(g):
    g.curve(
        [(0, -8), (3, -3.4), (5, 1), (4, 4.7), (0.4, 6.2), (-3.6, 5.2), (-5.1, 1), (-3.2, -3.1)],
        SLATE,
        0.9,
        "#E2EAF0",
    )
    protein(g, 0, 1.4, 1.05, "#A6B6C3", SLATE)
    g.line([(-6.4, 7), (6.1, -7)], WHITE, 2.8)
    g.line([(-6.4, 7), (6.1, -7)], TEAL, 1.35)


def pc_control(g):
    g.line([(-7, -6), (-7, 6.7), (7, 6.7)], SLATE, 0.68)
    for x, y in [(-4, 3), (-2, 3), (-1, 0.2), (0.4, 2.1), (2.2, -0.4), (3, -2.6), (5.5, -2.4), (4, -5)]:
        g.oval(x, y, 0.85, 0.85, AQUA)
    g.arrow((-5.1, 4.7), (6.5, -6.1), TEAL, head=4, lw=0.95)


def anchor_control(g):
    g.rect(-8, 0.3, 16, 3.8, "#D6E7ED")
    for x in np.arange(-7.4, 8, 2.1):
        g.line([(x, 0.4), (x + 0.35, 2)], SKY, 0.44)
        g.line([(x, 4.1), (x - 0.25, 2.6)], SKY, 0.44)
        g.oval(x, 0.3, 0.69, 0.53, SKY, BLUE, 0.24)
        g.oval(x, 4.1, 0.69, 0.53, SKY, BLUE, 0.24)
    g.curve(
        [
            (-1.5, 5.5),
            (-1.7, 1.2),
            (-2.3, -2.5),
            (-4, -4.3),
            (-4.1, -6.2),
            (-2.1, -6.9),
            (-0.3, -5),
            (1.4, -4.4),
            (2.1, -2.1),
            (1, 1.8),
            (1.4, 5.7),
        ],
        TEAL,
        0.77,
        AQUA,
        0.11,
    )


def pairing(g, detailed=True):
    """An opposing EV leaflet and recipient membrane, with a keyed ligand and pocket."""
    for sign, edge, fill, membrane in [(1, BLUE, ICE, SKY), (-1, PLUM, LILAC, MAUVE)]:
        side = Art(g.ax, Affine2D().scale(sign, 1) + g.transform)
        side.curve(
            [
                (-25, -12),
                (-17, -10),
                (-11, -5),
                (-9.5, 0),
                (-11, 5),
                (-17, 10),
                (-25, 12),
                (-28, 8),
                (-29, 0),
                (-28, -8),
            ],
            "none",
            0,
            fill,
        )
        top = [(-25, -12), (-17, -10), (-11, -5), (-9.5, 0), (-11, 5), (-17, 10), (-25, 12)]
        side.curve(top, edge, 0.96)
        inner = [(x - 1.9, 0.88 * y) for x, y in top]
        side.curve(inner, membrane, 0.92)
        if detailed:
            for t in np.linspace(-1, 1, 15):
                y = 11.7 * np.sin(1.37 * t)
                x = -9.5 - 13.8 * (1 - np.cos(1.37 * t))
                side.line([(x - 1.7, y * 0.88), (x - 0.6, y * 0.97)], membrane, 0.43)
            for dx, dy, r in [(-21, 2, 1.2), (-23.5, -4, 0.82), (-16.6, -1, 0.55)]:
                side.oval(dx, dy, r, r, membrane)
    g.curve(
        [
            (-13, -1.5),
            (-9, -1.3),
            (-6.5, -0.75),
            (-4.4, -0.9),
            (-3.4, -2.7),
            (-1.9, -2.6),
            (-0.5, 0),
            (-1.9, 2.5),
            (-3.6, 2.6),
            (-4.6, 1),
            (-7.4, 1.3),
            (-12.8, 1.3),
        ],
        BLUE,
        0.81,
        SKY,
        0.10,
    )
    g.curve(
        [
            (12.7, -1.3),
            (8.1, -1.3),
            (5.1, -1.1),
            (3.2, -3.5),
            (0.6, -4.8),
            (-1.3, -4.6),
            (-1.6, -3.6),
            (0.6, -2.3),
            (1.9, 0),
            (0.7, 2.3),
            (-1.6, 3.6),
            (-1.3, 4.6),
            (0.6, 4.8),
            (3.2, 3.5),
            (5.1, 1.1),
            (8.1, 1.3),
            (12.7, 1.3),
        ],
        PLUM,
        0.83,
        MAUVE,
        0.09,
    )


def sources(g, include_tcell):
    dish(g.at(27.8, 63.5, 1.23))
    # Branch at the culture dish. Each experimental arm retains its own colour.
    g.line([(50, 63.5), (54, 63.5)], SLATE, 1.05)
    for y, color in [(45, ORANGE), (83, BLUE)]:
        g.line([(54, 63.5), (54, y)], color, 1.2)
        g.arrow((54, y), (63, y), color, head=4.5)
    tube(g.at(70, 45, 0.96, 13))
    rank_bars(g.at(77, 42, 0.9), ORANGE)
    tube(g.at(69, 82, 0.95, 14), pellet=True)
    sec_column(g.at(81.5, 82, 0.84))
    g.label(92, 41, "Whole-cell lysate", 8.6, bold=True, color=ORANGE, align="left")
    g.label(92, 53, "6 bladder · 3 CRC · AML", 7.65, color=SLATE, align="left")
    g.label(92, 79, "EV preparation", 8.6, bold=True, color=BLUE, align="left")
    g.label(92, 91, "dUC & SEC · CM control", 7.65, color=SLATE, align="left")
    # The dotted magnification leaders are guides, without directional arrowheads.
    g.line([(70.6, 90), (49.2, 115)], "#A5BACB", 0.54, True)
    vesicle(g.at(33.5, 135, 1.82))
    g.line([(42, 116), (49, 111.7), (62, 111.7)], "#8296A5", 0.6)
    g.label(66, 111.7, "Transmembrane & corona", 7.65, align="left")
    g.line([(59.9, 150.5), (62.3, 150.5), (67, 145.1), (72, 145.1)], "#8296A5", 0.6)
    g.label(75.5, 145.1, "Co-isolated proteins", 7.65, align="left")
    g.line([(12, 167), (181, 167)], RULE, 0.6)
    lungs(g.at(35, 186, 1.31))
    cell_cluster(g.at(94, 186, 1.39))
    g.label(35, 211, "14 lung\nexplants", 7.7, bold=True)
    g.label(35, 229, "Serum-free\npairs", 7.65, color=SLATE)
    g.label(94, 211, "108 EV\nprofiles", 7.7, bold=True)
    g.label(94, 229, "Cell-line\ncohort", 7.65, color=SLATE)
    if include_tcell:
        tcell_source(g.at(155, 189, 1.24))
        g.label(154, 173.2, "CD3/CD28", 7.65, color=TEAL)
        g.label(154, 211, "Human T-cell\nEVs", 7.7, bold=True)
        g.label(154, 229, "Activated vs\nresting", 7.65, color=SLATE)
    else:
        sec_column(g.at(149, 186, 1.22))
        for x, y, r in [(157, 189, 3.6), (164, 184, 2.2), (163, 193, 1.5)]:
            g.oval(x, y, r, r, ICE, BLUE, 0.7)
        g.label(154, 211, "AML SEC\nEVs", 7.7, bold=True)
        g.label(154, 229, "Myeloid\nleukemia", 7.65, color=SLATE)


def atlas(g):
    g.label(268.5, 29.5, "CELLxGENE", 9, bold=True, color=PLUM)
    g.label(268.5, 40.5, "656 cell types · 30 tissues", 7.75)
    g.label(268.5, 50.3, "2,113 healthy · 3,953 TME", 7.65, color=SLATE)
    g.label(268.5, 60.2, "47 lung TME groups", 7.65, color=SLATE)
    macrophage(g.at(228, 80.5, 1.34))
    dendritic(g.at(305, 80.5, 1.14))
    g.label(228, 99.7, "Macrophage", 7.65)
    g.label(305, 99.7, "Dendritic cell", 7.65)
    lymphocyte(g.at(228, 118.7, 1.17))
    lining_cell(g.at(302.5, 118.7, 1.30))
    g.label(228, 135, "T / NK cell", 7.65)
    g.label(302.5, 135, "Endothelial / epithelial", 7.65)
    pairing(g.at(222, 153.6, 0.56), detailed=False)
    g.label(246, 149.1, "CellChatDB", 8.1, bold=True, color=PLUM, align="left")
    g.label(246, 159.9, "Signaling & docking", 7.65, color=SLATE, align="left")
    g.line([(196, 167), (340, 167)], RULE, 0.6)
    for x, draw, title, detail in [
        (214, fbs_control, "Serum-list", "mask (642)"),
        (268, pc_control, "Core-EV", "marker rank"),
        (322, anchor_control, "Membrane", "annotation"),
    ]:
        draw(g.at(x, 187, 1.40))
        g.label(x, 210, title, 7.65, bold=True)
        g.label(x, 221.5, detail, 7.65, color=SLATE)


def contrast(g):
    g.label(378, 32, "Whole cell", 7.65, color=ORANGE, bold=True)
    g.label(419, 32, "EV", 7.65, color=BLUE, bold=True)
    g.label(478, 32, "Atlas receptors", 7.65, color=PLUM, bold=True)
    rank_bars(g.at(373, 42), ORANGE)
    rank_bars(g.at(414, 42), BLUE)
    for x in (473, 479, 485):
        fork(g.at(x, 48, 0.9), PLUM, cup=(x == 479), lw=0.82)
    g.line([(471, 49.1), (487, 49.1)], MAUVE, 0.8)
    g.arrow((378, 53), (404, 72), ORANGE, True, bend=0.14, head=5)
    g.arrow((419, 53), (415, 71), BLUE, True, bend=-0.08, head=5)
    g.arrow((478, 53), (457, 71), PLUM, True, bend=-0.13, head=5)
    pairing(g.at(432, 87.4, 1.34))
    g.label(420, 107.5, "Λ", 8.3, color=BLUE)
    g.label(445, 107.5, "Γ", 8.3, color=PLUM)
    g.label(432, 120, "Predicted compatibility", 8.25, bold=True)
    g.label(432, 132, "Scores Z, S, A", 7.8, color=SLATE)
    g.line([(355, 143), (506, 143)], RULE, 0.6)
    g.label(431, 154, "Δ(EV − Cell) in replicate SD", 8.05, bold=True)

    # An illustrative contrast scale, deliberately without a measured lineage axis.
    zero = 400
    g.line([(zero, 163), (zero, 192)], "#8D9DAB", 0.65)
    for y, delta in [(166, 24), (173, 16), (180, -12), (187, -25)]:
        color = BLUE if delta > 0 else ORANGE
        g.line([(zero, y), (zero + delta, y)], color, 1.3)
        g.oval(zero + delta, y, 2.1, 2.1, color)
    g.line([(zero, 196), (zero, 199), (zero + 13, 199), (zero + 13, 196)], SLATE, 0.75)
    g.label(zero + 6.5, 206.5, "1 SD", 7.65)
    # Full and thinned rank profiles followed by a permutation-null distribution.
    g.label(455.5, 164.5, "20×", 7.65, color=SLATE)
    g.label(487.5, 164.5, "499×", 7.65, color=SLATE)
    for i, h in enumerate((12, 10, 9, 6, 5, 3)):
        g.line([(444 + 2 * i, 182), (444 + 2 * i, 182 - h)], SKY, 1)
        if i in (0, 2, 4):
            g.line([(461 + 2 * i, 182), (461 + 2 * i, 182 - h)], BLUE, 1)
    g.arrow((455.5, 175), (459, 175), SLATE, True, head=2.8, lw=0.55)
    for i, h in enumerate((2, 4, 6, 9, 10, 8, 5, 3, 1.7)):
        g.line([(478 + 2.0 * i, 182), (478 + 2.0 * i, 182 - h)], "#8E9FAE", 1)
    g.line([(477, 184.2), (496, 184.2)], SLATE, 0.54)
    for dx in (1, 3.5, 6.5, 8.1, 10.3, 13.1, 15.8):
        g.line([(478 + dx, 186.3), (478 + dx, 188.5)], SLATE, 0.48)
    g.label(469.4, 201, "Depth & permutation\ncontrols", 7.65, color=SLATE)
    g.line([(355, 214), (506, 214)], RULE, 0.6)
    g.arrow((364, 223), (380, 223), head=4.8)
    g.label(386, 223, "Sample isolation", 7.65, align="left")
    g.arrow((364, 234.5), (380, 234.5), dashed=True, head=4.8)
    g.label(386, 234.5, "Computational scoring", 7.65, align="left")


def panel_a(g, include_tcell):
    for x, right, tint in [(4, 187, "#F8FAFC"), (189.5, 347.5, "#FBF9FF"), (350, 514.4, "#F6FBF9")]:
        g.rect(x, 22, right - x, 217, tint).set_zorder(0)
    g.label(4, 11.5, "A.", 11.5, bold=True, align="left")
    for x, right, title in [
        (23, 184, "Paired & Primary Proteomes"),
        (195, 344, "Single-Cell Atlas & Controls"),
        (356, 509, "Compatibility Contrast"),
    ]:
        g.label(x, 11.5, title, 9, bold=True, align="left")
        g.line([(x, 20), (right, 20)], RULE, 0.64)
    sources(g, include_tcell)
    atlas(g)
    contrast(g)


def read_scores(data_csv: Path | None = None):
    groups = defaultdict(list)
    sample_ids = set()
    src = Path(data_csv) if data_csv else DATA
    with src.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["cell_line"], row["sample_type"])
            score = float(row["score_specificity"])
            sid = row["sample_id"]
            if (
                not sid
                or sid in sample_ids
                or not np.isfinite(score)
                or row["recipient_category"] != "epithelial cell of lower respiratory tract"
            ):
                raise ValueError(f"Unexpected specificity record for {sid!r}")
            groups[key].append(score)
            sample_ids.add(sid)
    expected = {(line, arm) for line in LINES for arm in (EV, CELL)}
    if groups.keys() != expected or any(len(scores) != 3 for scores in groups.values()):
        raise ValueError("Panel B requires triplicates of both sample types for each of six lines")
    return {key: np.asarray(values) for key, values in groups.items()}


def panel_b(fig, g, groups):
    width, height = fig.get_size_inches() * 72
    g.label(4, 250, "B.", 11.5, bold=True, align="left")
    ax = fig.add_axes([59 / width, 31 / height, (width - 68) / width, 131 / height])
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set(color="#94A3AD", linewidth=0.65)
    ax.tick_params(length=2.5, width=0.6, labelsize=7.7, pad=3, color="#94A3AD")
    ax.set(xlim=(-0.55, 6.38), ylim=(-0.34, 0.34))
    ax.set_yticks(np.arange(-0.3, 0.31, 0.1))
    ax.set_xticks(range(6), LINES)
    ax.set_ylabel(
        "Specificity score S\n(respiratory epithelium)", fontsize=8.2, labelpad=6, linespacing=1.07
    )
    ax.set_xlabel("Bladder carcinoma cell line", fontsize=8.2, labelpad=4)
    ax.axhline(0, color="#8293A4", lw=0.65, ls=(0, (1, 2)), zorder=0)
    for i, line in enumerate(LINES):
        for arm, color, marker, offset in [(EV, BLUE, "o", -0.18), (CELL, ORANGE, "s", 0.18)]:
            scores = groups[line, arm]
            ymin, ymax = ax.get_ylim()
            if scores.min() <= ymin or scores.max() >= ymax:
                raise ValueError(f"Score outside the plotted range for {line}, {arm}")
            # Only the horizontal offsets are jittered. Keep every deposited ordinate.
            x = i + offset + np.array([-0.071, 0, 0.071])
            dots = ax.scatter(
                x, scores, s=20, marker=marker, facecolor=color, edgecolor=WHITE, linewidth=0.38, zorder=4
            )
            if not np.array_equal(dots.get_offsets()[:, 1], scores):
                raise ValueError(f"Plotted scores differ from the CSV for {line}, {arm}")
            ax.plot(
                i + offset + np.array([-0.13, 0.13]),
                [scores.mean()] * 2,
                color=color,
                lw=1.3,
                zorder=2,
                solid_capstyle="round",
            )
        ax.annotate(
            "",
            xy=(i, groups[line, EV].mean()),
            xytext=(i, groups[line, CELL].mean()),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#778899",
                lw=0.8,
                linestyle=(0, (3, 2)),
                mutation_scale=6,
                shrinkA=0,
                shrinkB=0,
            ),
        )
    tau_ex = float(np.sqrt(np.mean([np.var(scores, ddof=1) for scores in groups.values()])))
    bottom = 0.02
    ax.errorbar(
        5.84,
        bottom,
        yerr=[[0], [tau_ex]],
        fmt="none",
        ecolor=INK,
        elinewidth=0.9,
        capsize=3.4,
        capthick=0.9,
    )
    ax.text(5.84, bottom + tau_ex + 0.017, "1 replicate SD", va="bottom", ha="center", fontsize=7.65)
    handles = [
        Line2D(
            [], [], marker=marker, ls="none", markeredgewidth=0, color=color, markersize=4.7, label=label
        )
        for marker, color, label in [("o", BLUE, EV), ("s", ORANGE, "Whole-cell proteome")]
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        frameon=False,
        ncol=2,
        fontsize=7.6,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.6,
        borderpad=0.05,
    )
    return ax, tau_ex


def graphical_abstract(include_tcell):
    width, height = np.array([50, 60]) * 72 / 25.4
    fig, g = canvas(width, height)
    g.label(31.5, 8, "Whole cell", 8.7, bold=True, color=ORANGE)
    g.label(105.5, 8, "EV proteome", 8.7, bold=True, color=BLUE)
    parent_cell(g.at(32, 30.5, 1.43))
    for x, y, r in [(50, 23.9, 1.5), (54, 20.6, 1.0)]:
        g.oval(x, y, r, r, ICE, BLUE, 0.61)
    g.arrow((60, 29), (78, 29), SLATE, head=5.8)
    vesicle(g.at(103, 32, 1.25))
    # Both sources feed the computational comparison; filter is on the EV branch.
    g.arrow((31, 45), (37.5, 66), ORANGE, True, bend=0.13, head=4.8)
    g.line([(102, 48), (102, 50.2)], BLUE, 0.92, True)
    g.poly(
        [(73.8, 52.4), (82.8, 52.4), (79.8, 56.1), (79.8, 58.4), (77.7, 59), (77.7, 56)], ICE, BLUE, 0.68
    )
    g.line([(75.5, 54), (81, 54)], SKY, 0.65)
    g.label(111.8, 55.8, "−FBS · Core", 7.4, bold=True, color=BLUE)
    g.arrow((102, 61), (99.5, 66.5), BLUE, True, head=4.5)
    g.rect(3, 68, width - 6, 20, LILAC).set_zorder(0)
    pairing(g.at(20.5, 78, 0.46), detailed=False)
    g.label(39, 78, "CELLxGENE", 7.9, bold=True, color=PLUM, align="left")
    g.label(92, 78, "· 656 types", 7.9, color=PLUM, align="left")
    g.arrow((70.8, 88.5), (70.8, 94), PLUM, True, head=4.2, lw=0.9)
    rows = [
        ("Carcinoma\nEVs", "T/NK", lymphocyte, ORANGE, 1),
        ("Lung\nexplant EVs", "Macrophage", macrophage, BLUE, -1),
    ]
    rows.append(
        ("Activated\nT-cell EVs", "DC", dendritic, TEAL, -1)
        if include_tcell
        else ("AML SEC\nEVs", "T/NK", lymphocyte, TEAL, -1)
    )
    for i, (source, target, draw, color, direction) in enumerate(rows):
        y = 105.9 + 24.3 * i
        if i:
            g.line([(5, y - 12.15), (width - 5, y - 12.15)], RULE, 0.52)
        g.label(6, y, source, 7.6, bold=True, align="left")
        d = g.at(62.2, y, direction)
        d.poly(
            [(-1.25, -4.8), (1.25, -4.8), (1.25, 0.8), (3.65, 0.8), (0, 5.1), (-3.65, 0.8), (-1.25, 0.8)],
            color,
        )
        draw(g.at(79, y, 0.97), PLUM, LILAC, MAUVE)
        g.label(92.5, y, target, 7.35, align="left")
    words = [
        word
        for text in g.ax.texts
        for word in text.get_text().split()
        if any(char.isalnum() for char in word)
    ]
    if len(words) > 22:
        raise ValueError(f"TOC text exceeds the word budget ({len(words)} words)")
    return fig


def validate_text(fig, plot=None):
    # findobj includes tick labels, both axis titles, mathtext and legend entries.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    visible = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in visible]
    page = fig.bbox
    for name, box in boxes:
        if not (page.contains(box.x0, box.y0) and page.contains(box.x1, box.y1)):
            raise ValueError(f"Label outside the canvas: {name!r}")
    half_gap = 0.65 * fig.dpi / 72
    for (name, a), (other, b) in combinations(boxes, 2):
        if a.padded(half_gap).overlaps(b.padded(half_gap)):
            raise ValueError(f"Overlapping labels: {name!r} and {other!r}")
    # Check arrowheads and the actual illustration paths as well as label pairs.
    # Only the background washes intentionally share space with type.
    for shape in fig.axes[0].patches:
        if shape.get_zorder() == 0:
            continue
        path = shape.get_transform().transform_path(shape.get_path())
        extent = path.get_extents()
        pad = half_gap + shape.get_linewidth() * fig.dpi / 144
        for name, bounds in boxes:
            padded = bounds.padded(pad)
            if extent.overlaps(padded) and path.intersects_bbox(
                padded, filled=shape.get_facecolor()[-1] > 0
            ):
                raise ValueError(f"Illustration touches label: {name!r}")
    if plot is not None:
        box = plot.yaxis.label.get_window_extent(renderer)
        if box.y0 < plot.bbox.y0 or box.y1 > plot.bbox.y1:
            raise ValueError("The specificity axis title extends beyond the data panel")
        if plot.bbox.height / fig.dpi * 25.4 < 46:
            raise ValueError("Panel B is shorter than 46 mm")
    return len(boxes)


def export(fig, stem, plot=None, out_dir: Path | None = None):
    labels = validate_text(fig, plot)
    dest = Path(out_dir) if out_dir else OUT
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "png").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as staging:
        stage = Path(staging)
        fig.savefig(stage / f"{stem}.pdf", metadata={"Title": stem, "CreationDate": None})
        fig.savefig(stage / f"{stem}.svg", metadata={"Title": stem, "Date": None})
        # The nearest integer pixel dimensions give the most accurate print size
        # in the PNG. Keep the exact physical dimensions for the vector files.
        inches = fig.get_size_inches()
        raster_inches = np.rint(inches * 300) / 300
        if not np.array_equal(inches, raster_inches):
            fig.set_size_inches(raster_inches)
            validate_text(fig, plot)
        fig.savefig(stage / f"{stem}.png", dpi=300)
        for file in stage.iterdir():
            destination = dest / "png" if file.suffix == ".png" else dest
            file.replace(destination / file.name)
    print(f"{stem}: {labels} labels checked; PDF, SVG and 300-DPI PNG written.")


def generate_workflows(data_csv: Path | None = None, out_dir: Path | None = None):
    groups = read_scores(data_csv=data_csv)
    with mpl.rc_context(STYLE):
        for suffix, include_tcell in [("", True), ("_notcell", False)]:
            fig, g = canvas(7.2 * 72, 5.75 * 72)
            panel_a(g, include_tcell)
            ax, sd = panel_b(fig, g, groups)
            export(fig, "fig1_workflow" + suffix, ax, out_dir=out_dir)
            print(f"36 CSV ordinates verified; pooled replicate SD = {sd:.12f}.")


def generate_graphical_abstracts(out_dir: Path | None = None):
    with mpl.rc_context(STYLE):
        for suffix, include_tcell in [("", True), ("_notcell", False)]:
            export(graphical_abstract(include_tcell), "graphical_abstract" + suffix, out_dir=out_dir)


if __name__ == "__main__":
    generate_workflows()
    generate_graphical_abstracts()
