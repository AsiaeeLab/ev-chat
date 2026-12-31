#!/usr/bin/env python3
"""JEV v7 plates. Vector artwork in physical points, rendered to PNG at 300 dpi.

Run after 07_jev_figs1to5_analyses.py. Requires ReportLab, PyMuPDF and Lato
(set EV_LATO_DIR if the font family isn't under /usr/share/fonts/truetype/lato).
No manuscript input, legacy writer or online resource is used.
"""

import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from pathlib import Path
import shutil
import sys
import json

import fitz
import numpy as np
import pandas as pd
from scipy import stats
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures/wave1"
MIRROR = ROOT.parent / "figures/wave1"
W = 534
DARK = "#172D42"
NAVY, ORANGE, SKY, TEAL = "#1D4E89", "#C85A17", "#3B82B6", "#0F766E"
SLATE, PURPLE, BRICK, GOLD = "#334155", "#6B46C1", "#B83232", "#B7791F"
COOL, RIM, LINE, WHITE = "#475569", "#8292A3", "#D9E1EA", "#FFFFFF"
PALE = "#F1F5F9"
OLIVE = "#6B7A1E"
FONT = Path(os.getenv("EV_LATO_DIR", "/usr/share/fonts/truetype/lato"))
for wt in ["Regular", "Semibold", "Bold", "Heavy", "Italic", "BoldItalic"]:
    fm.registerFont(TTFont(wt, str(FONT / f"Lato-{wt}.ttf")))

ORDER = [
    "Endothelial cells",
    "Epithelial cells",
    "Fibroblast, stromal and muscle",
    "Neural and glial cells",
    "Myeloid cells",
    "B and plasma cells",
    "T and NK cells",
    "Other",
]
LABELS = [
    "Endothelial cells (39)",
    "Epithelial cells (131)",
    "Fibroblast, stromal and muscle (65)",
    "Neural and glial (86)",
    "Myeloid cells (62)",
    "B and plasma (32)",
    "T and NK cells (77)",
    "Other (164)",
]
LINES = ["253J", "J82", "RT112", "SW780", "T24", "UMUC3"]
ARMS = ["EV", "cell"]
COLORS = [NAVY, SKY, TEAL]
COMPS = ["Bladder–CRC", "Bladder–AML", "CRC–AML"]
COVER = ["Full", "Pairwise shared", "3-way shared"]
META = json.loads((RES / "wave1_verified_summary.json").read_text())


def read(name):
    return pd.read_csv(RES / (name + ".csv"))


def data(name):
    return read("jev_v7_" + name)


def fmt(x, n=1):
    return f"{x:+.{n}f}".replace("-", "−")


def num(x):
    return f"{x:g}".replace("-", "−")


def direction(x):
    return NAVY if x > 0 else ORANGE


# The spectra, interlocking molecular domains and atlas cells adapt the
# original 4 December vector artwork. Coordinates increase down the page.
def mix(color, target, amount):
    a = bytes.fromhex(color[1:])
    b = bytes.fromhex(target[1:])
    return "#" + bytes(round((1 - amount) * u + amount * v) for u, v in zip(a, b)).hex()


def path(c, pts, fill=None, stroke=None, lw=0.65):
    p = c.beginPath()
    for cmd, *coords in pts:
        {"M": p.moveTo, "L": p.lineTo, "C": p.curveTo, "Z": p.close}[cmd](*coords)
    if fill:
        c.setFillColor(HexColor(fill))
    if stroke:
        c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(lw)
    c.drawPath(p, stroke=bool(stroke), fill=bool(fill))


def line(c, x, y, X, Y, color=LINE, lw=0.55):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(lw)
    c.line(x, y, X, Y)


def circle(c, x, y, r, fill, stroke=None, lw=0.5):
    if fill:
        c.setFillColor(HexColor(fill))
    if stroke:
        c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(lw)
    c.circle(x, y, r, stroke=bool(stroke), fill=bool(fill))


def ellipse(c, x, y, rx, ry, fill, stroke=None, lw=0.6):
    if fill:
        c.setFillColor(HexColor(fill))
    if stroke:
        c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(lw)
    c.ellipse(x - rx, y - ry, x + rx, y + ry, stroke=bool(stroke), fill=bool(fill))


def pill(c, x, y, w, h, fill, stroke, lw):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(stroke))
    c.setLineWidth(lw)
    c.roundRect(x, y, w, h, h / 2, fill=1, stroke=1)


def width(s, f, z):
    return fm.stringWidth(s, f, z)


def txt(c, x, y, s, z=8.5, f="Regular", col=DARK, align="left"):
    assert z >= 8.3
    w = width(s, f, z)
    if align == "center":
        x -= w / 2
    if align == "right":
        x -= w
    c.saveState()
    c.translate(x, y)
    c.scale(1, -1)
    c.setFillColor(HexColor(col))
    c.setFont(f, z)
    c.drawString(0, 0, s)
    c.restoreState()
    return x + w


def rich(c, x, y, runs, align="left"):
    w = sum(width(s, f, z) for s, f, z, color, dy in runs)
    if align == "center":
        x -= w / 2
    for s, f, z, color, dy in runs:
        x = txt(c, x, y + dy, s, z, f, color)


def arrow(c, x1, y1, x2, y2, col=SLATE, lw=0.88, head=3.0):
    dx = x2 - x1
    dy = y2 - y1
    mag = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / mag, dy / mag
    bx, by = x2 - head * ux, y2 - head * uy
    half = head * 0.55
    line(c, x1, y1, bx + ux * 0.55, by + uy * 0.55, col, lw)
    path(
        c,
        [
            ("M", x2, y2),
            ("L", bx - uy * half, by + ux * half),
            ("L", bx + uy * half, by - ux * half),
            ("Z",),
        ],
        col,
    )


def spectrum(c, x, y, heights, color):
    w = 66.0
    line(c, x, y, x + w, y, mix(color, WHITE, 0.68), 0.48)
    for i, h in enumerate(heights):
        off = 2 + i * (w - 4) / (len(heights) - 1)
        line(c, x + off, y, x + off, y - h, color, 0.75)


def membrane(c, tip, radius):
    # Concentric arcs keep the bilayer thickness constant around the convex rim.
    cx = tip - radius
    for r, fill in [(radius, "#DFE7EB"), (radius - 3.3, "#F2F5F6")]:
        angle = np.degrees(np.arcsin(22 / r))
        arc = (cx - r, -r, cx + r, r, -angle, 2 * angle)
        p = c.beginPath()
        p.moveTo(-56, -22)
        p.arcTo(*arc)
        p.lineTo(-56, 22)
        p.close()
        c.setFillColor(HexColor(fill))
        c.drawPath(p, stroke=0, fill=1)
        c.setStrokeColor(HexColor(RIM))
        c.setLineWidth(0.68)
        c.arc(*arc)
    for y in (-19, -14, -9, -5, 5, 9, 14, 19):
        dx = np.sqrt(radius**2 - y**2)
        frac = (radius - 3.3) / radius
        line(c, cx + dx * frac, y * frac, cx + dx, y, "#ADBDC7", 0.41)


def molecule(c, x, y, flip):
    c.saveState()
    c.translate(x, y)
    # The smaller EV always bulges rightward. Only the binding partners swap.
    membrane(c, -37, 26.7)
    c.saveState()
    c.scale(-1, 1)
    membrane(c, -40.4, 35.5)
    c.restoreState()
    if flip:
        c.scale(-1, 1)
    ligand = [
        ("M", -50, 1.4),
        ("C", -48, 1.3, -46.5, -0.6, -44.4, -0.6),
        ("L", -35, -0.6),
        ("C", -32, -0.6, -30.7, -1.95, -27.4, -1.95),
        ("L", -14.4, -1.95),
        ("C", -11, -1.95, -9.3, -4.1, -6.5, -5.6),
        ("C", -4.8, -6.55, -3.1, -6.65, -1.3, -6.5),
        ("C", 3.2, -6.35, 7, -4.2, 7, 0),
        ("C", 7, 4.2, 3.2, 6.35, -1.3, 6.5),
        ("C", -3.2, 6.65, -4.9, 6.55, -6.5, 5.6),
        ("C", -9.3, 4.1, -11, 1.95, -14.4, 1.95),
        ("L", -27.3, 1.95),
        ("C", -30.4, 1.95, -32, 2.85, -35, 2.85),
        ("L", -43.3, 2.85),
        ("C", -46, 2.85, -47.4, 4.1, -49.4, 4.6),
        ("C", -51.3, 5.0, -52.2, 2.2, -50, 1.4),
        ("Z",),
    ]
    receptor = [
        ("M", -3.0, -10.0),
        ("C", 2.0, -11.4, 10.7, -9.3, 14.4, -5.4),
        ("C", 16.7, -3.1, 17.2, -2.0, 21.8, -2.0),
        ("L", 34.6, -2.0),
        ("C", 38.0, -2.0, 39.6, -3.1, 43.2, -3.1),
        ("L", 46.3, -3.1),
        ("C", 48, -3.1, 49.0, -4.5, 50.1, -5.4),
        ("C", 51.9, -6.6, 53.7, -4.3, 52.2, -3.0),
        ("C", 50.0, -0.8, 48.5, 0.65, 46.2, 0.65),
        ("L", 43.6, 0.65),
        ("C", 39.8, 0.65, 38.3, 2.0, 34.8, 2.0),
        ("L", 21.8, 2.0),
        ("C", 17.2, 2.0, 16.7, 3.1, 14.4, 5.4),
        ("C", 10.7, 9.3, 2.0, 11.4, -3, 10),
        ("C", -5.3, 9.3, -4.7, 6.6, -2.95, 6.55),
        ("L", -1.3, 6.5),
        ("C", 3.2, 6.35, 7, 4.2, 7, 0),
        ("C", 7, -4.2, 3.2, -6.35, -1.3, -6.5),
        ("L", -2.95, -6.55),
        ("C", -4.7, -6.6, -5.3, -9.3, -3, -10),
        ("Z",),
    ]
    # These two filled domains share the entire curved binding interface.
    path(c, ligand, mix(PURPLE, WHITE, 0.18), mix(PURPLE, "#392661", 0.33), 0.85)
    path(c, receptor, mix(TEAL, WHITE, 0.19), mix(TEAL, "#183F45", 0.40), 0.85)
    c.restoreState()


def cell_icon(c, x, y, kind, col):
    c.saveState()
    c.translate(x, y)
    bg = mix(col, WHITE, 0.9)
    nuclear = mix(col, WHITE, 0.51)
    rim = mix(col, DARK, 0.18)
    if kind == "mac":
        shape = [
            ("M", -10, -2),
            ("C", -9.5, -4, -11.5, -6.5, -8.5, -7.1),
            ("C", -6.7, -7.7, -5.7, -6.8, -4.2, -8.4),
            ("C", -1.9, -11.2, 0.3, -8.2, 2.6, -8.6),
            ("C", 5.4, -10.5, 6.4, -7.3, 7.1, -6.2),
            ("C", 8.1, -4.8, 10.8, -4.8, 10.4, -2.1),
            ("C", 10.0, -0.2, 8.8, 0.6, 10.0, 2.3),
            ("C", 11.3, 5.2, 8.0, 5.9, 6.4, 6.6),
            ("C", 4.4, 7.5, 4.4, 9.6, 1.6, 9.1),
            ("C", -0.8, 8.6, -1.4, 7.9, -3.9, 8.4),
            ("C", -6.5, 9.4, -7.6, 7.4, -7.5, 5.9),
            ("C", -7.8, 3.8, -10.6, 4.2, -10.8, 1.9),
            ("C", -11.3, -0.1, -10.4, -0.3, -10, -2),
            ("Z",),
        ]
        path(c, shape, bg, rim, 1.0)
        path(
            c,
            [
                ("M", -5.9, 0.8),
                ("C", -6.2, -2.5, -4.2, -4.9, -1.3, -5.0),
                ("C", 1.6, -5.4, 4.6, -4.0, 4.4, -2.1),
                ("C", 4.1, 0.3, 1.3, -0.7, 0.0, 0.6),
                ("C", -1.2, 1.8, -0.9, 4.4, -3.4, 4.5),
                ("C", -5.1, 4.6, -6.1, 2.5, -5.9, 0.8),
                ("Z",),
            ],
            nuclear,
            rim,
            0.5,
        )
        for dx, dy, rr in [(4.1, 3.1, 1.0), (1.6, 5, 0.65), (6.3, 0.8, 0.63)]:
            circle(c, dx, dy, rr, None, rim, 0.45)
    if kind == "dc":
        shape = [
            ("M", -2.7, -4.1),
            ("C", -4.0, -6.6, -3.9, -10.8, -5.6, -12.4),
            ("C", -3.1, -11.1, -2.0, -7.9, -0.3, -6.5),
            ("C", 1.7, -6.1, 3.0, -10.8, 5.4, -11.6),
            ("C", 4.2, -9.3, 4.2, -6.0, 3.6, -4.2),
            ("C", 5.6, -4.8, 9.6, -6.4, 12, -6.0),
            ("C", 9.5, -5.1, 6.4, -2.4, 5.3, -0.5),
            ("C", 6.8, 0.7, 9.7, 1.8, 11.9, 3.5),
            ("C", 8.3, 2.8, 6.6, 2.3, 4.6, 2.1),
            ("C", 5.0, 5.2, 6.7, 8.9, 8.5, 10.3),
            ("C", 4.3, 9.2, 1.8, 5.6, 1.1, 5.1),
            ("C", -0.3, 6.1, -1.1, 10.4, -3.7, 12.0),
            ("C", -3.0, 8.7, -3.5, 5.9, -3.3, 3.9),
            ("C", -5.8, 4.8, -8.1, 7.5, -10.6, 7.8),
            ("C", -9.6, 5.7, -6.3, 2.4, -5.7, 0.9),
            ("C", -7.0, -0.8, -10.5, -1.3, -12.1, -3.4),
            ("C", -8.2, -3.1, -4.8, -2.9, -2.7, -4.1),
            ("Z",),
        ]
        path(c, shape, bg, rim, 0.85)
        ellipse(c, -0.3, 0.0, 2.25, 3.3, nuclear, rim, 0.55)
    if kind == "tnk":
        ellipse(c, 0, 0, 9, 8.7, bg, rim, 1.0)
        path(
            c,
            [
                ("M", -5.8, -1.5),
                ("C", -5.4, -6.7, 2.6, -7.6, 5, -3.5),
                ("C", 6.3, -0.8, 3.2, 0.4, 3.8, 2.9),
                ("C", 4.3, 5.6, 1.8, 6.3, -1.3, 5.6),
                ("C", -5.2, 4.6, -6.3, 1.6, -5.8, -1.5),
                ("Z",),
            ],
            nuclear,
            rim,
            0.6,
        )
        circle(c, 5.3, 0.7, 0.68, rim)
    if kind == "endo":
        path(
            c,
            [
                ("M", -14.3, 4.5),
                ("C", -11.5, 1.7, -9.0, 2.1, -5.6, -2.4),
                ("C", -2.9, -6.0, 0.4, -6.2, 4.2, -5.0),
                ("C", 7.0, -4.0, 10.0, -5.4, 14.3, -6.4),
                ("C", 11.0, -3.4, 8.8, -2.6, 5.4, 1.5),
                ("C", 2.9, 4.6, -0.5, 5.5, -4.3, 4.4),
                ("C", -7.0, 3.9, -11.0, 4.7, -14.3, 4.5),
                ("Z",),
            ],
            bg,
            rim,
            0.95,
        )
        c.saveState()
        c.rotate(-19)
        ellipse(c, 0.05, -0.3, 4.3, 1.9, nuclear, rim, 0.55)
        c.restoreState()
    c.restoreState()


def rect(c, x, y, w, h, fill, stroke=None, r=0, lw=0.55):
    c.setFillColor(HexColor(fill))
    if stroke:
        c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(lw)
    c.roundRect(x, y, w, h, r, stroke=bool(stroke), fill=1)


def dash(c, x, y, X, Y, col=RIM, lw=0.7, pattern=(2, 2)):
    c.saveState()
    c.setDash(*pattern)
    line(c, x, y, X, Y, col, lw)
    c.restoreState()


def mid(c, x, y, s, z=8.5, f="Regular", col=DARK):
    return txt(c, x, y, s, z, f, col, "center")


def end(c, x, y, s, z=8.5, f="Regular", col=DARK):
    return txt(c, x, y, s, z, f, col, "right")


def rotate(c, x, y, s, angle=-90, z=8.5, f="Regular", col=DARK):
    c.saveState()
    c.translate(x, y)
    c.rotate(angle)
    mid(c, 0, 0, s, z, f, col)
    c.restoreState()


def tag(c, x, y, letter, title=""):
    txt(c, x, y, letter + ".", 11, "Heavy", DARK)
    txt(c, x + 16, y - 0.25, title, 9.8, "Heavy")


def marker(c, x, y, col, r=2, style="o", edge=None):
    if style == "o":
        circle(c, x, y, r, col, edge, 0.55)
    elif style == "s":
        rect(c, x - r, y - r, 2 * r, 2 * r, col, edge)
    elif style in ("d", "wide_diamond"):
        ry = r * (1.22 if style == "d" else 0.73)
        path(
            c,
            [
                ("M", x - r, y),
                ("L", x, y - ry),
                ("L", x + r, y),
                ("L", x, y + ry),
                ("Z",),
            ],
            col,
            edge,
            0.55,
        )
    elif style == "^":
        path(
            c,
            [
                ("M", x - r, y + r * 0.8),
                ("L", x, y - r * 1.2),
                ("L", x + r, y + r * 0.8),
                ("Z",),
            ],
            col,
            edge,
            0.55,
        )


def key(c, x, y, s, col, style="o", bold=False):
    marker(c, x + 2.6, y - 3, col, 2.25, style)
    return txt(c, x + 9, y, s, 8.4, "Bold" if bold else "Regular", DARK)


def badge(c, x, y, s, col=SLATE):
    w = width(s, "Bold", 8.4) + 11
    rect(c, x, y - 9.6, w, 13, mix(col, WHITE, 0.91), r=3)
    txt(c, x + 5.5, y, s, 8.4, "Bold", col)
    return x + w


class Plot:
    def __init__(
        self,
        c,
        x,
        y,
        w,
        h,
        xlim,
        ylim,
        xt=(),
        yt=(),
        xlabel="",
        ylabel="",
        grid="y",
        zero=False,
    ):
        self.c = c
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.X = lambda v: x + w * (v - xlim[0]) / (xlim[1] - xlim[0])
        self.Y = lambda v: y + h * (ylim[1] - v) / (ylim[1] - ylim[0])
        for v in xt:
            xx = self.X(v)
            if "x" in grid:
                line(c, xx, y, xx, y + h, LINE, 0.4)
            line(c, xx, y + h, xx, y + h + 2, RIM)
            mid(c, xx, y + h + 11, num(v), 8.4, "Regular", COOL)
        for v in yt:
            yy = self.Y(v)
            if "y" in grid:
                line(c, x, yy, x + w, yy, LINE, 0.4)
            line(c, x - 2, yy, x, yy, RIM)
            end(c, x - 4, yy + 2.9, num(v), 8.4, "Regular", COOL)
        if zero:
            line(c, self.X(0), y, self.X(0), y + h, RIM, 0.7)
            line(c, x, self.Y(0), x + w, self.Y(0), RIM, 0.7)
        line(c, x, y, x, y + h, RIM)
        line(c, x, y + h, x + w, y + h, RIM)
        if xlabel:
            mid(c, x + w / 2, y + h + 22.5, xlabel, 8.7, "Semibold")
        if ylabel:
            rotate(c, x - 21, y + h / 2, ylabel, -90, 8.7, "Semibold")

    def dots(self, a, b, col=RIM, r=1.4, style="o", alpha=0.66):
        self.c.saveState()
        self.c.setFillColor(HexColor(col))
        self.c.setFillAlpha(alpha)
        for x, y in zip(a, b):
            if style == "o":
                self.c.circle(self.X(x), self.Y(y), r, stroke=0, fill=1)
            else:
                marker(
                    self.c, self.X(x), self.Y(y), mix(col, WHITE, 1 - alpha), r, style
                )
        self.c.restoreState()

    def segment(self, x, y, X, Y, col, lw=0.7):
        line(self.c, self.X(x), self.Y(y), self.X(X), self.Y(Y), col, lw)


def output(name, height, draw):
    OUT.mkdir(parents=True, exist_ok=True)
    MIRROR.mkdir(parents=True, exist_ok=True)
    pdf = OUT / (name + ".pdf")
    c = Canvas(str(pdf), pagesize=(W, height), invariant=1, pageCompression=1)
    c.setTitle("EVChat · " + name.replace("_", " "))
    c.translate(0, height)
    c.scale(1, -1)
    c.setLineJoin(1)
    c.setLineCap(1)
    draw(c)
    c.showPage()
    c.save()
    with fitz.open(pdf) as doc:
        page = doc[0]
        assert not page.get_images()
        spans = [
            s
            for b in page.get_text("dict")["blocks"]
            for l in b["lines"]
            for s in l["spans"]
        ]
        minimum = min(s["size"] for s in spans) * 6.175 * 72 / W
        assert minimum >= 6.8, minimum
        page.get_pixmap(dpi=300).save(str(pdf.with_suffix(".png")))
        print(name, round(minimum, 3), "pt minimum at 6.175 inches")
    for ext in [".pdf", ".png"]:
        f = pdf.with_suffix(ext)
        shutil.copyfile(f, MIRROR / f.name)


def workflow(c):
    tag(c, 3, 14, "A")
    for x, right, hue, title in [
        (20, 132, NAVY, "1. Input Proteomes & QC"),
        (150, 262, TEAL, "2. CellChatDB Pairing"),
        (281, 395, SKY, "3. Single-Cell Atlases"),
        (414, 530, PURPLE, "4. EVChat Scoring"),
    ]:
        txt(c, x, 14, title, 9.35, "Heavy")
        line(c, x, 21, right, 21, LINE, 0.7)
        line(c, x, 21, x + 17, 21, hue, 1.6)
    for x in (135, 266, 399):
        arrow(c, x, 11, x + 10, 11)
    txt(c, 6, 36, "Mass-spec abundances", 8.9, "Bold")
    txt(c, 6, 47, "(intensities / counts)", 8.5, "Regular", COOL)
    txt(c, 6, 63, "EV", 8.6, "Bold", NAVY)
    txt(c, 6, 80, "Whole cell", 8.6, "Bold", ORANGE)
    spectrum(
        c,
        56,
        64,
        [2, 4, 1, 2.5, 5, 2, 8, 13, 4, 2, 7, 3, 1, 5, 11, 4, 2, 6, 1.5, 3, 2, 4],
        NAVY,
    )
    spectrum(
        c,
        56,
        81,
        [
            3.5,
            2,
            7,
            3,
            5,
            3.5,
            12.5,
            6,
            3,
            1.8,
            9.5,
            7.2,
            2,
            3.4,
            5,
            10,
            3.6,
            6.4,
            3.9,
            2,
            5.2,
            2.5,
        ],
        ORANGE,
    )
    arrow(c, 66, 85, 66, 94)
    mid(c, 66, 104, "Within-sample percentile ranks", 8.55, "Bold")
    txt(c, 8, 120, "0")
    end(c, 124, 120, "1")
    for j in range(14):
        rect(c, 18 + j * 6.94, 114, 6.3, 5, mix(NAVY, WHITE, 0.86 - 0.86 * j / 13))
    txt(c, 6, 141, "Proteome QC", 9, "Heavy")
    for j, s in enumerate(["Optional bovine screen (642)", "", "Membrane topology"]):
        y = 149 + 23 * j
        pill(c, 5, y, 124, 18, "#EFF5FA", "#D4E1ED", 0.5)
        if s:
            mid(c, 67, y + 12, s, 8.5, "Semibold")
        else:
            rich(
                c,
                67,
                y + 12,
                [
                    ("Core-EV marker rank (", "Semibold", 8.5, DARK, 0),
                    ("m", "Italic", 9, DARK, 0),
                    ("s", "Italic", 8.3, DARK, 2),
                    (")", "Semibold", 8.5, DARK, 0),
                ],
                "center",
            )
    txt(c, 150, 37, "Curated LR complexes", 9, "Bold")
    txt(c, 150, 49, "Use the limiting subunit", 8.5, "Regular", COOL)
    txt(c, 150, 65, "EV", 8.5, "Bold", NAVY)
    end(c, 262, 65, "Recipient cell", 8.5, "Bold", SLATE)
    for i, (name, a, s, b) in enumerate(
        [("Ligand signaling", "L", "→", "R"), ("Receptor docking", "R", "↔", "L")]
    ):
        molecule(c, 206, 94 + i * 79, i)
        colors = {"L": PURPLE, "R": TEAL}
        rich(
            c,
            206,
            130 + i * 79,
            [
                (name + "   ", "Bold", 8.6, DARK, 0),
                (a, "BoldItalic", 9.3, colors[a], 0),
                ("s", "Italic", 8.3, colors[a], 2),
                (" " + s + " ", "Regular", 9.0, SLATE, 0),
                (b, "BoldItalic", 9.3, colors[b], 0),
                ("h", "Italic", 8.3, colors[b], 2),
            ],
            "center",
        )
    line(c, 151, 140, 261, 140)
    txt(c, 280, 37, "CELLxGENE Census", 9, "Bold")
    txt(c, 280, 49, "Log-transformed expression", 8.5, "Regular", COOL)
    for y, n, a, b in [
        (74, "656", "healthy human", "cell types"),
        (129, "47", "primary LUAD", "TME cell types"),
    ]:
        txt(c, 280, y, n, 17, "Heavy", TEAL)
        txt(c, 316, y - 9, a, 8.5, "Semibold")
        txt(c, 316, y + 1, b, 8.5, "Semibold")
    txt(c, 280, 89, "2,113 tissue-by-cell-type groups", 8.3, "Regular", COOL)
    txt(c, 280, 101, "→ 8 major lineages", 8.5, "Bold", TEAL)
    for x, y, k, label, col in [
        (305, 151, "mac", "Macrophage", NAVY),
        (370, 151, "dc", "Dendritic cell", TEAL),
        (305, 192, "tnk", "T/NK", PURPLE),
        (370, 192, "endo", "Endothelium", SKY),
    ]:
        cell_icon(c, x, y, k, col)
        mid(c, x, y + 20, label, 8.4)
    txt(c, 414, 37, "Two-way standardization", 9, "Bold")
    txt(c, 414, 52, "Sender across samples", 8.5, "Regular", COOL)
    txt(c, 414, 64, "Recipient across groups", 8.5, "Regular", COOL)
    arrow(c, 420, 72, 420, 82)
    for j, (s, label) in enumerate(
        [
            ("Z", "LR compatibility"),
            ("A", "Raw LR availability"),
            ("S", "Log-specificity"),
        ]
    ):
        y = 98 + j * 26
        mid(c, 420, y + 1, s, 14, "BoldItalic", PURPLE)
        txt(c, 434, y, label, 8.8, "Semibold")
        if j < 2:
            line(c, 414, y + 10, 528, y + 10)
    arrow(c, 420, 160, 420, 172)
    txt(c, 414, 188, "Contrasts", 9, "Bold")
    rich(
        c,
        414,
        208,
        [
            ("Δ,  ΔZ,  ", "Bold", 12, PURPLE, 0),
            ("d", "BoldItalic", 12, PURPLE, 0),
            ("z", "Italic", 8.5, PURPLE, 2),
        ],
    )
    line(c, 4, 225, 530, 225, RIM, 0.6)
    tag(c, 3, 244, "B")
    for i, (title, sub, out, detail, hue) in enumerate(
        [
            (
                "EV vs. Parent Cell",
                "Paired sender arms",
                "Δ",
                "Lineage shifts and q",
                NAVY,
            ),
            (
                "EV vs. Reference Atlas",
                "Frozen reference calibration",
                "Z",
                "Cross-study rank",
                TEAL,
            ),
            (
                "EV vs. EV State Contrast",
                "Disease, tissue, or activation",
                "ΔZ",
                "Core-EV adjusted",
                PURPLE,
            ),
        ]
    ):
        x = 19 + 119 * i
        cx = x + 57
        rect(c, x, 233, 114, 101, mix(hue, WHITE, 0.962), mix(hue, WHITE, 0.73), 5)
        mid(c, cx, 246, f"Module {i + 1}", 8.5, "Heavy", hue)
        mid(c, cx, 258, title, 8.65, "Heavy")
        for j in range(3):
            yy = 268 + 6 * j
            if i == 0:
                a = cx - 17 + j * 3
                b = cx + 9 + [6, -3, 11][j]
                line(c, a, yy, b, yy, RIM, 0.8)
                marker(c, a, yy, ORANGE, 1.9, "s")
                circle(c, b, yy, 2.2, NAVY)
            elif i == 1:
                for k, v in enumerate([4, 7, 11, 6, 9]):
                    if j == 0:
                        rect(c, cx - 24 + 3 * k, 281 - v, 2.2, v, NAVY)
                line(c, cx + 7, yy, cx + 24, yy, mix(TEAL, WHITE, 0.23 * j), 2.6)
                if j == 1:
                    arrow(c, cx - 5, yy, cx + 3, yy)
            else:
                for k in [j, (j + 1) % 3]:
                    line(
                        c, cx - 15, yy, cx + 15, 268 + 6 * k, mix(hue, WHITE, 0.46), 0.8
                    )
        if i == 2:
            for j in range(3):
                circle(c, cx - 15, 268 + 6 * j, 2.1, SLATE)
                circle(c, cx + 15, 268 + 6 * j, 2.1, PURPLE)
        mid(c, cx, 295, sub, 8.35)
        arrow(c, cx, 299, cx, 305, hue)
        mid(c, cx, 316, "Output: " + out, 9.3, "Heavy", hue)
        mid(c, cx, 327, detail, 8.4)
    rect(c, 19, 340, 352, 34, "#EAF1F7", r=5)
    mid(c, 195, 353, "Actionable Drill-Down", 9, "Heavy", NAVY)
    mid(
        c,
        195,
        366,
        "EV sender  →  8 major lineages  →  656 cell types  →  ranked LR pairs (% contribution)",
        8.5,
        "Semibold",
    )
    rect(c, 378, 233, 152, 141, "#F4F1FB", "#DCD4F3", 5)
    mid(c, 454, 247, "Scoring Key", 9.8, "Heavy", PURPLE)

    def formula(y, parts):
        rich(
            c,
            454,
            y,
            [
                (
                    s,
                    "Italic" if s.isalpha() and s != "cor" else "Regular",
                    8.3 if small else 11,
                    DARK,
                    2.8 if small else 0,
                )
                for s, small in parts
            ],
            "center",
        )

    formula(
        267,
        [
            ("Z", 0),
            ("sh", 1),
            (" = √(P − 1) cor", 0),
            ("p", 1),
            ("(", 0),
            ("α", 0),
            ("sp", 1),
            (", ", 0),
            ("β", 0),
            ("hp", 1),
            (")", 0),
        ],
    )
    mid(c, 454, 282, "SDs above random LR pairing", 8.45)
    mid(c, 454, 293, "over P pairs", 8.45)
    line(c, 388, 301, 520, 301, "#DCD4F3")
    formula(
        316,
        [
            ("Δ", 0),
            ("j", 1),
            (" = ", 0),
            ("θ", 0),
            ("j", 1),
            (" / ", 0),
            ("τ", 0),
            ("j", 1),
        ],
    )
    for y, var, meaning in [
        (330, "θ", "Mean EV − cell Z shift across lines"),
        (341, "τ", "Pooled replicate SD"),
    ]:
        rich(
            c,
            454,
            y,
            [
                (var, "Italic", 9, DARK, 0),
                ("j", "Italic", 8.3, DARK, 2),
                ("  " + meaning, "Regular", 8.4, DARK, 0),
            ],
            "center",
        )
    mid(c, 454, 356, "A (total breadth) and S", 8.4, "Italic", COOL)
    mid(c, 454, 367, "(log-specificity) in Methods", 8.4, "Italic", COOL)


def volcano(c, cohort, x, y, w, h):
    if cohort == "AML":
        d = (
            read("DataS6_blochl_sec_hematopoietic")
            .query("comparison=='EV_minus_Cell' and score=='Z'")
            .rename(columns={"p_bh": "p_adjusted"})
        )
        lim = 81
        xt = [-75, -50, -25, 0, 25, 50, 75]
    else:
        d = read(cohort + "_exact_z_categories")
        lim = 18 if cohort == "bladder" else 23
        xt = [-15, -10, -5, 0, 5, 10, 15] if lim == 18 else [-20, -10, 0, 10, 20]
    positive = d.scaled_effect > 0
    hit = d.p_adjusted < 0.05
    k = hit.sum()
    xlabel = {"bladder": "Bladder", "AML": "AML", "colorectal": "Colorectal"}[cohort]
    p = Plot(
        c,
        x,
        y,
        w,
        h,
        (-lim, lim),
        (0, 6.35 if cohort != "colorectal" else 4.7),
        xt,
        [0, 2, 4, 6] if cohort != "colorectal" else [0, 1, 2, 3, 4],
        xlabel + " EV shift (Δ, rep. SD)",
        "−log₁₀ p",
    )
    line(c, p.X(0), p.y, p.X(0), p.y + h, LINE)
    p.dots(d.scaled_effect[~hit], -np.log10(d.p_raw[~hit]), "#B9C3CF", 1.45, alpha=0.74)
    if cohort != "colorectal":
        for select, col in [(hit & positive, NAVY), (hit & ~positive, ORANGE)]:
            p.dots(
                d.scaled_effect[select],
                -np.log10(d.p_raw[select]),
                col,
                1.45,
                alpha=0.74,
            )
    cut = p.Y(-np.log10(0.05 * k / len(d)))
    dash(c, x, cut, x + w, cut, SLATE, 0.75, (3, 2))
    if cohort == "bladder":
        zoom = data("fig2B_bladder_zoom_Z").drop_duplicates("tag").set_index("tag")
        for tagname, ox, oy in zip("①②③④", [14, 7, -12, -2], [5, -16, 3, -15]):
            r = zoom.loc[tagname]
            xx = p.X(r.delta)
            yy = p.Y(-np.log10(r.p))
            circle(c, xx, yy, 3.5, None, DARK, 0.9)
            length = np.hypot(ox, oy)
            line(
                c,
                xx + 3.5 * ox / length,
                yy + 3.5 * oy / length,
                xx + ox,
                yy + oy,
                DARK,
                0.6,
            )
            circle(c, xx + ox, yy + oy, 5.8, WHITE)
            mid(c, xx + ox, yy + oy + 3.6, tagname, 10.5, "Bold")
    if cohort != "colorectal":
        key(c, x, y - 6, f"{(hit & ~positive).sum()} cell-higher", ORANGE)
        key(c, x + 70, y - 6, f"{(hit & positive).sum()} EV-higher", NAVY)
        end(c, x + w, y - 6, f"5% BH · {k}/656", 8.45, "Bold")
    else:
        dash(
            c,
            x,
            p.Y(-np.log10(0.05 * 478 / 656)),
            x + w,
            p.Y(-np.log10(0.05 * 478 / 656)),
            PURPLE,
            0.9,
            (4, 2),
        )
        # A white edge separates the four CRC hits from the nearby cutoff.
        for r in d[hit].itertuples():
            marker(
                c,
                p.X(r.scaled_effect),
                p.Y(-np.log10(r.p_raw)),
                direction(r.scaled_effect),
                1.95,
                "o",
                WHITE,
            )


def rowlabel(c, x, y, i):
    col = COOL if i == 7 else DARK
    if i == 2:
        end(c, x, y - 1, "Fibroblast, stromal", 8.35, "Regular", col)
        end(c, x, y + 7.2, "and muscle (65)", 8.35, "Regular", col)
    else:
        end(c, x, y + 2.9, LABELS[i], 8.4, "Regular", col)


def zoom_in(c):
    tab = data("fig2B_bladder_zoom_Z")
    tag(c, 269, 13, "B", "Replicate Z Scores")
    key(c, 371, 13, "EV", NAVY)
    key(c, 398, 13, "Cell", ORANGE, "s")
    txt(c, 436, 13, "↕ 1 rep. SD", 8.4, "Regular", COOL)
    for i, (sym, title) in enumerate(
        zip("①②③④", ["Vasa recta endo.", "Duct epith.", "Helper T", "Effector CD4 T"])
    ):
        d = tab[tab.tag == sym]
        x = 286 + 131 * (i % 2)
        y = 35 + 67 * (i // 2)
        delta = d.delta.iloc[0]
        mid(
            c,
            x + 53,
            y - 6,
            f"{sym} {title} ({fmt(delta)})",
            8.6,
            "Bold",
        )
        p = Plot(c, x, y, 103, 45, (-0.55, 5.55), (-5, 5), [], [-5, 0, 5], grid="y")
        for j, name in enumerate(LINES):
            z = d[d.line == name]
            ev = z.EV_line_mean.iloc[0]
            cell = z.cell_line_mean.iloc[0]
            xx = p.X(j)
            for v, off, arm, col, style in [
                (ev, -3.7, "EV", NAVY, "o"),
                (cell, 3.7, "cell", ORANGE, "s"),
            ]:
                for k, value in zip([-1, 0, 1], z[z.compartment == arm].Z):
                    marker(c, xx + off + 2.25 * k, p.Y(value), col, 1.18, style)
                line(c, xx + off - 3.1, p.Y(v), xx + off + 3.1, p.Y(v), col, 0.88)
            dash(c, xx, p.Y(cell), xx, p.Y(ev), COOL, 0.48, (1, 1))
            sign = np.sign(ev - cell)
            for a in [-1, 1]:
                line(c, xx, p.Y(ev), xx + a * 1.1, p.Y(ev) + sign * 1.8, COOL, 0.5)
            if i >= 2:
                rotate(c, xx + 1, 165, name, -53, 8.3)
        top = p.Y(1 + d.pooled_SD.iloc[0])
        bottom = p.Y(1)
        line(c, x + 108, top, x + 108, bottom, DARK, 0.52)
        for yy in [top, bottom]:
            line(c, x + 106, yy, x + 110, yy, DARK, 0.47)


def consistency(c):
    tag(c, 3, 190, "C", "Agreement Across Bladder Lines")
    d = data("fig2C_line_contrasts")[LINES]
    corr = d.corr(method="spearman").values
    med = np.median(corr[np.triu_indices(6, 1)])
    txt(c, 4, 205, f"Median ρ = {fmt(med, 3)}", 8.6, "Bold")
    a = read("bladder_exact_z_categories")
    x = a.mean_EV_minus_cell.abs()
    y = a.between_line_contrast_SD
    hit = a.p_adjusted < 0.05
    txt(
        c,
        143,
        205,
        f"Median ratio · {(x[hit] / y[hit]).median():.1f}× on BH hits",
        8.4,
        "Bold",
        TEAL,
    )
    side = 14.4
    for i, label in enumerate(LINES):
        cy = 225 + i * side
        end(c, 34, cy + 2.8, label, 8.3)
        mid(c, 42 + i * side, 316, str(i + 1), 8.4, "Regular", COOL)
        for j, r in enumerate(corr[i]):
            xx = 42 + j * side
            rect(
                c,
                xx - side / 2 + 0.35,
                cy - side / 2 + 0.35,
                side - 0.7,
                side - 0.7,
                mix("#E5F2F7", NAVY, (r - 0.48) / 0.52),
            )
            mid(
                c,
                xx,
                cy + 2.75,
                "1" if i == j else f"{r:.2f}"[1:],
                8.3,
                "Semibold",
                WHITE if r > 0.785 else DARK,
            )
    mid(c, 77, 329, "Line in row order", 8.4)
    p = Plot(
        c,
        157,
        216,
        98,
        90,
        (0, 8),
        (0, 4.3),
        [0, 2, 4, 6, 8],
        [0, 1, 2, 3, 4],
        "|Mean EV − cell shift| (Z)",
        "Between-line SD (Z)",
    )
    for ix, col in [(~hit, "#BCC6D0"), (hit, TEAL)]:
        p.dots(x[ix], y[ix], col, 1.15, alpha=0.62)
    p.segment(0, 0, 4.2, 4.2, RIM, 0.7)
    unanimous = (d.gt(0).all(axis=1) | d.lt(0).all(axis=1)).sum()
    mid(
        c,
        130,
        346,
        f"{unanimous}/{len(d)} types ({unanimous / len(d):.0%}) agree in direction in all six lines",
        8.7,
        "Bold",
        SLATE,
    )


def lineage_inference(c):
    tag(c, 269, 190, "D", "Bladder Lineage Shifts")
    txt(c, 270, 205, "6 lines · mean and 95% t interval (df = 5)", 8.5, "Regular", COOL)
    table = (
        data("fig2D_bladder_lineage_inference")
        .query("cohort=='Bladder' and comparison=='zero'")
        .set_index("lineage")
    )
    end(c, 529, 205, f"{(table.q < 0.05).sum()}/{len(table)} at 5% BH", 8.6, "Bold")
    units = data("fig2D_bladder_lineage_line_means").query(
        "cohort=='Bladder' and comparison=='zero'"
    )
    X = lambda v: 359 + 137 * (v + 12) / 24
    for v in [-10, -5, 0, 5, 10]:
        line(c, X(v), 216, X(v), 327, RIM if v == 0 else LINE, 0.7 if v == 0 else 0.42)
        mid(c, X(v), 337, num(v), 8.4, "Regular", COOL)
    end(c, 529, 214, "BH q", 8.4, "Bold", SLATE)
    for i, name in enumerate(ORDER):
        y = 224 + i * 13.9
        row = table.loc[name]
        vals = units[units.lineage == name].line_mean
        rowlabel(c, 354, y, i)
        col = COOL if i == 7 else direction(row["mean"])
        for j, v in enumerate(vals):
            circle(
                c,
                X(v),
                y - 3.4 + (j % 3 - 1) * 1.45,
                1.48,
                mix(col, WHITE, 0.29),
                WHITE,
                0.35,
            )
        line(c, X(row.low), y + 2.4, X(row.high), y + 2.4, col, 1.25)
        for v in [row.low, row.high]:
            line(c, X(v), y + 0.7, X(v), y + 4.1, col, 0.8)
        marker(c, X(row["mean"]), y + 2.4, col, 2.8, "d", WHITE)
        end(
            c,
            529,
            y + 3,
            "<0.001" if row.q < 0.001 else f"{row.q:.3f}",
            8.4,
            "Bold" if row.q < 0.05 and name != "Other" else "Regular",
            col,
        )
    mid(c, 427, 349, "Mean Δ (rep. SD)", 8.7, "Semibold")


def local_groups(c):
    tag(c, 269, 369, "F", "Healthy Urinary Bladder")
    d = data("fig2F_bladder_local_14groups").sort_values(
        "delta", ascending=False, ignore_index=True
    )
    end(c, 529, 369, f"{(d.q < 0.05).sum()}/{len(d)} at 5% BH", 8.5, "Bold")
    labels = {
        "endothelial cell of lymphatic vessel": "Lymphatic endothelium",
        "vascular associated smooth muscle cell": "Vascular smooth muscle",
        "vein endothelial cell": "Venous endothelium",
        "endothelial cell of artery": "Arterial endothelium",
        "smooth muscle cell": "Smooth muscle",
        "intermediate cell of urothelium": "Intermediate urothelium",
        "endothelial cell": "Endothelial cell",
        "basal cell of urothelium": "Basal urothelium",
        "umbrella cell of urothelium": "Umbrella urothelium",
        "fibroblast": "Fibroblast",
        "dendritic cell": "Dendritic cell",
        "macrophage": "Macrophage",
        "monocyte": "Monocyte",
        "T cell": "T cell",
    }
    X = lambda x: 422 + x * 8.1
    for v in [-5, 0, 5, 10]:
        line(c, X(v), 382, X(v), 515, RIM if v == 0 else LINE)
        mid(c, X(v), 526, num(v), 8.4, "Regular", COOL)
    for i, r in d.iterrows():
        y = 387 + i * 9.45
        col = direction(r.delta)
        end(
            c,
            365,
            y + 2.85,
            labels[r.cell_type],
            8.35,
            "Bold" if i in (0, 13) else "Regular",
        )
        line(c, X(0), y, X(r.delta), y, col, 1.55)
        circle(c, X(r.delta), y, 2.15, col if r.q < 0.05 else WHITE, col, 0.85)
        end(c, 529, y + 2.85, fmt(r.delta), 8.35, "Semibold", col)
    txt(c, 271, 526, "Open · q ≥ 0.05", 8.35, "Regular", COOL)
    mid(c, 435, 537, "EV shift (Δ, rep. SD)", 8.5, "Semibold")


def figure2(c):
    tag(c, 3, 13, "A", "Bladder dUC")
    end(c, 257, 13, "6 lines · 36 runs · 455 pairs", 8.6, "Bold", COOL)
    volcano(c, "bladder", 29, 38, 225, 108)
    zoom_in(c)
    consistency(c)
    lineage_inference(c)
    tag(c, 3, 369, "E", "AML SEC · MOLM-14")
    badge(c, 136, 369, "1 line (df = 2) · 62 pairs")
    volcano(c, "AML", 29, 398, 225, 112)
    tnk = cross_data(1)[1].loc[ORDER[6], "y_median_delta"]
    end(c, 252, 414, f"T/NK median Δ = {fmt(tnk)}", 8.4, "Bold", TEAL)
    local_groups(c)


def cross_data(i, matched=False):
    mode = COVER[int(matched)]
    coords = data("fig3_cross_cohort_coords")
    summary = data("fig3_cross_cohort_summary")
    return (
        coords[(coords.comparison == COMPS[i]) & (coords.coverage == mode)].set_index(
            "cell_type"
        ),
        summary[
            (summary.comparison == COMPS[i]) & (summary.coverage == mode)
        ].set_index("lineage"),
    )


def pair_plot(c, i, x, y, w, h, matched=False):
    d, s = cross_data(i, matched)
    r = s.loc["All"]
    ix, iy = [(0, 1), (0, 2), (1, 2)][i]
    names = ["Bladder dUC", "Colorectal dUC", "AML SEC"]
    lims = (
        [(17, 23), (17, 80), (23, 80)]
        if not matched
        else [(18, 35), (18, 70), (32, 65)]
    )
    ax, ay = lims[i]

    def ticks(lim):
        return {
            17: [-15, 0, 15],
            18: [-15, 0, 15],
            23: [-20, 0, 20],
            80: [-75, 0, 75],
            35: [-30, -15, 0, 15, 30],
            70: [-60, -30, 0, 30, 60],
            32: [-30, -15, 0, 15, 30],
            65: [-60, -30, 0, 30, 60],
        }[lim]

    p = Plot(
        c, x, y, w, h, (-ax, ax), (-ay, ay), ticks(ax), ticks(ay), grid="", zero=True
    )
    xlabel = names[ix] + (" (Δ)" if matched else f" ({r.x_pairs}) · Δ")
    ylabel = names[iy] + (" (Δ)" if matched else f" ({r.y_pairs}) · Δ")
    mid(c, x + w / 2, y + h + 23, xlabel, 8.65, "Bold", COLORS[ix])
    rotate(c, x - 22, y + h / 2, ylabel, -90, 8.65, "Bold", COLORS[iy])
    mid(
        c,
        x + w / 2,
        y - 7,
        f"ρ = {fmt(r.delta_rho, 2)}   ·   {r.same_sign_pct:.1f}% same sign",
        8.65,
        "Bold",
    )
    focus = [] if (matched or i == 0) else [(ORDER[6], PURPLE, "d")]
    if i == 2 and not matched:
        focus.append((ORDER[1], OLIVE, "^"))
    bg = d[~d.lineage.isin([t[0] for t in focus])]
    p.dots(
        bg.x_delta,
        bg.y_delta,
        COOL if not focus else "#93A4B5",
        1.45 if matched else 1.25,
        alpha=0.56,
    )
    for name, col, style in focus:
        sub = d[d.lineage == name]
        p.dots(sub.x_delta, sub.y_delta, col, 1.8, style, 0.83)
    if matched:
        return
    annotations = [
        [
            ("fibrocyte", "Fibrocyte", 0.71, 0.91),
            ("enterocyte of epithelium of large intestine", "Enterocyte", 0.19, 0.14),
        ],
        [
            (
                "activated CD4-positive, alpha-beta T cell",
                "Activated CD4 T",
                0.25,
                0.066,
            ),
            (
                "effector CD4-positive, alpha-beta T cell",
                "Effector CD4 T",
                0.137,
                0.841,
            ),
        ],
        [
            (
                "mucus secreting cell of bronchus submucosal gland",
                "Bronchial mucus",
                0.73,
                0.946,
            ),
            ("squamous epithelial cell", "Squamous epith.", 0.76, 0.16),
        ],
    ]
    for name, label, tx, ty in annotations[i]:
        pt = d.loc[name]
        xx = p.X(pt.x_delta)
        yy = p.Y(pt.y_delta)
        cx = x + w * tx
        cy = y + h * ty
        col = DARK

        if label.startswith("Effector"):
            line(c, xx, yy, x + 5, yy + 4, SLATE, 0.6)
            line(c, x + 5, yy + 4, x + 5, cy - 4, SLATE, 0.6)
        elif label.startswith("Squamous"):
            line(c, xx, yy, x + w - 4, yy - 5, SLATE, 0.6)
            line(c, x + w - 4, yy - 5, x + w - 4, cy, SLATE, 0.6)
            line(c, x + w - 4, cy, cx, cy, SLATE, 0.6)
        else:
            line(c, xx, yy, cx, cy, SLATE, 0.58)
        circle(c, xx, yy, 3.3, None, WHITE, 1.7)
        circle(c, xx, yy, 3.3, None, DARK, 0.91)
        marker(c, xx, yy, DARK, 1.35)
        if label.startswith("Effector"):
            mid(c, cx, cy + 3, "Effector", 8.3, "Bold")
            mid(c, cx, cy + 13, "CD4 T", 8.3, "Bold")
            continue
        bw = width(label, "Bold", 8.3) + 4
        rect(c, cx - bw / 2, cy - 5.4, bw, 10.5, WHITE, r=1.8)
        mid(c, cx, cy + 2.7, label, 8.3, "Bold", col)


def coverage(c):
    tag(c, 3, 231, "D", "Sensitivity to LR Coverage")
    a = data("fig3_cross_cohort_summary")
    rho = (
        a[a.lineage == "All"]
        .pivot(index="comparison", columns="coverage", values="delta_rho")
        .loc[COMPS, COVER]
    )
    t = a[a.lineage == ORDER[6]].set_index(["comparison", "coverage"])
    mid(c, 66, 248, "Spearman ρ", 9, "Bold")
    mid(c, 201, 248, "T/NK median Δ (77 types)", 9, "Bold")
    p = Plot(c, 22, 267, 87, 110, (-0.13, 2.1), (0, 1), [], [0, 0.5, 1])
    for i, (short, col, pattern) in enumerate(
        [("B–C", NAVY, None), ("B–A", PURPLE, (2, 2)), ("C–A", TEAL, (5, 2))]
    ):
        vals = rho.iloc[i].values
        c.saveState()
        if pattern:
            c.setDash(*pattern)
        for j in range(2):
            p.segment(j, vals[j], j + 1, vals[j + 1], col, 1.2)
        c.restoreState()
        for j, v in enumerate(vals):
            marker(c, p.X(j), p.Y(v), col, 2.1, "o", WHITE)
        txt(c, p.X(2) + 5, p.Y(vals[-1]) + 2.8, short, 8.5, "Bold", col)
    for j, label in enumerate(["Full", "Shared", "27"]):
        mid(c, p.X(j), 389, label, 8.4)
    for j, (col, style, title) in enumerate(
        zip(COLORS, ["o", "s", "d"], ["Bladder", "CRC", "AML"])
    ):
        key(c, 138 + [0, 49, 84][j], 262, title, col, style)
    X = lambda v: 171 + (v + 10) * 3.42
    for v in [-10, 0, 10]:
        line(c, X(v), 270, X(v), 377, RIM if v == 0 else LINE)
        mid(c, X(v), 389, num(v), 8.4)
    for j, (comp, mode) in enumerate([(0, 0), (0, 1), (1, 1), (2, 1), (0, 2)]):
        y = 278 + j * 22.75
        row = t.loc[COMPS[comp], COVER[mode]]
        vals = [np.nan] * 3
        i, k = [(0, 1), (0, 2), (1, 2)][comp]
        vals[i] = row.x_median_delta
        vals[k] = row.y_median_delta
        if mode != 1:
            vals[2] = t.loc[(COMPS[2], COVER[mode]), "y_median_delta"]
        end(
            c,
            164,
            y + 2.8,
            ["Full", "168", "38", "32", "27"][j],
            8.4,
            "Bold" if j == 3 else "Regular",
        )
        line(c, X(-10), y, X(16), y, "#C9D4E0", 0.65)
        for ix, v in enumerate(vals):
            if np.isfinite(v):
                marker(
                    c,
                    X(v),
                    y + (ix - 0.5) * 6 if j == 1 else y,
                    COLORS[ix],
                    2.5,
                    ["o", "s", "d"][ix],
                    WHITE,
                )
    mid(
        c,
        132,
        407,
        "Pairwise sets · B–C 168, B–A 38, C–A 32   |   Common set 27",
        8.4,
        "Semibold",
        COOL,
    )


def figure3(c):
    for i, (title, x) in enumerate(
        zip(
            ["Bladder and Colorectal", "Bladder and AML", "Colorectal and AML"],
            [3, 182, 361],
        )
    ):
        tag(c, x, 13, "ABC"[i], title)
        pair_plot(c, i, x + 28, 37, 136, 135)
    mid(c, 89, 210, "656 cell types · full LR sets", 8.4, "Semibold", COOL)

    def discordance(i, group):
        row = cross_data(i)[1].loc[ORDER[group]]
        return f"{row.discordant}/{row.n}"

    key(c, 196, 210, "T/NK · " + discordance(1, 6) + " discordant", PURPLE, "d")
    txt(c, 357, 210, "Discordant", 8.35, "Semibold", COOL)
    key(c, 401, 210, "T/NK " + discordance(2, 6), PURPLE, "d")
    key(c, 460, 210, "Epith. " + discordance(2, 1), OLIVE, "^")
    line(c, 4, 218, 530, 218)
    coverage(c)
    tag(c, 271, 231, "E", "Median Shift by Lineage")
    a = cross_data(0)[1].loc[ORDER]
    b = cross_data(2)[1].loc[ORDER]
    vals = np.column_stack([a.x_median_delta, a.y_median_delta, b.y_median_delta])
    for j, name in enumerate(["Bladder", "Colorectal", "AML"]):
        mid(c, 390 + j * 55, 248, name, 8.7, "Bold", COLORS[j])
        mid(c, 390 + j * 55, 259, ["dUC", "dUC", "SEC"][j], 8.35, "Semibold", COLORS[j])
    for i, row in enumerate(vals):
        y = 273 + i * 16.4
        rowlabel(c, 357, y, i)
        for j, v in enumerate(row):
            col = COOL if i == 7 else direction(v)
            factor = 0.085 + 0.83 * abs(v) / 16.2
            rect(c, 364 + j * 55, y - 7.5, 52, 15, mix(WHITE, col, factor), r=1.2)
            mid(
                c,
                390 + j * 55,
                y + 3,
                fmt(v),
                8.8,
                "Bold",
                WHITE if factor > 0.61 else DARK,
            )
    key(c, 301, 407, "Cell-higher", ORANGE, "s")
    key(c, 376, 407, "EV-higher", NAVY, "s")
    end(c, 529, 407, "Δ in rep. SD", 8.4, "Semibold", COOL)


def figureS2(c):
    tag(c, 3, 13, "A", "Colorectal dUC · Heck")
    end(c, 258, 13, "3 lines · 266 pairs", 8.5, "Bold", SKY)
    mid(c, 143, 30, "5% BH · 4/656 cell types", 8.7, "Bold")
    volcano(c, "colorectal", 30, 39, 225, 119)
    for i, (x, y) in enumerate([(5, 194), (5, 207)]):
        dash(c, x, y - 3, x + 19, y - 3, [SLATE, PURPLE][i], 0.9, (3, 2))
        txt(
            c,
            x + 24,
            y,
            [
                "CRC cutoff · 0.05 × 4/656 = 0.000305",
                "Bladder cutoff · 0.05 × 478/656 = 0.0364",
            ][i],
            8.45,
            "Semibold",
            [SLATE, PURPLE][i],
        )
    for i, (x, y) in enumerate([(271, 13), (3, 233), (271, 233)]):
        tag(c, x, y, "BCD"[i], COMPS[i])
        end(c, x + 254, y, str([168, 38, 32][i]) + " shared pairs", 8.7, "Bold", COOL)
        pair_plot(c, i, x + 29, y + 25, 221, 145 if i == 0 else 144, True)
    line(c, 4, 217, 530, 217)


def depth_panel(c):
    d = data("fig4A_bladder_depth_and_overlaps")
    tag(c, 3, 13, "A", "Bladder Detection Depth")
    key(c, 191, 13, "EV", NAVY)
    key(c, 222, 13, "Cell", ORANGE, "s")
    mid(c, 69, 29, "Per run (n = 36)", 8.8, "Bold")
    mid(c, 199, 29, "18-run arm unions", 8.8, "Bold")
    for i, (measure, label, lim, ticks) in enumerate(
        [
            ("pre", "Proteins (k)", 6000, [0, 3, 6]),
            ("ligands", "Retained ligands", 75, [0, 35, 70]),
        ]
    ):
        x = 18 + 69 * i
        mid(c, x + 21, 45, label, 8.45, "Semibold")
        p = Plot(
            c, x, 55, 44, 65, (-0.5, 1.5), (0, lim / 1000 if not i else lim), [], ticks
        )
        means = []
        for j, arm in enumerate(ARMS):
            values = d.loc[d.compartment == arm, measure].values
            col = [NAVY, ORANGE][j]
            means.append(values.mean())
            for k, v in enumerate(values):
                marker(
                    c,
                    p.X(j) + ((k % 6) - 2.5) * 2.3,
                    p.Y(v / (1 if i else 1000)),
                    mix(col, WHITE, 0.27),
                    1.35,
                    "os"[j],
                )
            mean = p.Y(values.mean() / (1 if i else 1000))
            line(c, p.X(j) - 7, mean, p.X(j) + 7, mean, col, 1.6)
            mid(
                c,
                p.X(j) + 3 * (j - 0.5),
                132,
                f"{values.mean():.1f}" if i else f"{values.mean():,.0f}",
                8.3,
                "Bold",
                col,
            )
        mid(c, x + 22, 147, f"{max(means) / min(means):.2f}×", 9, "Heavy")
        y = 72 + i * 59
        mid(c, 199, y - 26, ["Total proteins", "Retained ligands"][i], 8.55, "Semibold")
        for j, col in enumerate([NAVY, ORANGE]):
            c.saveState()
            c.setFillColor(HexColor(col))
            c.setFillAlpha(0.12)
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(0.8)
            c.ellipse(141 + 40 * j, y - 20.5, 217 + 40 * j, y + 20.5, fill=1, stroke=1)
            c.restoreState()
        for j, (keyname, col) in enumerate(
            zip(["EV_only", "shared", "cell_only"], [NAVY, DARK, ORANGE])
        ):
            count = d[f"{measure}_arm_{keyname}"].iloc[0]
            mid(c, 199 + (j - 1) * 37, y + 3, f"{count:,}", 8.7, "Heavy", col)
    mid(c, 70, 162, "Means by arm", 8.4, "Regular", COOL)
    mid(c, 199, 162, "Schematic overlap", 8.4, "Regular", COOL)


def controls_panel(c):
    tag(c, 269, 13, "B", "Coverage and LR Randomization")
    rn = data("fig4B_randomization_summary")
    cuts = rn[rn.metric == "n_significant_BH"].set_index("null")
    th = (
        read("TableS5_downsampling_runs")
        .query("dataset=='bladder' and ligand_set=='all' and score=='Z'")
        .n_sig_BH
    )
    labels = [
        "Unmasked",
        "Standard (642)",
        "All 36 runs",
        "Depth thinning",
        "Within class",
        "Full shuffle",
    ]
    values = (
        [float(x) for x in read("Table1_bladder_summary").Categories_BH5.iloc[:3]]
        + [th.median()]
        + cuts.loc[["within_class", "unrestricted"], "null_median"].tolist()
    )
    ranges = (
        [None] * 3
        + [(th.min(), th.max())]
        + [
            (cuts.loc[k, "null_q025"], cuts.loc[k, "null_q975"])
            for k in ["within_class", "unrestricted"]
        ]
    )
    X = lambda v: 344 + v * 0.174
    for top, bottom, label in [
        (35, 94, "Depth and filter controls"),
        (119, 146, "LR-pairing nulls · 499 draws"),
    ]:
        txt(c, 280, top - 5, label, 8.5, "Bold", SLATE)
        line(c, 272, top, 272, bottom, RIM)
        for yy in [top, bottom]:
            line(c, 272, yy, 276, yy, RIM)
    for i, (name, v, interval) in enumerate(zip(labels, values, ranges)):
        y = [41, 57, 73, 89, 125, 141][i]
        col = TEAL if i == 1 else PURPLE if i == 5 else COOL
        txt(c, 280, y + 2.8, name, 8.4, "Bold" if i in (1, 5) else "Regular", col)
        rect(
            c,
            X(0),
            y - 3.3,
            X(v) - X(0),
            6.6,
            mix(col, WHITE, 0.24 if i not in (1, 5) else 0),
            r=0.7,
        )
        if interval:
            lo, hi = interval
            line(c, X(lo), y, X(hi), y, DARK, 0.68)
            for endpoint in interval:
                line(c, X(endpoint), y - 2.2, X(endpoint), y + 2.2, DARK, 0.7)
        value = num(v)
        if i in (1, 4):
            value += f" ({100 * v / 656:.0f}%)"
        if i == 5:
            value += f" ({100 * v / 656:.1f}%)"
        if interval:
            value += f"  [{lo:.0f}–{hi:.0f}]"
        txt(c, 435, y + 2.8, value, 8.35, "Bold" if i in (1, 5) else "Regular", col)
    mid(
        c,
        399,
        163,
        "BH hits / 656 · thinning range or central 95% of shuffles",
        8.35,
        "Regular",
        COOL,
    )


def filters_panel(c):
    tag(c, 3, 186, "C", "Lineage Shifts by Ligand Filter")
    ab = read("bladder_ECM_ablation").pivot(
        index="lineage", columns="filter", values="median_delta"
    )
    X = lambda v: 96 + 9.22 * (v + 10)
    for j, (name, col) in enumerate(
        zip(["All 455", "Non-ECM 272", "Transmembrane / GPI 144"], [COOL, TEAL, PURPLE])
    ):
        key(c, [4, 53, 129][j], 201, name, col, "osd"[j])
    for v in [-10, -5, 0, 5]:
        line(c, X(v), 210, X(v), 317, RIM if v == 0 else LINE)
        mid(c, X(v), 328, num(v), 8.4)
    for i, name in enumerate(ORDER):
        y = 216 + i * 13.7
        rowlabel(c, 88, y, i)
        line(c, 96, y, 258, y, LINE, 0.37)
        for j, (kind, col) in enumerate(
            zip(["all", "omit ECM class", "membrane"], [COOL, TEAL, PURPLE])
        ):
            marker(
                c, X(ab.loc[name, kind]), y + 3 * (j - 1), col, 2.25, "osd"[j], WHITE
            )
    mid(c, 175, 340, "Median Δ (rep. SD)", 8.6, "Semibold")


def shares_panel(c):
    tag(c, 269, 186, "D", "Maximum Single-Ligand Share")
    s = data("fig4D_ligand_shares_global_local").query("kind=='ligand'")
    g = s.pivot(index="feature", columns="scope", values="max_share_pct").nlargest(
        10, "global"
    )
    X = lambda v: 326 + 6.25 * v
    for j, (scope, col, title) in enumerate(
        [("global", SLATE, "Global · 656 types"), ("local", TEAL, "Local · 14 groups")]
    ):
        med = s.loc[s.scope == scope, "median_target_max_pct"].iloc[0]
        key(c, 270 + 131 * j, 201, title + f" ({med:.1f}%)", col, "os"[j])
        dash(c, X(med), 208, X(med), 314, col, 0.65)
    for i, (gene, row) in enumerate(g.iterrows()):
        y = 213 + 10.7 * i
        end(
            c,
            320,
            y + 2.8,
            "MIF†" if gene == "MIF" else gene,
            8.4,
            "Bold" if gene in ["MIF", "HLA-E"] else "Regular",
        )
        line(c, X(row.local), y, X(row["global"]), y, "#AEBFCB", 0.8)
        for j, (value, col) in enumerate(
            zip([row["global"], row.local], [SLATE, TEAL])
        ):
            marker(c, X(value), y, col, 2.1, "os"[j])
            end(c, 491 + j * 35, y + 2.8, f"{value:.1f}%", 8.35, "Semibold", col)
    line(c, X(0), 316, X(21), 316, RIM)
    for v in [0, 5, 10, 15, 20]:
        mid(c, X(v), 327, str(v), 8.4)
    mid(
        c,
        395,
        340,
        "†MIF detected in 0/18 EV runs   ·   Dashed lines mark medians",
        8.35,
        "Regular",
        COOL,
    )


def drill(c):
    tag(c, 3, 364, "E", "Bladder EVs to Scored Ligand–Receptor Pairs")
    end(c, 530, 364, "Signed terms · runs out of 18 per arm", 8.5, "Semibold", COOL)
    for x, title in [
        (4, "1. EV sender"),
        (74, "2. Lineage (8)"),
        (157, "3. Local target"),
        (252, "4. Ligand → receptor"),
    ]:
        txt(c, x, 382, title, 8.7, "Heavy")
    for x in [57, 138, 234]:
        arrow(c, x, 379, x + 10, 379)
    for x, title in [(395, "Gross %"), (455, "Net %"), (504, "EV / cell")]:
        mid(c, x, 382, title, 8.5, "Heavy")
    d = data("fig4E_bladder_drilldown_pairs")
    rect(c, 4, 418, 53, 74, PALE, r=4)
    for x, y, r in [(23, 436, 7.2), (37, 445, 5.4), (42, 432, 3.6)]:
        circle(c, x, y, r, "#E6F0FD", NAVY, 1)
        circle(c, x, y, r - 1.6, None, SKY, 0.48)
        for angle in np.arange(0, 6, 1.2):
            line(
                c,
                x + np.cos(angle) * r,
                y + np.sin(angle) * r,
                x + np.cos(angle) * (r + 2),
                y + np.sin(angle) * (r + 2),
                NAVY,
                0.85,
            )
    for j, title in enumerate(["Bladder", "EVs", "6 lines"]):
        mid(c, 30, 464 + 10 * j, title, 8.7, "Bold", NAVY)
    line(c, 57, 455, 63, 455, RIM, 0.85)
    line(c, 63, 418, 63, 491, RIM, 0.85)
    means = (
        data("fig2D_bladder_lineage_inference")
        .query("cohort=='Bladder' and comparison=='zero'")
        .set_index("lineage")
    )
    for j, (name, lin, label, local, col) in enumerate(
        [
            (
                "endothelial cell of lymphatic vessel",
                ORDER[0],
                "Endothelial",
                ["Lymphatic", "endothelium"],
                NAVY,
            ),
            ("T cell", ORDER[6], "T and NK", ["Bladder", "T cell"], ORANGE),
        ]
    ):
        sub = d[d.cell_type == name].sort_values("abs_rank")
        y = 418 + 73 * j
        arrow(c, 63, y, 72, y, col)
        for x, w in [(74, 67), (157, 77)]:
            rect(c, x, y - 25, w, 50, mix(col, WHITE, 0.93), r=4)
        mid(c, 107.5, y - 2, label, 8.7, "Bold", col)
        mid(c, 107.5, y + 10, fmt(means.loc[lin, "mean"]) + " SD", 9.1, "Heavy", col)
        arrow(c, 143, y, 154, y, col)
        mid(c, 195.5, y - 13, local[0], 8.5, "Bold", col)
        mid(c, 195.5, y - 3, local[1], 8.5, "Bold", col)
        mid(c, 195.5, y + 8, fmt(sub.delta.iloc[0]) + " SD", 9.1, "Heavy", col)
        mid(
            c,
            195.5,
            y + 19,
            f"net ΔZ = {fmt(sub.delta_Z.iloc[0], 2)}",
            8.4,
            "Semibold",
            col,
        )
        arrow(c, 236, y, 247, y, col)
        zero = 396
        line(c, zero, y - 29, zero, y + 23, RIM)
        for k, row in enumerate(sub.iloc[:5].itertuples()):
            yy = y - 24 + k * 10.6
            txt(
                c,
                252,
                yy + 3,
                row.sender_subunits + " → " + row.receptor_subunits,
                8.4,
                "Semibold",
            )
            x = zero + row.signed_gross_pct * 9.4
            rect(
                c,
                min(x, zero),
                yy - 2.7,
                abs(x - zero),
                5.4,
                direction(row.c_hp),
                r=0.6,
            )
            if x > zero:
                txt(
                    c,
                    x + 2.8,
                    yy + 2.8,
                    fmt(row.signed_gross_pct, 2),
                    8.3,
                    "Bold",
                    NAVY,
                )
            else:
                end(
                    c,
                    x - 2.8,
                    yy + 2.8,
                    fmt(row.signed_gross_pct, 2),
                    8.3,
                    "Bold",
                    ORANGE,
                )
            end(c, 469, yy + 2.8, fmt(row.net_pct, 2), 8.4, "Semibold")
            mid(c, 505, yy + 2.8, f"{row.EV_runs} / {row.cell_runs}", 8.4)
        tail = sub.iloc[5:]
        txt(
            c,
            252,
            y + 33,
            f"Other 450 pairs   {fmt(tail.c_hp.sum(), 2)} Z   ·   {tail.net_pct.sum():.1f}% of net ΔZ",
            8.5,
            "Bold",
            col,
        )
    line(c, 251, 456, 528, 456, LINE, 0.55)


def figure4(c):
    depth_panel(c)
    controls_panel(c)
    line(c, 4, 172, 530, 172)
    filters_panel(c)
    shares_panel(c)
    line(c, 4, 350, 530, 350)
    drill(c)


def catalog(c):
    tag(c, 3, 13, "A", "Bladder Ligand Ranks")
    d = read("TableS6_ligand_ranks").set_index("gene")
    key(c, 5, 28, "Serum catalog (37)", BRICK)
    key(c, 92, 28, "Other (112)", SLATE)
    p = Plot(
        c,
        29,
        48,
        137,
        117,
        (-0.035, 1.035),
        (-0.035, 1.035),
        [0, 0.5, 1],
        [0, 0.5, 1],
        "Mean cell rank",
        "Mean EV rank",
        grid="",
    )
    dash(c, p.X(0), p.Y(0), p.X(1), p.Y(1), RIM)
    for ix, col in [(~d.bovine, SLATE), (d.bovine, BRICK)]:
        p.dots(
            d.mean_rank_cell[ix],
            d.mean_rank_EV[ix],
            col,
            1.9 if col == BRICK else 1.55,
            alpha=0.87 if col == BRICK else 0.55,
        )
    for gene, xx in zip(["VTN", "C3", "FN1", "THBS1"], [32, 57, 88, 122]):
        r = d.loc[gene]
        yy = p.Y(r.mean_rank_EV)
        line(c, xx, 42, p.X(r.mean_rank_cell), yy - 2.4, BRICK, 0.55)
        mid(c, xx, 40, gene, 8.35, "Bold", BRICK)
    flagged = d[d.bovine]
    above = (flagged.mean_rank_EV > flagged.mean_rank_cell).sum()
    high = data("fig5_lourenco_bovine_runs").groupby("compartment").positive_high.mean()
    mid(
        c,
        86,
        204,
        f"{above}/{len(flagged)} EV-higher · {high.EV / high.cell:.1f}× bovine rows",
        8.5,
        "Bold",
        BRICK,
    )


def morales(c):
    tag(c, 179, 13, "B", "Two-Species Assignments")
    d = data("fig5_morales_37ligands")
    s = (
        d.groupby(["line", "status"])
        .size()
        .unstack(fill_value=0)
        .sort_values("both", ascending=False, kind="stable")
    )
    counts = s.sum() / len(d)
    assert 0 < counts.human_only < 0.01
    for x, label, col in [
        (179, f"Both {counts.both:.0%}", GOLD),
        (230, f"Bovine {counts.bovine_only:.0%}", BRICK),
        (289, "Human <1%", SLATE),
    ]:
        rect(c, x, 21.8, 5.5, 5.5, col)
        txt(c, x + 8, 28, label, 8.4, "Bold", col)
    for j, (name, row) in enumerate(s.iterrows()):
        y = 39 + 10.05 * j
        label = "MDA-MB-231" if name == "MDAMB231" else name
        end(
            c,
            234,
            y + 2.8,
            label,
            8.4,
            "Heavy" if name in ["HCT116", "HT29", "MDAMB231"] else "Regular",
        )
        xx = 239
        for which, col in zip(
            ["both", "bovine_only", "human_only"], [GOLD, BRICK, SLATE]
        ):
            w = row[which] * 2.88
            if w:
                rect(c, xx, y - 3.55, w, 7.1, col)
                xx += w
    for k in [0, 10, 20, 30, 37]:
        mid(c, 239 + k * 2.88, 194, str(k), 8.4, "Regular", COOL)
    mid(c, 292, 205, "Serum-catalog ligands", 8.6, "Semibold")


def policy_plot(c):
    tag(c, 359, 13, "C", "Bovine Mask Policies")
    d = data("fig5_bovine_evidence_and_policies")
    # Give each outcome its own zero-based scale, identical across all masks.
    tracks = [
        ("Bladder BH (%)", 100 * d.bladder_BH_hits / 656, 100, NAVY),
        ("Bladder–CRC ρ", d.bladder_heck_scaled_rho, 1, TEAL),
        ("Solid-tumor ΔZ", d.hoshino_core10_adj_delta_Z, 3.5, SLATE),
    ]
    for k, (label, values, upper, hue) in enumerate(tracks):
        top = 28 + 62.5 * k
        txt(c, 360, top, label, 8.9, "Heavy", hue)
        line(c, 417, top + 5, 417, top + 51, LINE)
        for j, (policy, value) in enumerate(zip(d.policy, values)):
            cy = top + 11 + j * 11.9
            end(c, 412, cy + 2.8, policy, 8.4)
            w = 98 * value / upper
            rect(c, 417, cy - 3.05, w, 6.1, hue, r=0.65)
            anchor = f"{value:.1f}%" if k == 0 else fmt(value, 2)
            txt(c, 421 + w, cy + 2.8, anchor, 8.4, "Bold", hue)


def depth_confounders(c):
    tag(c, 3, 232, "D", "Rodrigues Breast EVs")
    r = read("TableS14_core_vesicle_pc1")
    x, y = r.detected_proteins, r.pc1_score
    groups = {"parental": "#64748B", "brain": BRICK, "lung": NAVY, "bone": TEAL}
    means = r.groupby(["tropism_group", "subline"], as_index=False)[
        ["detected_proteins", "pc1_score"]
    ].mean()
    assert set(r.tropism_group) == set(groups) and len(r) == 18
    assert len(means) == r.subline.nunique() == 6
    end(
        c,
        174,
        232,
        f"PC1 · {META['pxd015210_pc1_var_pct']:.0f}% var.",
        8.4,
        "Semibold",
        COOL,
    )
    for xx, (group, col) in zip([7, 55, 94, 132], groups.items()):
        key(c, xx, 247, group.title(), col, "s")
    # A marked break in the empty middle of PC1 separates the nearly coincident
    # centroids. Keep one scale on both sides and plot depth without jitter.
    gap = 1.8
    limit = 3.1 - gap
    p = Plot(
        c,
        31,
        256,
        137,
        145,
        (523, 761),
        (-limit, limit),
        [550, 650, 750],
        xlabel="Detected proteins per run",
    )

    def pc1_y(v):
        assert gap + 0.15 <= abs(v) <= 3.1
        return p.Y(v - np.copysign(gap, v))

    rotate(c, 7.5, p.Y(0), "PC1 score", -90, 8.7, "Semibold")
    rect(c, p.x - 2, p.Y(0) - 5, 4, 10, WHITE)
    for yy in (p.Y(0) - 2, p.Y(0) + 2):
        line(c, p.x - 2.5, yy + 1.4, p.x + 2.5, yy - 1.4, RIM, 0.9)
    for v in [-3, -2.5, -2, 2, 2.5, 3]:
        yy = pc1_y(v)
        line(c, p.x - 2, yy, p.x, yy, RIM)
        line(c, p.x, yy, p.x + p.w, yy, LINE, 0.4)
        end(c, p.x - 4, yy + 2.9, num(v), 8.4, "Regular", COOL)
    radius = 1.42
    runs = np.array([(p.X(xx), pc1_y(yy)) for xx, yy in zip(x, y)])
    for (xx, yy), group in zip(runs, r.tropism_group):
        circle(c, xx, yy, radius, groups[group])
    # Separate touching runs along their common chord without shifting either.
    for a, b in combinations(runs, 2):
        dx, dy = b - a
        dist = np.hypot(dx, dy)
        if 0 < dist < 2 * radius:
            mx, my = (a + b) / 2
            t = np.sqrt(radius**2 - (dist / 2) ** 2) / dist
            line(c, mx - dy * t, my + dx * t, mx + dy * t, my - dx * t, WHITE, 0.45)
    for row in means.itertuples():
        marker(
            c,
            p.X(row.detected_proteins),
            pc1_y(row.pc1_score),
            groups[row.tropism_group],
            2.12,
            "wide_diamond",
            WHITE,
        )
    key(c, 38, pc1_y(2.75) + 3, f"{len(r)} runs", SLATE)
    key(c, 38, pc1_y(2.25) + 3, f"{len(means)} centroids", SLATE, "wide_diamond")
    end(c, 162, 383, f"r = {fmt(x.corr(y), 2)}", 9.1, "Heavy", SLATE)

    tag(c, 184, 232, "E", "Hoshino Cell-Line EVs")
    s = read("hoshino_108_core_depth")
    x, y = s.median_depth, s.core_ev_mean_rank
    end(c, 350, 232, f"{len(s)} profiles", 8.4, "Semibold", COOL)
    p = Plot(
        c,
        212,
        256,
        131,
        145,
        (400, 2520),
        (0.25, 0.95),
        [500, 1500, 2500],
        [0.3, 0.5, 0.7, 0.9],
        "Median detected proteins",
        "Mean core-EV marker rank",
    )
    p.dots(x, y, SLATE, 1.9, alpha=0.65)
    slope, intercept = np.polyfit(x, y, 1)
    p.segment(
        x.min(),
        x.min() * slope + intercept,
        x.max(),
        x.max() * slope + intercept,
        TEAL,
        1.05,
    )
    corr, _ = stats.pearsonr(x, y)
    end(c, 340, 386, f"r = {fmt(corr, 2)}", 9.1, "Heavy", TEAL)


def power(c):
    tag(c, 362, 232, "F", "Brain-Tropism Gene Hits")
    d = read("rodrigues_organotropism_checks").iloc[:4]
    for xx, label, hue in [
        (373, "Unadjusted", BRICK),
        (440, "Core-EV adjusted", SLATE),
    ]:
        rect(c, xx, 241, 6, 6, hue)
        txt(c, xx + 9, 247, label, 8.4, "Bold", hue)
    p = Plot(
        c,
        387,
        256,
        139,
        145,
        (-0.5, 1.5),
        (0, 94),
        [],
        [0, 20, 40, 60, 80],
        "",
        "Genes at 5% BH",
    )
    for j, r in d.iterrows():
        xx = p.X(j // 2) + (-13 if j % 2 == 0 else 13)
        yy = p.Y(r.bh5_discoveries)
        col = [BRICK, SLATE][j % 2]
        if r.bh5_discoveries:
            rect(c, xx - 10, yy, 20, p.Y(0) - yy, col, r=0.65)
        else:
            line(c, xx - 10, yy, xx + 10, yy, col, 1.2)
        mid(c, xx, yy - 5, str(int(r.bh5_discoveries)), 9.3, "Heavy", col)
    mid(c, p.X(0), 415, "18 runs", 8.6, "Semibold")
    mid(c, p.X(1), 415, "6 subline means", 8.6, "Semibold")


def figure5(c):
    # Resize this plate locally, preserving the shared top-left drawing origin.
    height = 431
    c.setPageSize((W, height))
    c.translate(0, PLATES["5"][1] - height)
    catalog(c)
    morales(c)
    policy_plot(c)
    line(c, 4, 215, 530, 215)
    depth_confounders(c)
    power(c)


def figureS1(c):
    tag(c, 3, 14, "A", "Within-Line Replicate Precision")
    tab = data("figS1_replicate_precision_ecdf")
    p = Plot(
        c,
        36,
        50,
        201,
        145,
        (0, 1.3),
        (-0.035, 1.035),
        [0, 0.25, 0.5, 0.75, 1, 1.25],
        [0, 0.25, 0.5, 0.75, 1],
        "Within-line replicate SD (Z)",
    )
    rotate(c, 10, 122, "Cumulative fraction", -90, 8.7, "Semibold")
    for i, (arm, col) in enumerate(
        zip(["EV", "cell", "pooled"], [NAVY, ORANGE, SLATE])
    ):
        x = tab[arm + "_SD"].sort_values().values
        key(
            c,
            15 + 76 * i,
            33,
            ["EV", "Cell", "Pooled"][i] + f" · {np.median(x):.3f}",
            col,
        )
        pts = [("M", p.X(0), p.Y(0))]
        for j, v in enumerate(x):
            pts += [
                ("L", p.X(v), p.Y(j / len(x))),
                ("L", p.X(v), p.Y((j + 1) / len(x))),
            ]
        pts.append(("L", p.X(1.3), p.Y(1)))
        path(c, pts, stroke=col, lw=1.4 if i == 2 else 0.95)
    for sym, (dx, dy) in zip("①②③④", [(26, 3), (28, 0), (-9, -21), (25, -2)]):
        r = tab[tab.tag == sym].iloc[0]
        x = p.X(r.pooled_SD)
        y = p.Y(r.pooled_ecdf)
        line(c, x, y, x + dx, y + dy, DARK, 0.62)
        circle(c, x, y, 2.75, WHITE, DARK, 1)
        circle(c, x + dx, y + dy, 6, WHITE)
        mid(c, x + dx, y + dy + 3.8, sym, 11, "Bold")
    mid(
        c,
        132,
        237,
        "656 cell types · medians shown above · ①–④ as in Fig. 2",
        8.5,
        "Semibold",
        COOL,
    )
    tag(c, 262, 14, "B", "Scoring Rules and Frozen Calibration")
    corr = data("figS1_rank_correlations")
    mid(
        c,
        397,
        29,
        "EV vs. cell rank correlation across six bladder lines",
        8.6,
        "Semibold",
    )
    key(c, 354, 42, "Line", TEAL)
    key(c, 403, 42, "Median", PURPLE, "d")
    X = lambda v: 330 + 82 * (v + 1)
    for value in [-1, -0.5, 0, 0.5, 1]:
        line(c, X(value), 44, X(value), 100, RIM if value == 0 else LINE)
        mid(c, X(value), 111, num(value), 8.4)
    for j, (k, s) in enumerate(
        zip("AZS", ["Availability A", "Compatibility Z", "Specificity S"])
    ):
        y = 52 + 20 * j
        end(c, 324, y + 3, s, 8.4, "Semibold")
        values = corr[k]
        line(c, X(values.min()), y, X(values.max()), y, RIM, 0.65)
        for i, v in enumerate(values):
            circle(c, X(v), y + 1.8 * ((i % 3) - 1), 1.8, TEAL, WHITE, 0.35)
        marker(c, X(values.median()), y, PURPLE, 3.4, "d", WHITE)
        end(c, 529, y + 3, fmt(values.median(), 2), 8.65, "Bold", PURPLE)
    d = data("figS1_portability")
    p = Plot(
        c,
        292,
        132,
        119,
        76,
        (-16, 13),
        (-12, 12),
        [-15, -5, 5, 10],
        [-10, 0, 10],
        "Within-cohort Δ",
        "Frozen Δ",
        grid="",
        zero=True,
    )
    p.dots(d.native, d.frozen, TEAL, 1.32, alpha=0.6)
    for j, s in enumerate(
        [
            "Frozen reference",
            "108 EV profiles",
            f"ρ = {fmt(d.native.corr(d.frozen, method='spearman'), 2)}",
            f"{(100 * ((d.native * d.frozen) > 0).mean()):.1f}% same sign",
        ]
    ):
        txt(
            c,
            427,
            147 + [0, 12, 34, 48][j],
            s,
            8.8,
            "Heavy" if j in [0, 2] else "Regular",
            TEAL if j == 2 else DARK,
        )


def figureS3(c):
    tag(c, 3, 14, "A", "Upstream Bovine Evidence")
    key(c, 8, 31, "EV preparation", NAVY)
    key(c, 92, 31, "Whole cell", ORANGE, "s")
    for i, (title, subtitle, lines, measure, lim, ticks) in enumerate(
        [
            (
                "Lourenço · bladder",
                "Positive and High Bos taurus rows / run",
                LINES,
                "positive_high",
                110,
                [0, 25, 50, 75, 100],
            ),
            (
                "Heck · colorectal",
                "High cattle-only sequences / run",
                ["HCT116", "HT29", "SW620"],
                "run_high_cattle_only",
                480,
                [0, 100, 200, 300, 400],
            ),
        ]
    ):
        y = [50, 206][i]
        d = data(
            "figS3_heck_bovine_peptides" if i else "fig5_lourenco_bovine_runs"
        ).rename(columns={"compartment": "arm"})
        txt(c, 5, y, title, 9.25, "Heavy")
        txt(c, 5, y + 12, subtitle, 8.5, "Semibold", COOL)
        X = lambda v: 47 + v / lim * 145
        bottom = y + 20 + len(lines) * 15
        for v in ticks:
            line(c, X(v), y + 20, X(v), bottom, LINE)
            mid(c, X(v), bottom + 11, num(v), 8.4, "Regular", COOL)
        for j, label in enumerate(lines):
            yy = y + 27 + j * 15
            end(c, 41, yy + 2.85, label, 8.35, "Semibold")
            group = d[d.line == label]
            means = group.groupby("arm")[measure].mean()
            line(c, X(means.cell), yy, X(means.EV), yy, "#B5C5D2", 0.85)
            for k, arm in enumerate(ARMS):
                v = group.loc[group.arm == arm, measure]
                for a, val in zip([-1, 0, 1], v):
                    marker(
                        c, X(val), yy + a * 3.7, [NAVY, ORANGE][k], 1.95, "os"[k], WHITE
                    )
        line(c, 47, bottom, 192, bottom, RIM)
        if i == 0:
            avg = d.groupby("arm").positive_high.mean()
            caption = f"{d.master_rows.iloc[0]} master rows · {avg.EV:.1f} EV vs. {avg.cell:.1f} cell per run"
        else:
            total = d.groupby("arm").arm_cattle_only.first()
            caption = f"Distinct per arm · {total.EV} EV vs. {total.cell} cell"
        mid(c, 101, bottom + 25, caption, 8.4, "Bold", SLATE)
    unflagged = d.groupby("arm").arm_unflagged_cattle_only.first().sum()
    shared = d.loc[d.arm == "EV", "arm_unflagged_shared"].iloc[0]
    mid(
        c,
        101,
        310,
        f"{unflagged} unflagged cattle-only sequences",
        8.55,
        "Heavy",
        BRICK,
    )
    mid(
        c, 101, 323, f"{shared:,} unflagged EV sequences shared", 8.4, "Semibold", SLATE
    )
    line(c, 205, 5, 205, 327)
    tag(c, 214, 14, "B", "Mean Rank Across 32 Serum-Catalog Orthologs")
    key(c, 214, 30, "Bladder EVs (18)", NAVY, "s")
    key(c, 295, 30, "Lung tumor (14)", TEAL, "s")
    key(c, 377, 30, "Adjacent normal (14)", "#358C88", "s")
    tab = data("figS3_explant_32orthologs")
    for j in range(2):
        x = 213 + 162 * j
        for k, name in enumerate(["Bladder", "Tumor", "Normal"]):
            mid(c, x + 57 + 39 * k, 49, name, 8.4, "Bold", NAVY if k == 0 else TEAL)
        for i, row in enumerate(tab.iloc[j * 16 : j * 16 + 16].itertuples()):
            y = 61 + i * 14.4
            bold = row.gene in ["THBS1", "C3", "FN1", "VTN", "COMP", "APOA1"]
            end(c, x + 35, y + 2.8, row.gene, 8.4, "Heavy" if bold else "Regular")
            for k, v in enumerate(
                [row.bladder_mean_rank, row.tumor_mean_rank, row.adj_normal_mean_rank]
            ):
                col = [NAVY, TEAL, "#227B76"][k]
                xx = x + 57 + 39 * k
                rect(
                    c,
                    xx - 18.7,
                    y - 6.55,
                    37.4,
                    13.1,
                    mix(WHITE, col, 0.055 + 0.93 * v),
                    r=1.1,
                )
                mid(
                    c,
                    xx,
                    y + 2.9,
                    f"{v:.2f}",
                    8.45,
                    "Bold" if bold else "Regular",
                    WHITE if v > 0.59 else DARK,
                )
    mid(c, 372, 300, "FBS bladder EVs and serum-free lung explants", 8.65, "Bold")
    mid(
        c,
        372,
        313,
        "Within-sample ranks, including zeros for nondetection",
        8.4,
        "Regular",
        COOL,
    )
    mid(
        c,
        372,
        325,
        "Rows ordered by bladder EV rank, left block first",
        8.4,
        "Regular",
        COOL,
    )


PLATES = {
    "1": ("workflow", 379, workflow),
    "2": ("paired_divergence", 540, figure2),
    "3": ("cross_cohort_conservation", 415, figure3),
    "4": ("robustness_and_drilldown", 534, figure4),
    "5": ("confounders_and_bovine", 449, figure5),
    "S1": ("precision_and_calibration", 245, figureS1),
    "S2": ("colorectal_and_matched_pairs", 431, figureS2),
    "S3": ("bovine_peptides_and_explants", 332, figureS3),
}


def main():
    for key in sys.argv[1:] or PLATES:
        name, height, draw = PLATES[key]
        output("fig" + key + "_" + name, height, draw)
        if key == "1":
            # Both versions are sender-agnostic. T/NK is a recipient in both.
            for ext in ["pdf", "png"]:
                for folder in [OUT, MIRROR]:
                    shutil.copyfile(
                        OUT / f"fig1_workflow.{ext}",
                        folder / f"fig1_workflow_notcell.{ext}",
                    )


if __name__ == "__main__":
    main()
