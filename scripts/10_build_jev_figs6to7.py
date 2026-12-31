#!/usr/bin/env python3
"""EVChat JEV Figures 6–7. Run after 09_jev_figs6to7_analyses.py.

Vector coordinates are physical points measured from the upper left. Set
EV_LATO_DIR to the directory containing Lato Regular, Semibold, Bold and Heavy.
The same PDF bytes and their 300 dpi renders go to both wave1 directories.
Use --width-mode scaled to map each panel's |ΔZ| range to curve widths.
"""

import argparse
import os
from functools import partial
from io import BytesIO
from itertools import combinations
from pathlib import Path

# ruff: noqa: E402
# BLAS reads these variables on first import.
for lib in ("OMP", "MKL", "OPENBLAS"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import fitz
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/wave1"
MIRROR = ROOT.parent / "figures/wave1"
WIDTH_MODES = ("binary", "scaled")
W = 534
DARK, WHITE = "#172D42", "#FFFFFF"
NAVY, ORANGE, TEAL = "#1D4E89", "#C85A17", "#0F766E"
PURPLE, BRICK, SLATE = "#6B46C1", "#B83232", "#334155"
COOL, RIM, LINE, PALE = "#475569", "#8292A3", "#D9E1EA", "#F1F5F9"
FONT = Path(os.getenv("EV_LATO_DIR", "/usr/share/fonts/truetype/lato"))
for weight in ["Regular", "Semibold", "Bold", "Heavy"]:
    fm.registerFont(TTFont(weight, str(FONT / f"Lato-{weight}.ttf")))

BLOOD = "#64748B"
NK = "natural killer cell"
CD8 = "CD8-positive, alpha-beta T cell"
CDC = "conventional dendritic cell"
LYMPH = "endothelial cell of lymphatic vessel"
TRACHEA = "tracheobronchial smooth muscle cell"


def source(stem):
    return pd.read_csv(ROOT / "results" / f"{stem}.csv", float_precision="round_trip")


def data(name):
    return source("jev_v8_fig" + name)


def signed(x, n=2):
    return f"{x:+.{n}f}".replace("-", "−")


def direction(x):
    return NAVY if x > 0 else ORANGE


def scale(low, high, start, end):
    return lambda v: start + (v - low) * (end - start) / (high - low)


def width(s, f, z):
    return fm.stringWidth(s, f, z)


def txt(c, x, y, s, z=8.5, f="Regular", col=DARK, align="left", limit=None):
    assert z >= 8.3
    w = width(s, f, z)
    assert limit is None or w <= limit, (s, w, limit)
    assert all(fm.getFont(f).face.charToGlyph.get(ord(ch)) for ch in s), s
    x -= {"left": 0, "center": w / 2, "right": w}[align]
    c.saveState()
    c.translate(x, y)
    c.scale(1, -1)
    c.setFillColor(HexColor(col))
    c.setFont(f, z)
    c.drawString(0, 0, s)
    c.restoreState()
    return x + w


def tag(c, x, y, letter, title, size=9.8):
    txt(c, x, y, letter + ".", 11, "Heavy")
    txt(c, x + 16, y - 0.25, title, size, "Heavy")


def note(c, x, y, s, align="left", **kwargs):
    return txt(c, x, y, s, 8.4, "Semibold", COOL, align, **kwargs)


def vertical(c, x, y, s):
    c.saveState()
    c.translate(x, y)
    c.rotate(-90)
    txt(c, 0, 0, s, 8.7, "Semibold", SLATE, "center")
    c.restoreState()


def line(c, x, y, x2, y2, col=LINE, lw=0.55, dash=None, alpha=1):
    c.setStrokeColor(HexColor(col), alpha=alpha)
    c.setLineWidth(lw)
    if dash:
        c.setDash(dash)
    c.line(x, y, x2, y2)
    if dash:
        c.setDash()


def rect(c, x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, y, w, h, fill=1, stroke=0)


def mark(c, x, y, r, fill, edge=None, shape="circle", lw=0.65):
    if fill:
        c.setFillColor(HexColor(fill))
    if edge:
        c.setStrokeColor(HexColor(edge))
        c.setLineWidth(lw)
    if shape == "circle":
        c.circle(x, y, r, fill=bool(fill), stroke=bool(edge))
        return
    offsets = {
        "diamond": [(0, -1), (1, 0), (0, 1), (-1, 0)],
        "triangle": [(0, -1.18), (1.08, 0.86), (-1.08, 0.86)],
        "square": [(-1, -1), (1, -1), (1, 1), (-1, 1)],
    }[shape]
    path = c.beginPath()
    for i, (dx, dy) in enumerate(offsets):
        (path.lineTo if i else path.moveTo)(x + r * dx, y + r * dy)
    path.close()
    c.drawPath(path, fill=bool(fill), stroke=bool(edge))


def forest(c, x, y, estimate, lo, hi, filled, r=2.7, shape="diamond"):
    hue = direction(estimate)
    line(c, x(lo), y, x(hi), y, hue, 1.15)
    for v in (lo, hi):
        line(c, x(v), y - 1.65, x(v), y + 1.65, hue, 0.75)
    mark(c, x(estimate), y, r, hue if filled else WHITE, hue, shape, 0.95)


def grid(c, x, ticks, top, bottom, baseline):
    for v in ticks:
        line(
            c, x(v), top, x(v), bottom, RIM if v == 0 else LINE, 0.75 if v == 0 else 0.4
        )
        note(c, x(v), baseline, str(v).replace("-", "−"), "center")


def offsets(xs, spacing, room):
    """Center a deterministic swarm, preserving every horizontal coordinate."""
    order = np.argsort(xs, kind="stable")
    for step in np.arange(spacing, 0.45, -0.05):
        rows = np.zeros(len(xs))
        for j, i in enumerate(order):
            near = [rows[k] for k in order[:j] if xs[i] - xs[k] < step]
            rows[i] = next(k for k in range(len(near) + 1) if k not in near)
        if (rows.max() + 1) * step <= room:
            # Center isolated clusters independently.
            for ids in np.split(order, np.where(np.diff(xs[order]) >= step)[0] + 1):
                levels = rows[ids]
                # Alternate sides of the center to avoid triangular stacking
                # artifacts for a dense cluster with sparse tails.
                packed = np.where(levels % 2 == 0, levels / 2, -(levels + 1) / 2)
                rows[ids] = packed - (packed.min() + packed.max()) / 2
            return rows * step, step
    raise ValueError("Insufficient room for sender observations")


def output(name, height, draw):
    assert height <= 540
    buf = BytesIO()
    c = Canvas(buf, pagesize=(W, height), invariant=1, pageCompression=1)
    c.setTitle("EVChat · " + name.replace("_", " "))
    c.translate(0, height)
    c.scale(1, -1)
    c.setLineJoin(1)
    c.setLineCap(1)
    draw(c)
    c.showPage()
    c.save()
    pdf = buf.getvalue()
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        page = doc[0]
        assert not page.get_images()
        spans = [
            s
            for block in page.get_text("dict", clip=fitz.INFINITE_RECT())["blocks"]
            for text_line in block["lines"]
            for s in text_line["spans"]
        ]
        # LaTeX fits the plate within 95% of the text width and 68% of its height.
        print_scale = min(0.95 * 6.5 * 72 / W, 0.68 * 9 * 72 / height)
        minimum = min(s["size"] for s in spans) * print_scale
        assert minimum >= 6.9 and all(
            page.rect.contains(fitz.Rect(s["bbox"])) for s in spans
        )
        clashes = [
            (a["text"], b["text"])
            for a, b in combinations(spans, 2)
            if fitz.Rect(a["bbox"]).intersects(fitz.Rect(b["bbox"]))
        ]
        assert not clashes, clashes
        png = page.get_pixmap(dpi=300).tobytes("png")
    for directory in (OUT, MIRROR):
        directory.mkdir(exist_ok=True, parents=True)
        (directory / (name + ".pdf")).write_bytes(pdf)
        (directory / (name + ".png")).write_bytes(png)
    print(
        f"{name}: {len(spans)} spans, {minimum:.3f} pt minimum at manuscript size, no collisions"
    )


def axis_title(c, x, y, label):
    txt(c, x, y, label, 8.7, "Semibold", SLATE, "center")


def effect_bars(c, labels, frame, effect, x, ys, label_x, value_x, counts=False):
    """Common diverging scale within a panel. Counts are positive patient pairs."""
    for (name, label), y in zip(labels.items(), ys):
        row = frame.loc[name]
        delta = row[effect]
        hue = direction(delta)
        txt(c, label_x, y + 2.9, label, 8.5, "Regular", DARK, "right")
        h = 6.2 if counts else 8.1
        rect(c, min(x(0), x(delta)), y - h / 2, abs(x(delta) - x(0)), h, hue)
        value = f"{int(row.n_pos_of_14)}/14" if counts else signed(delta)
        txt(c, value_x, y + 2.9, value, 8.5, "Bold", hue, "right")


def atlas(c):
    tag(c, 4, 14, "A", "Pan-Cancer EV Targets")
    note(c, 260, 14, "56 tumor vs. 11 controls", "right")
    labels = {
        "central nervous system macrophage": "CNS macrophage",
        "Kupffer cell": "Kupffer cell",
        "microglial cell": "Microglia",
        "fibroblast": "Fibroblast",
        "macrophage": "Macrophage",
        "neutrophil": "Neutrophil",
        "monocyte": "Monocyte",
        "endothelial cell": "Endothelium",
        LYMPH: "Lymphatic endothelium",
    }
    d = source("DataS7_hoshino_tumor_vs_nontumor").set_index("cell_type")
    x = scale(-2.5, 3.4, 99, 232)
    grid(c, x, [-2, -1, 0, 1, 2, 3], 22, 155, 166)
    effect_bars(c, labels, d, "adj_diff_56vs11", x, np.linspace(28, 149, 9), 94, 260)
    axis_title(c, 165, 179, "Core-EV-adjusted ΔZ")


def origins(c):
    tag(c, 276, 14, "B", "Solid-Tumor Lines by Origin")
    d = data("6B_senders")
    measure = "Mac_minus_Endo"
    ctrl = d.loc[d.group.eq("control"), measure].mean()
    txt(c, 530, 14, "Control mean " + signed(ctrl), 8.5, "Bold", ORANGE, "right")
    solid = d[d.group == "solid"]
    small = solid.origin.value_counts().loc[lambda n: n <= 2].index
    assert len(small) == 5
    rows = d.origin.replace(dict.fromkeys(small, "other solid"))
    order = [
        "pancreas",
        "melanoma",
        "stomach",
        "lung",
        "pleura",
        "breast",
        "colon",
        "bone",
        "prostate",
        "other solid",
        "blood",
        "controls",
    ]
    assert set(rows) == set(order) and len(d) == d.sender.nunique() == 67
    x = scale(-5, 7, 338, 525)
    grid(c, x, [-4, -2, 0, 2, 4, 6], 21, 156, 166)
    line(c, x(ctrl), 21, x(ctrl), 156, ORANGE, 0.9, (2.5, 2))
    for i, key in enumerate(order):
        # Reserve extra space on both sides of the four nearly coincident
        # breast lines, so no point sits midway between two origin labels.
        cy = 25.5 + 10.6 * i + 2.2 * ((i >= 5) + (i >= 6)) + 4 * (i >= 10)
        xs = x(d.loc[rows == key, measure].to_numpy())
        hue = {"controls": ORANGE, "blood": BLOOD}.get(key, NAVY)
        txt(
            c,
            333,
            cy + 2.8,
            f"{key.capitalize()} ({len(xs)})",
            8.4,
            "Bold" if i >= 10 else "Regular",
            hue if i >= 10 else DARK,
            "right",
        )
        shifts, step = offsets(xs, 3.5, 14.1)
        for xx, shift in zip(xs, shifts):
            mark(
                c,
                xx,
                cy + shift,
                step * 0.49,
                hue,
                WHITE,
                "square" if key == "blood" else "circle",
                0.4,
            )
    line(c, 276, 132.5, 530, 132.5)
    axis_title(c, 431, 179, "Macrophage − endothelium (Z)")


def sender(c, cy, label, count, hue, symbol):
    """A marker on each sender doubles as the key to the paired means."""
    bg = "#E6F4F1" if hue == TEAL else "#FDF0E6"
    c.setFillColor(HexColor(bg))
    c.roundRect(5, cy - 16, 94, 32, 6, fill=1, stroke=0)
    mark(c, 15, cy, 3.35, hue, shape=symbol)
    txt(c, 23, cy - 1.7, label, 9, "Heavy", hue, limit=74)
    txt(c, 23, cy + 9, count, 8.4, "Semibold", hue)


def bipartite(
    c,
    frame,
    labels,
    ys,
    centers,
    senders,
    x,
    ticks,
    bottom,
    xlabel,
    width_mode="binary",
):
    """Link both cohorts to each recipient. Emphasize the larger group mean.

    The first two columns are the focal and comparator means. Any third
    column is the activated subset, excluded from the printed difference.
    In scaled mode both links share the row's |ΔZ| width. Opacity still
    identifies the higher mean.
    """
    if width_mode not in WIDTH_MODES:
        raise ValueError(f"Unknown width mode: {width_mode!r}")
    dock = frame.shape[1] == 3
    values = frame.loc[list(labels)].to_numpy()
    if width_mode == "scaled":
        magnitudes = np.abs(values[:, 0] - values[:, 1])
        low, high = magnitudes.min(), magnitudes.max()
        if low == high:
            low, high = 0, high or 1
        curve_width = scale(low, high, 0.55, 2.6)
    hues = (TEAL, ORANGE)
    node_x = 162 if dock else 154
    grid(c, x, ticks, ys[0] - 5, ys[-1] + 5, bottom - 11.5)
    axis_title(c, (x(ticks[0]) + x(ticks[-1])) / 2, bottom, xlabel)
    note(c, 530, bottom - 11.5, "ΔZ", "right")
    # Draw the secondary connections first, so each recipient's dominant
    # sender remains easy to follow through the fan.
    for dominant in [False, True]:
        for y, (one, zero, *_) in zip(ys, values):
            k = int(one < zero) if dominant else int(one >= zero)
            a, b = centers[k], node_x
            c.setStrokeColor(HexColor(hues[k]), alpha=0.72 if dominant else 0.21)
            lw = 1.15 if dominant else 0.6
            if width_mode == "scaled":
                lw = curve_width(abs(one - zero))
            c.setLineWidth(lw)
            start = a + 0.085 * (y - a)
            c.bezier(98, start, 121, start, b - 23, y, b, y)
    c.setStrokeAlpha(1)
    key_y = centers[1] + 28
    if width_mode == "binary":
        line(c, 7, key_y, 20, key_y, SLATE, 1.15)
        note(c, 24, key_y + 2.9, "Higher mean Z")
    else:
        note(c, 7, key_y + 2.9, "Darker = higher mean Z")
        key_y += 12
        note(c, 7, key_y + 2.9, "|ΔZ|")
        for start, value in [(28, low), (67, high)]:
            line(c, start, key_y, start + 12, key_y, SLATE, curve_width(value))
            note(c, start + 16, key_y + 2.9, f"{value:.2f}")
    for j, ((label, count), center) in enumerate(zip(senders, centers)):
        sender(c, center, label, count, hues[j], ["circle", "diamond"][j])
    if dock:
        mark(c, 15, centers[0] + 25, 2.9, NAVY, shape="triangle")
        txt(c, 23, centers[0] + 28, "Activated T-cell (3)", 8.5, "Bold", NAVY)
    for y, label, (one, zero, *activation) in zip(ys, labels.values(), values):
        delta = one - zero
        hue = TEAL if delta > 0 else ORANGE
        mark(c, node_x, y, 2.25, hue, WHITE, lw=0.5)
        txt(c, node_x + 6, y + 2.9, label, 8.6, "Semibold")
        line(c, x(zero), y, x(one), y, "#8FA3B3", 1.65)
        if activation:
            line(c, x(one), y, x(activation[0]), y, NAVY, 0.85, (1.5, 1.65))
        mark(c, x(zero), y, 3.1, ORANGE, WHITE, "diamond", 0.45)
        mark(c, x(one), y, 2.65, TEAL, WHITE, lw=0.45)
        if activation:
            # The white edge separates the overlapping CD8+ markers on the same row.
            mark(c, x(activation[0]), y, 2.7, NAVY, WHITE, "triangle", 0.65)
        txt(c, 530, y + 2.9, signed(delta), 8.6, "Bold", hue, "right")


def lung(c, width_mode="binary"):
    tag(c, 4, 202, "C", "NSCLC EVs to Lung TME Targets")
    note(c, 530, 202, "7 NSCLC vs. 11 controls · 47 LUAD types", "right")
    d = source("DataS7b_luad_tme_engagement").set_index("cell_type")
    labels = {
        NK: "Natural killer cell",
        CD8: "CD8+ αβ T cell",
        "T cell": "T cell",
        CDC: "Conventional dendritic cell",
        "cytotoxic T cell": "Cytotoxic T cell",
        "regulatory T cell": "Regulatory T cell",
        "pulmonary alveolar type 1 cell": "Alveolar type 1 cell",
        TRACHEA: "Tracheobronchial smooth muscle",
        "epithelial cell": "Epithelial cell",
        "vein endothelial cell": "Vein endothelial cell",
        "smooth muscle cell": "Smooth muscle cell",
        "capillary endothelial cell": "Capillary endothelial cell",
    }
    ys = np.r_[np.linspace(214, 266, 6), np.linspace(280, 332, 6)]
    bipartite(
        c,
        d[["luad7_mean", "nontum11_mean"]],
        labels,
        ys,
        (240, 306),
        [("NSCLC EVs", "7 lung lines"), ("Non-tumor EVs", "11 sources")],
        scale(-3, 5.3, 298, 494),
        [-3, -2, -1, 0, 1, 2, 3, 4, 5],
        357,
        "Unadjusted compatibility (Z)",
        width_mode=width_mode,
    )


def explants(c):
    tag(c, 4, 378, "D", "Paired Surgical Lung Explants")
    note(c, 292, 378, "14 LUAD vs. normal pairs", "right")
    d = source("DataS8_surgical_explant_tme").set_index("cell_type")
    labels = {
        "elicited macrophage": "Elicited macrophage",
        "B cell": "B cell",
        CDC: "Conventional DC",
        "alveolar macrophage": "Alveolar macrophage",
        "myeloid cell": "Myeloid cell",
        NK: "NK cell",
        CD8: "CD8+ αβ T cell",
        "pericyte": "Pericyte",
        TRACHEA: "Tracheobronchial smooth m.",
        "vein endothelial cell": "Vein endothelium",
        "pulmonary artery endothelial cell": "Pulm. artery endothelium",
        "alveolar type 1 fibroblast cell": "Alveolar type 1 fibroblast",
    }
    x = scale(-0.7, 0.7, 118, 259)
    grid(c, x, [-0.6, -0.3, 0, 0.3, 0.6], 386, 512, 522)
    effect_bars(c, labels, d, "cohen_dz", x, np.linspace(391, 507, 12), 113, 292, True)
    axis_title(c, 188.5, 532, "Paired Cohen’s dz on S")
    note(c, 292, 522, "T > N", "right")


def detection(c, cy, tumor, normal):
    """A single explant readout per ligand. Hatching denotes non-detection."""
    x, w, h = 451, 79, 16
    missing = tumor == normal == 0
    pill = c.beginPath()
    pill.roundRect(x, cy - h / 2, w, h, h / 2)
    c.setFillColor(HexColor("#FEF1F1" if missing else "#E6F4F1"))
    c.drawPath(pill, fill=1, stroke=0)
    if missing:
        c.saveState()
        c.clipPath(pill, stroke=0)
        for dx in range(-16, 80, 4):
            line(c, x + dx, cy + 8, x + dx + 16, cy - 8, BRICK, 0.55, alpha=0.21)
        c.restoreState()
    txt(
        c,
        x + w / 2,
        cy + 2.9,
        f"{tumor}/14 T · {normal}/14 N",
        8.4,
        "Bold",
        BRICK if missing else TEAL,
        "center",
        limit=w - 5,
    )


def checkpoints(c):
    tag(c, 306, 378, "E", "Candidate Checkpoint Pairs")
    note(c, 530, 378, "% of unadjusted ΔZ", "right")
    d = data("6E_checkpoints").set_index(["gene", "cell_type", "reference"])
    x = scale(0, 6, 335, 437)
    groups = [("HLA-E", "CD94/NKG2A"), ("PVR", "TIGIT"), ("NECTIN2", "TIGIT")]
    shades = [("LUAD lung", TEAL), ("healthy lung", "#89C7BD")]
    note(c, 490.5, 394, "Explant detection", "center")
    for j, (gene, receptor) in enumerate(groups):
        y = 394 + j * 44
        txt(c, 306, y, f"{gene} → {receptor}", 8.6, "Bold")
        for tick in (0, 2, 4, 6):
            line(c, x(tick), y + 4, x(tick), y + 31, RIM if tick == 0 else LINE, 0.48)
        counts = d.loc[gene, NK, "LUAD lung"]
        detection(c, y + 17.5, int(counts.T_detected), int(counts.AN_detected))
        for i, (target, label) in enumerate([(NK, "NK"), (CD8, "CD8+")]):
            cy = y + 10 + i * 15
            txt(c, 331, cy + 2.8, label, 8.4, "Semibold", SLATE, "right")
            for k, (reference, hue) in enumerate(shades):
                row = d.loc[gene, target, reference]
                assert 0 < row.net_pct < 6
                rect(c, x(0), cy - 5 + k * 5.5, x(row.net_pct) - x(0), 4.5, hue)
    for tick in (0, 2, 4, 6):
        note(c, x(tick), 524, f"{tick}%", "center")
    for xx, (_, hue), label in zip([453, 491], shades, ["LUAD", "Healthy"]):
        rect(c, xx, 518, 6, 6, hue)
        txt(c, xx + 8, 524, label, 8.4, "Semibold", SLATE)


def figure6(c, width_mode="binary"):
    atlas(c)
    origins(c)
    lung(c, width_mode=width_mode)
    explants(c)
    checkpoints(c)
    for y in [186.5, 363]:
        line(c, 4, y, 530, y, LINE, 0.65)


def docking(c, width_mode="binary"):
    tag(c, 4, 14, "A", "T-Cell EV Receptor Docking Across Recipients")
    note(c, 530, 14, "7 Hu runs vs. 52 solid-tumor lines · 750 pairs", "right")
    d = (
        source("DataS9_primary_human_tcell_ev")
        .query("mode == 'dock'")
        .set_index("cell_type")
    )
    labels = {
        CDC: "Conventional dendritic cell",
        "dendritic cell": "Dendritic cell",
        "B cell": "B cell",
        "plasmacytoid dendritic cell": "Plasmacytoid dendritic cell",
        "macrophage": "Macrophage",
        NK: "Natural killer cell",
        CD8: "CD8+ αβ T cell",
        "classical monocyte": "Classical monocyte",
        LYMPH: "Lymphatic endothelial cell",
        "fibroblast": "Fibroblast",
    }
    bipartite(
        c,
        d[["TcellEV7_Z", "SolidTumEV52_Z", "AT_Z_markerpos3"]],
        labels,
        np.linspace(26, 161, 10),
        (61, 133),
        [("T-cell EVs", "7 Hu runs"), ("Solid-tumor EVs", "52 lines")],
        scale(-3, 11, 282, 495),
        [-2, 0, 2, 4, 6, 8, 10],
        184,
        "Receptor-docking Z",
        width_mode=width_mode,
    )


def cargo(c):
    tag(c, 4, 206, "B", "T-Cell EV Cargo Ranks")
    d = data("7B_cargo9").set_index("gene")
    groups = [
        (
            143,
            "Activated (3)",
            NAVY,
            "#AEC6E2",
            "triangle",
            "act_mean",
            ["A2", "A3", "A4"],
        ),
        (
            211,
            "Resting (4)",
            TEAL,
            "#98CEC6",
            "circle",
            "rest_mean",
            ["R1", "R2", "R3", "R4"],
        ),
    ]
    x = scale(0, 1, 49, 256)
    grid(c, x, [0.25, 0.5, 0.75, 1], 211, 342, 351)
    line(c, x(0), 211, x(0), 342, RIM, 0.55)
    note(c, x(0), 351, "0 (undetected)", "center")
    for i, (gene, row) in enumerate(d.iterrows()):
        y = 216.5 + 15 * i
        label = gene + ("†" if row.masked else "")
        txt(
            c,
            43,
            y + 2.9,
            label,
            8.65,
            "Heavy" if gene == "CD4" else "Semibold",
            PURPLE if gene == "CD4" else DARK,
            "right",
        )
        for j, (lx, title, hue, tint, shape, mean, runs) in enumerate(groups):
            if not i:
                mark(c, lx, 203, 2.6, hue, shape=shape)
                txt(c, lx + 6, 206, title, 8.4, "Bold", hue)
            cy = y - 3 + j * 6
            rect(c, x(0), cy - 2.3, x(row[mean]) - x(0), 4.6, tint)
            # Ties at zero and tightly clustered ranks keep their exact x.
            xs = x(row[runs].to_numpy(float))
            dy, step = offsets(xs, 3.85, 7.45)
            for xi, shift in zip(xs, dy):
                if xi == x(0):
                    mark(
                        c, xi, cy + shift, min(1.4, step * 0.4), WHITE, hue, shape, 0.55
                    )
                else:
                    mark(c, xi, cy + shift, step * 0.47, hue, WHITE, shape, 0.32)
    note(c, 4, 362, "†In 642-gene serum mask")
    axis_title(c, 181, 362, "Within-sample rank")


def depth_plot(c):
    d = data("7D_runs").set_index("label")
    fit = stats.linregress(d.detected_genes, d.dock_Z)
    tag(c, 278, 206, "C", "Docking vs. Detection Depth")
    note(c, 530, 206, f"All 8 runs · R² = {fit.rvalue**2:.2f}", "right")
    x, y = scale(200, 1200, 305, 526), scale(-1, 14, 337, 215)
    good = d[d.qc_pass]
    low = good.loc[good.group == "resting", "detected_genes"].max()
    high = good.loc[good.group == "activated", "detected_genes"].min()
    rect(c, x(low), 215, x(high) - x(low), 122, PALE)
    for v in (0, 4, 8, 12):
        line(c, 305, y(v), 526, y(v), LINE, 0.4)
        note(c, 300, y(v) + 2.8, str(v), "right")
    for v in (200, 500, 800, 1100):
        line(c, x(v), 337, x(v), 339, RIM, 0.6)
        note(c, x(v), 348, str(v), "center")
    line(c, 305, 215, 305, 337, RIM)
    line(c, 305, 337, 526, 337, RIM)
    vertical(c, 285, 276, "cDC docking Z")
    axis_title(c, 415.5, 361, "Detected proteins")
    mark(c, 317, 225, 4.2, WHITE, PURPLE, lw=1.1)
    txt(c, 325, 228, "CD4+", 8.6, "Bold", PURPLE)
    low, high = d.detected_genes.min(), d.detected_genes.max()
    line(
        c,
        x(low),
        y(fit.intercept + fit.slope * low),
        x(high),
        y(fit.intercept + fit.slope * high),
        RIM,
        1.1,
    )
    for name, r in d.iterrows():
        px, py = x(r.detected_genes), y(r.dock_Z)
        if r.CD4_rank > 0:
            mark(c, px, py, 5.25, WHITE, PURPLE, lw=1.1)
        if name in ("R2", "R3"):
            # Draw the two halves at the measured centers without depth jitter.
            c.saveState()
            clip = c.beginPath()
            clip.rect(px - 3.2, py - 3.2 if name == "R2" else py + 0.18, 6.4, 3.02)
            c.clipPath(clip, stroke=0)
            mark(c, px, py, 3.15, TEAL)
            c.restoreState()
        elif r.group == "activated":
            mark(
                c,
                px,
                py,
                2.95,
                NAVY if r.qc_pass else WHITE,
                NAVY,
                "triangle",
                0.45 if r.qc_pass else 1,
            )
        else:
            mark(c, px, py, 3.1, TEAL)
    for label, dx, dy, align in [
        ("R1", -9, 3, "right"),
        ("R4", 7, 3, "left"),
        ("A2", -6, -7, "right"),
        ("A3", 8, -6.5, "left"),
        ("A4", -9, 3, "right"),
    ]:
        r = d.loc[label]
        txt(
            c,
            x(r.detected_genes) + dx,
            y(r.dock_Z) + dy,
            label,
            8.5,
            "Bold",
            NAVY if r.group == "activated" else TEAL,
            align,
        )
    a1, r2 = d.loc["A1"], d.loc["R2"]
    line(c, x(a1.detected_genes), y(a1.dock_Z) - 5, 316, 266, COOL, 0.6)
    txt(c, 311, 262, "A1 · QC excluded", 8.5, "Bold", NAVY)
    line(c, x(r2.detected_genes) + 1.4, y(r2.dock_Z) - 4, 337, 289, COOL, 0.6)
    txt(c, 333, 285, "R2/R3", 8.5, "Bold", TEAL)


def cd4_pairs(c):
    tag(c, 4, 384, "D", "CD4 Pair Share of cDC Docking", size=9.5)
    note(c, 254, 384, "EV CD4 ↔ cDC partners", "right")
    parts = data("7CE_pairs")
    cross = parts.loc[parts.contrast == "cross_study"]
    cd4 = cross[cross.CD4]
    activation = parts.loc[parts.contrast.eq("activation") & parts.CD4, "net_pct"].sum()
    x = scale(0, 8, 59, 222)
    for v in [0, 2, 4, 6, 8]:
        # The last tick abuts the bar-tip values. Keep its guide below them.
        line(
            c,
            x(v),
            476 if v == 8 else 392,
            x(v),
            478,
            RIM if v == 0 else LINE,
            0.55 if v == 0 else 0.4,
        )
        note(c, x(v), 488, f"{v}%", "center")
    for i, row in enumerate(cd4.nlargest(6, "net_pct").itertuples()):
        y = 398 + i * 15
        txt(c, 53.5, y + 2.9, row.recipient_side, 8.6, "Semibold", DARK, "right")
        rect(c, x(0), y - 4, x(row.net_pct) - x(0), 8, PURPLE)
        txt(c, x(row.net_pct) + 4, y + 2.9, f"{row.net_pct:.2f}%", 8.4, "Bold", PURPLE)
    # Fixed-normalization shares, each with its own contrast denominator.
    pct = cd4.net_pct.sum()
    other = cross.loc[~cross.CD4, "net_pct"].sum()
    txt(c, 5, 503, f"{len(cd4)} CD4 pairs · {pct:.0f}%", 8.7, "Heavy", PURPLE)
    txt(
        c,
        253,
        503,
        f"Other {len(cross) - len(cd4)} · {other:.0f}%",
        8.7,
        "Bold",
        SLATE,
        "right",
    )
    rect(c, 5, 508, 248 * pct / 100, 10, PURPLE)
    rect(c, 5 + 248 * pct / 100, 508, 248 * other / 100, 10, SLATE)
    indicator = 5 + 248 * activation / 100
    line(c, indicator, 509.5, indicator, 516.5, WHITE, 1.3)
    line(c, indicator, 518, indicator, 522, PURPLE, 0.85)
    txt(
        c,
        indicator,
        531,
        f"{activation:.0f}% in activation",
        8.5,
        "Bold",
        PURPLE,
        "center",
    )


def sensitivity(c):
    tag(c, 268, 384, "E", "Activation Sensitivity (cDC Docking)")
    d = data("7F_sensitivity").set_index("model")
    labels = {
        "standard": "Standard (750)",
        "restore_ITGB2": "Restore ITGB2 (757)",
        "donor_aware": "Donor-aware (951)",
        "omit_ITGAL_ICAM1": "Omit ITGAL–ICAM1",
        "omit_CD4": "Omit CD4 (−13)",
        "adjust_depth": "Adjust depth",
        "all8": "All 8 runs",
    }
    for xx, fill, label in [
        (362, NAVY, "CI excludes 0"),
        (433, WHITE, "CI includes 0"),
    ]:
        mark(c, xx, 394, 2.55, fill, NAVY, lw=0.9)
        txt(c, xx + 6, 397, label, 8.4, "Semibold", SLATE)
    x = scale(-12, 20, 356, 499)
    grid(c, x, [-12, -8, -4, 0, 4, 8, 12, 16, 20], 403, 511, 521)
    for i, (name, label) in enumerate(labels.items()):
        row = d.loc[name]
        y = 409 + 16 * i
        txt(
            c, 350, y + 2.9, label, 8.45, "Bold" if i == 0 else "Regular", DARK, "right"
        )
        forest(
            c,
            x,
            y,
            row.delta,
            row.lo,
            row.hi,
            row.lo > 0 or row.hi < 0,
            r=2.85,
            shape="circle",
        )
        txt(
            c,
            530,
            y + 2.9,
            signed(row.delta),
            8.55,
            "Bold",
            direction(row.delta),
            "right",
        )
    axis_title(c, 427.5, 532, "Activation ΔZ (95% CI)")


def figure7(c, width_mode="binary"):
    docking(c, width_mode=width_mode)
    cargo(c)
    depth_plot(c)
    cd4_pairs(c)
    sensitivity(c)
    for y in [190.5, 368.5]:
        line(c, 4, y, 530, y, LINE, 0.65)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build EVChat JEV Figures 6 and 7.")
    parser.add_argument(
        "--width-mode",
        choices=WIDTH_MODES,
        default="binary",
        help="Use manuscript strokes (binary, default) or scale each panel's links "
        "linearly by |ΔZ| from 0.55 to 2.6 pt (scaled).",
    )
    args = parser.parse_args(argv)
    output("fig5_tumor_myeloid_tme", 536, partial(figure6, width_mode=args.width_mode))
    output(
        "fig6_primary_human_tcell_ev", 536, partial(figure7, width_mode=args.width_mode)
    )


if __name__ == "__main__":
    main()
