"""Publication-grade figure suite (IEEE TPAMI / ACM SIGMOD / VLDB / Nature Comm style)
for ManiRoute (VLDB 2027). Reads verified JSON outputs in results/ and
enforces strict panel alignment before exporting PDF, PNG (300 DPI), and SVG figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
from scipy.spatial import Voronoi

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_SCRIPTS = Path(os.environ.get("NATURE_AUDIT_SCRIPTS", ""))
if str(AUDIT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(AUDIT_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


# ---------------------------------------------------------------------------
# Global Top-Venue Visual System (TPAMI / SIGMOD / VLDB / Nature Comm)
# ---------------------------------------------------------------------------
INK = "#2B2D42"
GRID = "#E5E7EB"
MUTED_INK = "#475569"
CRIMSON = "#8B1E2D"       # Exclusively proposed ManiRoute / PC-RVQ primary highlight
NAVY = "#1D3557"          # Exact pre-filtering baselines (HNSW-PreFilter)
SLATE_BLUE = "#456990"    # FAISS-IVF-PreFilter
TEAL = "#2A6F72"          # ACORN-gamma / secondary corpus curve
LIGHT_TEAL = "#689F9E"    # ACORN-1
OLIVE = "#6B705C"         # UNG-Hybrid
OCHRE = "#C58B39"         # HNSW-PostFilter
PLUM = "#5E5473"          # iRangeGraph-2D
MAUVE = "#9E97AD"         # SeRF-2D
STEEL = "#8D99AE"         # FAISS-IVFPQ-PostFilter
PALE_STEEL = "#ADB5C4"    # Exact-SIMD / warm muted baselines
FAIL_BG = "#FDF2F4"
FAIL_HATCH = "#EFCAD1"
SLA_BG = "#EDF6F0"

PALETTE = {
    "ManiRoute": CRIMSON,
    "HNSW-PreFilter": NAVY,
    "FAISS-IVF-PreFilter": SLATE_BLUE,
    "Exact-SIMD": PALE_STEEL,
    "ACORN-gamma": TEAL,
    "ACORN-1": LIGHT_TEAL,
    "UNG-Hybrid": OLIVE,
    "iRangeGraph-2D": PLUM,
    "SeRF-2D": MAUVE,
    "HNSW-PostFilter": OCHRE,
    "FAISS-IVF-PostFilter": "#BFA270",
    "FAISS-IVFPQ-PostFilter": STEEL,
}

MARKERS = {
    "ManiRoute": "*",
    "HNSW-PreFilter": "s",
    "FAISS-IVF-PreFilter": "^",
    "Exact-SIMD": "P",
    "ACORN-gamma": "D",
    "ACORN-1": "v",
    "UNG-Hybrid": "o",
    "iRangeGraph-2D": "P",
    "SeRF-2D": "X",
    "HNSW-PostFilter": "+",
    "FAISS-IVF-PostFilter": "x",
    "FAISS-IVFPQ-PostFilter": "d",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "Roboto Condensed", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "axes.edgecolor": INK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "text.color": INK,
    "legend.frameon": False,
})


def load_json(name: str) -> dict:
    with open(RES_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def save_all(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", dpi=300, facecolor="#FFFFFF")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, facecolor="#FFFFFF")
    fig.savefig(OUT_DIR / f"{stem}.svg", facecolor="#FFFFFF")
    plt.close(fig)


def fmt_compact(val: float, _pos: int | None = None) -> str:
    if val >= 1_000_000:
        m = val / 1_000_000.0
        return f"{int(m)}M" if abs(m - round(m)) < 1e-6 else f"{m:.1f}M"
    if val >= 1_000:
        k = val / 1_000.0
        return f"{int(k)}K" if abs(k - round(k)) < 1e-6 else f"{k:.1f}K"
    if val >= 1.0:
        return f"{int(round(val))}"
    return f"{val:g}"


def fmt_sigma(val: float, _pos: int | None = None) -> str:
    if val >= 0.099:
        return f"{val:.1f}"
    if abs(val - 1e-4) < 1e-6:
        return "1e-4"
    if abs(val - 1e-3) < 1e-5:
        return "1e-3"
    if abs(val - 1e-2) < 1e-4:
        return "1e-2"
    return f"{val:g}"


def add_y_grid(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, color=GRID, zorder=0)


def add_xy_grid(ax: plt.Axes) -> None:
    ax.grid(True, axis="both", linestyle="--", linewidth=0.4, color=GRID, zorder=0)


def interp_qps_at_recall(pts: list[dict], tau: float = 0.95) -> float:
    pts_s = sorted(pts, key=lambda p: p["recall10"])
    xs = [p["recall10"] for p in pts_s]
    ys = [p["qps"] for p in pts_s]
    if xs[-1] >= tau:
        return float(np.interp(tau, xs, ys))
    return float(ys[-1])


def clip_poly_rect(poly: list[tuple[float, float]], x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """Sutherland-Hodgman polygon clip against axis-aligned rectangle [x0, x1] x [y0, y1]
    so PDF vector vertices never protrude outside the miniature box frame."""
    def clip_edge(pts, inside_fn, intersect_fn):
        if not pts:
            return []
        out = []
        s = pts[-1]
        for e in pts:
            if inside_fn(e):
                if not inside_fn(s):
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif inside_fn(s):
                out.append(intersect_fn(s, e))
            s = e
        return out

    def ix_x(a, b, xv):
        t = (xv - a[0]) / (b[0] - a[0] + 1e-12)
        return (xv, a[1] + t * (b[1] - a[1]))

    def ix_y(a, b, yv):
        t = (yv - a[1]) / (b[1] - a[1] + 1e-12)
        return (a[0] + t * (b[0] - a[0]), yv)

    pts = list(poly)
    pts = clip_edge(pts, lambda p: p[0] >= x0, lambda a, b: ix_x(a, b, x0))
    pts = clip_edge(pts, lambda p: p[0] <= x1, lambda a, b: ix_x(a, b, x1))
    pts = clip_edge(pts, lambda p: p[1] >= y0, lambda a, b: ix_y(a, b, y0))
    pts = clip_edge(pts, lambda p: p[1] <= y1, lambda a, b: ix_y(a, b, y1))
    return pts


def draw_hatched_zone(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    n_lines: int = 18,
    cutouts: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Draw a pale-rose Failure Zone with manual diagonal hatching that skips
    label cutout rectangles so zero hatch strokes intersect text bboxes."""
    rect = patches.Rectangle(
        (x0, y0), x1 - x0, y1 - y0,
        facecolor=FAIL_BG, edgecolor="none", linewidth=0.0, zorder=0,
    )
    ax.add_patch(rect)
    cutouts = cutouts or []
    # Build diagonal stripes in normalized [0,1] axes coordinates mapped via blended or axis transform?
    # Work directly inside x in [log10(x0), log10(x1)], y in [y0, y1] then map back for clean constant angle!
    lx0, lx1 = np.log10(x0), np.log10(x1)
    # Uniform diagonals in normalized box (u, v) in [0, 1]^2
    for c in np.linspace(-0.85, 1.85, n_lines):
        # v = u + c  => segment inside [0,1]^2
        ts = np.linspace(0.0, 1.0, 160)
        us = ts
        vs = ts + c
        mask = (vs >= 0.0) & (vs <= 1.0)
        if not np.any(mask):
            continue
        xs = 10.0 ** (lx0 + us * (lx1 - lx0))
        ys = y0 + vs * (y1 - y0)
        for cx0, cx1, cy0, cy1 in cutouts:
            inside = (xs >= cx0) & (xs <= cx1) & (ys >= cy0) & (ys <= cy1)
            mask = mask & (~inside)
        # Draw contiguous True runs
        idx = np.where(mask)[0]
        if len(idx) < 2:
            continue
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for seg in np.split(idx, splits):
            if len(seg) >= 2:
                ax.plot(
                    xs[seg], ys[seg],
                    color=FAIL_HATCH, linewidth=0.45, solid_capstyle="butt", zorder=0.2,
                )


def ortho_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = INK,
    lw: float = 0.75,
    ls: str = "-",
    head_len: float = 0.85,
    head_w: float = 0.45,
    zorder: float = 4,
    arrow: bool = True,
) -> None:
    """Strict 90-degree orthogonal polyline router with tiny sharp arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if not arrow or len(pts) < 2:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=zorder)
        return
    x_end, y_end = pts[-1]
    x_prev, y_prev = pts[-2]
    dx = x_end - x_prev
    dy = y_end - y_prev
    dist = float(np.hypot(dx, dy))
    if dist <= 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    bx, by = x_end - ux * head_len, y_end - uy * head_len
    xs_stem = xs[:-1] + [bx]
    ys_stem = ys[:-1] + [by]
    ax.plot(xs_stem, ys_stem, color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=zorder)
    px, py = -uy * head_w, ux * head_w
    tri = patches.Polygon(
        [(x_end, y_end), (bx + px, by + py), (bx - px, by - py)],
        closed=True, facecolor=color, edgecolor=color, linewidth=0.2, zorder=zorder + 0.1,
    )
    ax.add_patch(tri)


def sharp_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FFFFFF",
    ec: str = INK,
    lw: float = 0.65,
    ls: str = "-",
    zorder: float = 2,
    alpha: float = 1.0,
) -> patches.Rectangle:
    r = patches.Rectangle(
        (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw,
        linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(r)
    return r


# ---------------------------------------------------------------------------
# FIGURE 1: Selectivity Cliff, Recall Stability & 8-Corpus NMI Landscape
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    e2 = load_json("e2_selectivity.json")["Overture-Places-2026-1M"]
    e8d = load_json("e8_reviewer_revision.json")["e8d_stage_profiling"]
    e1 = load_json("e1_main_pareto.json")

    fig = plt.figure(figsize=(7.20, 2.52), layout="none")

    # Strict GridSpec layout for quantitative top/bottom & gutter verification
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.88, 1.0], width_ratios=[1.04, 1.0, 0.78],
        left=0.072, right=0.922, bottom=0.135, top=0.840, hspace=0.21, wspace=0.27,
    )
    ax1_top = fig.add_subplot(gs[0, 0])
    ax1_bot = fig.add_subplot(gs[1, 0], sharex=ax1_top)
    ax2_top = fig.add_subplot(gs[0, 1])
    ax2_bot = fig.add_subplot(gs[1, 1], sharex=ax2_top)
    ax3 = fig.add_subplot(gs[:, 2])
    cax3 = fig.add_axes([0.934, 0.135, 0.011, 0.705])

    sigs_str = ["0.0001", "0.0005", "0.001", "0.005", "0.01", "0.05", "0.1", "0.3", "0.5"]
    sigs = np.array([float(s) for s in sigs_str])

    # ---- Shared horizontal top legend across a & b ----
    leg_methods = [
        ("ManiRoute", CRIMSON, "-", "*", 5.4, 1.7),
        ("HNSW-Pre", NAVY, "-", "s", 3.6, 1.15),
        ("IVF-Pre", SLATE_BLUE, "--", "^", 3.6, 1.0),
        ("ACORN-g", TEAL, "-.", "D", 3.2, 0.95),
        ("UNG-Hyb", OLIVE, ":", "o", 3.2, 0.95),
        ("iRange", PLUM, "--", "P", 3.2, 0.85),
        ("HNSW-Post", OCHRE, "-", "+", 3.8, 0.85),
        ("Exact-SIMD", PALE_STEEL, ":", None, 0.0, 0.9),
    ]
    handles = [
        mlines.Line2D([], [], color=c, ls=ls, marker=mk if mk else "",
                      markersize=ms, lw=lw, label=lbl)
        for lbl, c, ls, mk, ms, lw in leg_methods
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.495, 0.992),
        ncol=8, frameon=False, fontsize=6.0, handlelength=1.45,
        columnspacing=0.95, handletextpad=0.35,
    )

    # ---- Panel a Top: Selectivity Cliff QPS ----
    for x0, x1, col, lbl, lx in [
        (7e-5, 8e-3, NAVY, "Path-0", 7.5e-4),
        (8e-3, 8e-2, OCHRE, "Path-1", 2.5e-2),
        (8e-2, 7.5e-1, CRIMSON, "Path-2", 2.4e-1),
    ]:
        ax1_top.axvspan(x0, x1, facecolor=col, alpha=0.04, edgecolor="none", lw=0, zorder=0)
        ax1_top.text(lx, 18500, lbl, fontsize=5.6, color=MUTED_INK, ha="center", va="top")

    add_y_grid(ax1_top)
    plot_order = [
        ("Exact-SIMD", ":", None, 0.85, 3.0),
        ("HNSW-PostFilter", "-", "+", 0.85, 3.2),
        ("UNG-Hybrid", ":", "o", 0.95, 3.0),
        ("ACORN-gamma", "-.", "D", 0.95, 3.0),
        ("FAISS-IVF-PreFilter", "--", "^", 1.0, 3.0),
        ("HNSW-PreFilter", "-", "s", 1.15, 3.2),
        ("ManiRoute", "-", "*", 1.7, 5.2),
    ]
    for m, ls, mk, lw, ms in plot_order:
        ys = [e2[s][m]["qps"] for s in sigs_str]
        ax1_top.plot(
            sigs, ys, color=PALETTE[m], linestyle=ls, marker=mk if mk else None,
            linewidth=lw, markersize=ms, zorder=6 if m == "ManiRoute" else 4,
        )

    # Annotate 64.9x cliff on HNSW-PreFilter (3464 -> 53.4) with crisp thin dimension arrow
    hp_start = e2["0.0001"]["HNSW-PreFilter"]["qps"]  # 3464.1
    hp_end = e2["0.5"]["HNSW-PreFilter"]["qps"]       # 53.4
    ax1_top.annotate(
        "", xy=(0.47, hp_end * 1.12), xytext=(1.2e-4, hp_start * 0.92),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.65, shrinkA=2, shrinkB=2, mutation_scale=7),
        zorder=7,
    )
    ax1_top.text(
        1.1e-3, 56, "64.9x cliff", fontsize=5.8, fontweight="bold",
        color=NAVY, ha="left", va="center", zorder=7,
    )

    # Annotate 12.6x speedup bracket at sigma = 0.3 (MR 606.0 vs HP 48.0)
    mr_03 = e2["0.3"]["ManiRoute"]["qps"]
    hp_03 = e2["0.3"]["HNSW-PreFilter"]["qps"]
    bx = 0.30
    ax1_top.plot([bx * 0.85, bx, bx, bx * 0.85], [hp_03 * 1.08, hp_03 * 1.08, mr_03 * 0.92, mr_03 * 0.92],
                 color=CRIMSON, lw=0.75, zorder=7)
    ax1_top.text(
        bx * 0.65, 220, f"{mr_03/hp_03:.1f}x", fontsize=5.9, fontweight="bold",
        color=CRIMSON, ha="right", va="center", zorder=7,
    )

    ax1_top.set_xscale("log")
    ax1_top.set_yscale("log")
    ax1_top.set_xlim(4.8e-5, 0.92)
    ax1_top.set_ylim(28, 28000)
    ax1_top.set_ylabel("QPS (log)", fontsize=6.8, labelpad=2.5)
    ax1_top.set_yticks([1e2, 1e3, 1e4])
    ax1_top.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax1_top.yaxis.set_minor_formatter(NullFormatter())
    ax1_top.tick_params(axis="x", labelbottom=False)
    ax1_top.tick_params(axis="y", labelsize=6.0)
    ax1_top.set_title("Selectivity Cliff (Overture-1M)", fontsize=6.9, pad=4, fontweight="bold")
    ax1_top.text(-0.14, 1.06, "a", transform=ax1_top.transAxes, fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    # ---- Panel a Bottom: E8d Stage-Latency % Stacked Micro-bars ----
    e8d_sigs_str = ["0.0001", "0.001", "0.01", "0.1", "0.5"]
    e8d_x = np.array([float(s) for s in e8d_sigs_str])
    # In log10 space bar width = 0.36 decades cleanly spaced
    for sx, s_str in zip(e8d_x, e8d_sigs_str):
        row = e8d[s_str]
        tot = row["total_us"]
        p_pr = 100.0 * (row["prune_us"] + row["router_us"]) / tot
        p_lt = 100.0 * row["lut_build_us"] / tot
        p_sr = 100.0 * (row["cand_search_us"] + row["rerank_us"]) / tot
        lx0 = 10 ** (np.log10(sx) - 0.18)
        lx1 = 10 ** (np.log10(sx) + 0.18)
        w = lx1 - lx0
        ax1_bot.bar(lx0, p_pr, width=w, align="edge", bottom=0, color=NAVY, edgecolor=INK, lw=0.3, zorder=3)
        ax1_bot.bar(lx0, p_lt, width=w, align="edge", bottom=p_pr, color=OCHRE, edgecolor=INK, lw=0.3, zorder=3)
        ax1_bot.bar(lx0, p_sr, width=w, align="edge", bottom=p_pr + p_lt, color=CRIMSON, edgecolor=INK, lw=0.3, zorder=3)
        lbl = f"{tot:.0f} µs" if tot < 1000 else f"{tot/1000:.2f} ms"
        ax1_bot.text(sx, 107, lbl, fontsize=5.2, color=INK, ha="center", va="bottom")

    ax1_bot.set_xscale("log")
    ax1_bot.set_xlim(4.8e-5, 0.92)
    ax1_bot.set_ylim(0, 136)
    ax1_bot.set_yticks([0, 50, 100])
    ax1_bot.tick_params(axis="both", labelsize=5.8)
    ax1_bot.set_ylabel("Stage %", fontsize=6.4, labelpad=2.5)
    ax1_bot.set_xlabel(r"Selectivity $\sigma$", fontsize=7.4, labelpad=2.0)
    ax1_bot.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5])
    ax1_bot.xaxis.set_major_formatter(FuncFormatter(fmt_sigma))
    ax1_bot.xaxis.set_minor_formatter(NullFormatter())

    # ---- Panel b Top: Recall@10 Stability & Failure Zone ----
    cutouts = [(2.5e-3, 0.85, 0.42, 0.505)]
    draw_hatched_zone(ax2_top, 4.8e-5, 0.92, 0.42, 0.90, n_lines=20, cutouts=cutouts)
    ax2_top.axhline(0.95, color=INK, linestyle="--", linewidth=0.7, zorder=2)
    ax2_top.text(7.5e-5, 0.906, "SLA = 0.95", fontsize=5.3, color=INK, ha="left", va="bottom", zorder=6)
    ax2_top.text(0.08, 0.436, "Failure Zone (<0.90)", fontsize=5.4, fontweight="bold",
                 color=CRIMSON, ha="center", va="bottom", zorder=6)
    add_y_grid(ax2_top)

    for m, ls, mk, lw, ms in [
        ("SeRF-2D", "-", "X", 0.85, 2.8),
        ("iRangeGraph-2D", "--", "P", 0.85, 2.8),
        ("UNG-Hybrid", ":", "o", 0.95, 2.9),
        ("ACORN-gamma", "-.", "D", 0.95, 2.9),
        ("HNSW-PreFilter", "-", "s", 1.1, 3.0),
        ("ManiRoute", "-", "*", 1.7, 5.2),
    ]:
        ys = [e2[s][m]["recall10"] for s in sigs_str]
        ax2_top.plot(sigs, ys, color=PALETTE[m], linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                     zorder=6 if m == "ManiRoute" else 4)

    ax2_top.set_xscale("log")
    ax2_top.set_xlim(4.8e-5, 0.92)
    ax2_top.set_ylim(0.42, 1.045)
    ax2_top.set_yticks([0.5, 0.7, 0.85, 1.0])
    ax2_top.tick_params(axis="x", labelbottom=False)
    ax2_top.tick_params(axis="y", labelsize=6.0)
    ax2_top.set_ylabel("Recall@10", fontsize=6.8, labelpad=2.5)
    ax2_top.set_title("Recall Stability & Tail p99", fontsize=6.9, pad=4, fontweight="bold")
    ax2_top.text(-0.14, 1.06, "b", transform=ax2_top.transAxes, fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    # ---- Panel b Bottom: p99 Latency (ms) ----
    add_y_grid(ax2_bot)
    for m, ls, mk, lw, ms in [
        ("FAISS-IVF-PreFilter", "--", "^", 0.95, 2.8),
        ("HNSW-PreFilter", "-", "s", 1.15, 3.0),
        ("ManiRoute", "-", "*", 1.65, 5.0),
    ]:
        ys = [e2[s][m]["p99_ms"] for s in sigs_str]
        ax2_bot.plot(sigs, ys, color=PALETTE[m], linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                     zorder=6 if m == "ManiRoute" else 4)

    ax2_bot.text(0.24, 130, "72.8 ms", fontsize=5.4, fontweight="bold", color=NAVY, ha="center", va="bottom")
    ax2_bot.text(0.42, 2.1, "4.7 ms", fontsize=5.4, fontweight="bold", color=CRIMSON, ha="right", va="top")

    ax2_bot.set_xscale("log")
    ax2_bot.set_yscale("log")
    ax2_bot.set_xlim(4.8e-5, 0.92)
    ax2_bot.set_ylim(0.28, 320)
    ax2_bot.set_yticks([1, 10, 100])
    ax2_bot.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax2_bot.yaxis.set_minor_formatter(NullFormatter())
    ax2_bot.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 0.5])
    ax2_bot.xaxis.set_major_formatter(FuncFormatter(fmt_sigma))
    ax2_bot.xaxis.set_minor_formatter(NullFormatter())
    ax2_bot.tick_params(axis="both", labelsize=5.8)
    ax2_bot.set_ylabel("p99 (ms)", fontsize=6.4, labelpad=2.5)
    ax2_bot.set_xlabel(r"Selectivity $\sigma$", fontsize=7.4, labelpad=2.0)

    # ---- Panel c: 8-Corpus Landscape Dual-Ring Glyphs ----
    short_names = {
        "Overture-Places-2026-1M": "Overture",
        "ChinaJobs-2026-1M": "ChinaJobs",
        "ChinaPatents-2025-1M": "ChinaPatents",
        "ChinaCMAB-2025-1M": "ChinaCMAB",
        "GlobalCities-2026-1M": "GlobalCities",
        "GeoNames-2026-1M": "GeoNames",
        "YFCC-Filtered-1M": "YFCC-1M",
        "SIFT1M-GeoCorr": "SIFT1M",
    }
    rows_c = []
    for ds, d in e1.items():
        nmi_s = d["mi"]["nmi_vec_spatial"]
        nmi_h = d["mi"]["nmi_vec_tax"]
        mr = d["methods"]["ManiRoute"]
        hp = d["methods"]["HNSW-PreFilter"]
        spd = interp_qps_at_recall(mr["pareto"]) / interp_qps_at_recall(hp["pareto"])
        rows_c.append((ds, short_names[ds], nmi_s, nmi_h, mr["ram_mb"], mr["total_ram_mb"], spd))

    med_s = float(np.median([r[2] for r in rows_c]))
    med_h = float(np.median([r[3] for r in rows_c]))

    add_xy_grid(ax3)
    ax3.axvline(med_s, color="#94A3B8", linestyle=":", linewidth=0.65, zorder=1)
    ax3.axhline(med_h, color="#94A3B8", linestyle=":", linewidth=0.65, zorder=1)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "seq_speedup", ["#A8DADC", "#2A6F72", "#1D3557"]
    )
    norm = mcolors.Normalize(vmin=2.5, vmax=9.5)

    for ds, sname, xs, yh, core_mb, raw_mb, spd in rows_c:
        col = cmap(norm(spd))
        s_outer = 45.0 + (raw_mb / 2200.0) * 160.0
        s_inner = 12.0 + (core_mb / 2200.0) * 160.0
        ax3.scatter([xs], [yh], s=s_outer, facecolors=col, edgecolors=col, linewidths=0.55, alpha=0.28, zorder=3)
        ax3.scatter([xs], [yh], s=s_inner, facecolors=col, edgecolors=INK, linewidths=0.65, alpha=0.98, zorder=5)

    # Labels positioned strictly inside open [0.25 x 0.25] grid quadrants, clear of glyphs, gridlines, spines, and median crosshairs
    offsets = {
        "ChinaJobs":     (0.010, 0.345, "left"),
        "ChinaPatents":  (0.010, 0.125, "left"),
        "YFCC-1M":       (0.240, 0.082, "right"),
        "ChinaCMAB":     (0.478, 0.035, "right"),
        "SIFT1M":        (0.492, 0.135, "right"),
        "GlobalCities":  (0.242, 0.450, "right"),
        "GeoNames":      (0.492, 0.360, "right"),
        "Overture":      (0.492, 0.445, "right"),
    }
    for ds, sname, xs, yh, core_mb, raw_mb, spd in rows_c:
        tx, ty, ha = offsets[sname]
        ax3.annotate(
            sname, xy=(xs, yh), xytext=(tx, ty),
            fontsize=5.2, fontweight="bold", color=INK, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.45, shrinkA=5.0, shrinkB=5.5),
            zorder=7,
        )

    ax3.set_xlim(-0.025, 0.545)
    ax3.set_ylim(-0.020, 0.510)
    ax3.set_xticks([0.0, 0.25, 0.50])
    ax3.set_yticks([0.0, 0.25, 0.50])
    ax3.tick_params(axis="both", labelsize=5.8)
    ax3.set_xlabel(r"NMI($V; S$)", fontsize=7.4, labelpad=2.0)
    ax3.set_ylabel(r"NMI($V; H$)", fontsize=7.4, labelpad=2.0)
    ax3.set_title("8-Corpus NMI Landscape", fontsize=6.9, pad=4, fontweight="bold")
    fig.canvas.draw()
    disp_y_top = ax1_top.transAxes.transform((0.0, 1.06))[1]
    ax3_top_y = ax3.transAxes.inverted().transform((0.0, disp_y_top))[1]
    ax3.text(-0.16, ax3_top_y, "c", transform=ax3.transAxes, fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax3)
    cbar.outline.set_linewidth(0.55)
    cbar.outline.set_edgecolor(INK)
    cbar.ax.tick_params(labelsize=5.5, width=0.5, length=2.0, pad=1.5)
    cbar.set_label("Speedup (x HNSW-Pre)", fontsize=6.0, labelpad=2.5)

    require_matplotlib_panel_alignment(fig, strict=True, exclude_axes=[cax3])
    save_all(fig, "fig1_selectivity_motivation")
    print("[Fig 1] Generated cleanly + strict panel alignment passed.")


# ---------------------------------------------------------------------------
# FIGURE 2: Neural-to-Systems Co-Design Architecture Blueprint
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    fig = plt.figure(figsize=(7.20, 4.54), layout="none")
    ax = fig.add_axes([0.005, 0.005, 0.990, 0.990])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 63.0)
    ax.axis("off")

    # Helper to convert canvas (x, y) coordinates to figure fraction [0, 1]
    def c2f_rect(cx: float, cy: float, cw_r: float, ch_r: float) -> list[float]:
        return [
            0.005 + 0.990 * (cx / 100.0),
            0.005 + 0.990 * (cy / 63.0),
            0.990 * (cw_r / 100.0),
            0.990 * (ch_r / 63.0),
        ]

    # Outer Zone Frames (pure crisp white canvas, hairline rectilinear borders, zero shadows)
    sharp_box(ax, 0.6, 32.8, 46.8, 29.6, fc="#FFFFFF", ec=INK, lw=0.75, zorder=1)
    sharp_box(ax, 48.6, 32.8, 50.8, 29.6, fc="#FFFFFF", ec=INK, lw=0.75, zorder=1)
    sharp_box(ax, 0.6, 0.6, 63.8, 27.4, fc="#FFFFFF", ec=INK, lw=0.75, zorder=1)
    sharp_box(ax, 65.6, 0.6, 33.8, 27.4, fc="#FFFFFF", ec=INK, lw=0.75, zorder=1)

    for zx, zw, zy, tag, title in [
        (0.6, 46.8, 59.8, "a", "Product-Manifold Cross-Modal Encoder (Offline GPU, Alg. 1)"),
        (48.6, 50.8, 59.8, "b", "Neural-Index Co-Design (DOT-HP, PC-RVQ & NSB-GNN)"),
        (0.6, 63.8, 25.4, "c", "Online Zero-PyTorch Numba-LLVM / AVX2 Engine (Alg. 2)"),
        (65.6, 33.8, 25.4, "d", "Cache/RAM Tiers & Dispatch Profile (E8)"),
    ]:
        sharp_box(ax, zx, zy, zw, 2.6, fc="#F1F5F9", ec=INK, lw=0.65, zorder=2)
        ax.text(zx + 1.0, zy + 1.30, tag, fontsize=8.8, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        ax.text(zx + 3.2, zy + 1.30, title, fontsize=5.85, fontweight="bold", color=INK, va="center", ha="left", zorder=4)

    # =======================================================================
    # ZONE a: Product-Manifold Factor Spaces + Exposed SwiGLU + 144-D Output
    # =======================================================================
    # 1. Spherical Spatio-Temporal Manifold (S^48) + Multi-Scale Fourier Box
    scx, scy, sr = 5.2, 54.4, 3.05
    for r_sh, f_sh in [(sr, "#F8FAFC"), (sr * 0.72, "#F1F5F9"), (sr * 0.44, "#E8EEF5")]:
        ax.add_patch(patches.Circle((scx, scy), r_sh, facecolor=f_sh, edgecolor="none", zorder=2))
    ax.add_patch(patches.Circle((scx, scy), sr, facecolor="none", edgecolor=NAVY, lw=0.8, zorder=3.5))
    for ell_h in [0.95, 2.0]:
        ax.add_patch(patches.Ellipse((scx, scy), 2 * sr, ell_h, facecolor="none", edgecolor=SLATE_BLUE, lw=0.45, ls="--", zorder=3))
    for ell_w in [1.05, 2.6]:
        ax.add_patch(patches.Ellipse((scx, scy), ell_w, 2 * sr, facecolor="none", edgecolor=SLATE_BLUE, lw=0.45, ls="--", zorder=3))
    ang = np.linspace(-0.22 * np.pi, 0.78 * np.pi, 50)
    ax.plot(scx + 0.84 * sr * np.cos(ang), scy + 0.56 * sr * np.sin(ang), color=CRIMSON, lw=0.85, zorder=4)
    # Miniature tangent patch T_p S on upper-right meridian
    tp_poly = patches.Polygon([(scx + 1.0, scy + 1.65), (scx + 2.45, scy + 2.0), (scx + 2.1, scy + 1.05), (scx + 0.65, scy + 0.70)],
                              closed=True, facecolor="#FDF2F4", edgecolor=CRIMSON, lw=0.45, alpha=0.85, zorder=4.2)
    ax.add_patch(tp_poly)
    for th in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        ax.plot([scx + (sr - 0.28) * np.cos(th), scx + (sr + 0.28) * np.cos(th)],
                [scy + (sr - 0.28) * np.sin(th), scy + (sr + 0.28) * np.sin(th)],
                color=NAVY, lw=0.5, zorder=4)

    # Stacked Multi-Scale Fourier Wave Glyph box
    sharp_box(ax, 9.1, 51.35, 5.7, 6.1, fc="#F8FAFC", ec=NAVY, lw=0.55, zorder=2.5)
    ax.text(11.95, 56.55, "91D → 48D", fontsize=5.15, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    tx_w = np.linspace(9.5, 14.4, 80)
    for y_w, freq_w, col_w in [(54.8, 1.5, NAVY), (53.45, 3.3, SLATE_BLUE), (52.1, 6.2, CRIMSON)]:
        ys_w = y_w + 0.42 * np.sin(freq_w * (tx_w - 9.5) * np.pi / 2.45)
        ax.plot(tx_w, ys_w, color=col_w, lw=0.75, zorder=4)
    ax.text(8.1, 49.45, r"$\mathcal{S}^{48}$ Fourier", fontsize=7.35, fontweight="bold", color=NAVY, ha="center", va="center")
    ax.text(8.1, 47.65, "12 geo + 8 time freq", fontsize=5.15, color=MUTED_INK, ha="center", va="center")

    # 2. Poincare Ball Taxonomy Manifold (B^32) + Entailment Cone + Exp-Map Card
    pcx, pcy, pr = 19.6, 54.4, 3.05
    for r_h, f_h in [(pr, "#E6F1F1"), (pr * 0.72, "#EDF6F6"), (pr * 0.42, "#F6FBFB")]:
        ax.add_patch(patches.Circle((pcx, pcy), r_h, facecolor=f_h, edgecolor="none", zorder=2))
    ax.add_patch(patches.Circle((pcx, pcy), pr, facecolor="none", edgecolor=TEAL, lw=0.8, zorder=3.5))
    # Shaded hyperbolic entailment-cone wedge illustrating radial hierarchy growth
    ax.add_patch(patches.Wedge((pcx, pcy), pr * 0.94, 15, 72, facecolor=CRIMSON, alpha=0.11, edgecolor="none", zorder=2.6))
    for a0 in [0.15, 1.72, 3.29, 4.86]:
        arc_t = np.linspace(a0 - 0.85, a0 + 0.85, 40)
        cx_a, cy_a = pcx + (pr * 1.42) * np.cos(a0), pcy + (pr * 1.42) * np.sin(a0)
        r_a = pr * 1.01
        pts_a = np.column_stack([cx_a + r_a * np.cos(arc_t + np.pi), cy_a + r_a * np.sin(arc_t + np.pi)])
        inside = np.hypot(pts_a[:, 0] - pcx, pts_a[:, 1] - pcy) <= pr - 0.08
        if np.any(inside):
            ax.plot(pts_a[inside, 0], pts_a[inside, 1], color="#9CC4C5", lw=0.45, zorder=2.8)
    ax.scatter([pcx], [pcy], s=14, color=NAVY, edgecolor=INK, lw=0.4, zorder=5)
    for idx_l, a1 in enumerate([0.68, 2.65, 4.68]):
        x1, y1 = pcx + 1.32 * np.cos(a1), pcy + 1.32 * np.sin(a1)
        ax.plot([pcx, x1], [pcy, y1], color=INK, lw=0.55, zorder=4)
        ax.scatter([x1], [y1], s=12, color=TEAL, edgecolor=INK, lw=0.4, zorder=5)
        for da in [-0.34, 0.34]:
            a2 = a1 + da
            x2, y2 = pcx + 2.45 * np.cos(a2), pcy + 2.45 * np.sin(a2)
            ax.plot([x1, x2], [y1, y2], color=MUTED_INK, lw=0.45, zorder=4)
            ax.scatter([x2], [y2], s=9, color=CRIMSON if idx_l == 0 else OCHRE, edgecolor=INK, lw=0.35, zorder=5)

    sharp_box(ax, 23.4, 51.35, 7.1, 6.1, fc="#F5FAFA", ec=TEAL, lw=0.55, zorder=2.5)
    ax.text(26.95, 56.30, "Path (ℓ1,ℓ2,ℓ3)", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(26.95, 54.35, r"$\exp_0^c(v)$", fontsize=7.4, color=TEAL, ha="center", va="center", zorder=4)
    ax.text(26.95, 52.35, "cone +0.05", fontsize=5.15, color=MUTED_INK, ha="center", va="center", zorder=4)
    ax.text(23.1, 49.45, r"$\mathbb{B}_c^{32}$ Hyperbolic", fontsize=7.35, fontweight="bold", color=TEAL, ha="center", va="center")
    ax.text(23.1, 47.65, "Entailment (c=1.0)", fontsize=5.15, color=MUTED_INK, ha="center", va="center")

    # 3. Modality Projections & Tokenization Card (top-right Zone a)
    sharp_box(ax, 31.4, 47.2, 15.2, 11.7, fc="#F8FAFC", ec=INK, lw=0.6, zorder=2)
    sharp_box(ax, 31.4, 56.85, 15.2, 2.05, fc="#E2E8F0", ec=INK, lw=0.55, zorder=2.5)
    ax.text(39.0, 57.88, "Token Align → 64D", fontsize=5.35, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    tok_specs = [
        (54.75, "#FCEBEF", CRIMSON, "[CLS] Token", CRIMSON, False),
        (52.50, "#FFFFFF", INK, r"$x_i \to W_x x_i$", INK, True),
        (50.25, "#E8EEF5", NAVY, r"$s_i \to W_s s_i$", NAVY, True),
        (48.00, "#E6F1F1", TEAL, r"$z_{\mathrm{tan}} \to W_h$", TEAL, True),
    ]
    for ty0, tfc, tec, ttxt, tcol, is_math in tok_specs:
        sharp_box(ax, 32.3, ty0, 13.4, 1.75, fc=tfc, ec=tec, lw=0.5, zorder=3)
        ax.text(39.0, ty0 + 0.875, ttxt, fontsize=7.25 if is_math else 5.2, fontweight="bold", color=tcol,
                ha="center", va="center", zorder=4)

    # 4. Exposed 3x Pre-Norm 4H-SwiGLU Transformer Stack (exposed L-polygons only so zero fill edges sit behind inner text!)
    for step, fc_t in [(2, "#DCE3EC"), (1, "#EDF1F6")]:
        dx, dy = step * 0.75, step * 0.65
        px, py = (step - 1) * 0.75, (step - 1) * 0.65
        fx0, fy0, fw0, fh0 = 1.6, 37.5, 31.8, 6.7
        l_poly = patches.Polygon([
            (fx0 + dx, fy0 + py + fh0), (fx0 + px + fw0, fy0 + py + fh0),
            (fx0 + px + fw0, fy0 + dy), (fx0 + dx + fw0, fy0 + dy),
            (fx0 + dx + fw0, fy0 + dy + fh0), (fx0 + dx, fy0 + dy + fh0),
        ], closed=True, facecolor=fc_t, edgecolor=INK, lw=0.52, zorder=2.2 + (2 - step) * 0.2)
        ax.add_patch(l_poly)
    sharp_box(ax, 1.6, 37.5, 31.8, 6.7, fc="#FFFFFF", ec=INK, lw=0.68, zorder=3)
    sharp_box(ax, 1.6, 42.35, 31.8, 1.85, fc="#F1F5F9", ec=INK, lw=0.55, zorder=3.5)
    ax.text(16.0, 43.27, "Pre-Norm 4H-SwiGLU Block (+ Type Emb.)", fontsize=5.35, fontweight="bold", color=INK,
            ha="center", va="center", zorder=4.5)
    sharp_box(ax, 30.2, 42.55, 2.8, 1.45, fc=NAVY, ec=NAVY, lw=0.4, zorder=4)
    ax.text(31.6, 43.27, "x3", fontsize=5.2, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=4.5)

    # Internal transformer anatomy (clear y = 37.95 .. 40.95; dashed residual arcs cleanly above at y = 41.70)
    sharp_box(ax, 2.2, 37.95, 3.8, 2.95, fc="#F1F5F9", ec=INK, lw=0.48, zorder=4)
    ax.text(4.1, 39.42, "LN", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(6.0, 39.42), (6.75, 39.42)], color=INK, lw=0.55, head_len=0.55, head_w=0.3, zorder=4.5)

    # 4H Attention box with 4x4 colored score grid on right side
    sharp_box(ax, 6.85, 37.95, 7.25, 2.95, fc="#FFFFFF", ec=NAVY, lw=0.52, zorder=4)
    ax.text(8.65, 39.42, "4H\nAttn", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.22, zorder=5)
    att_cols = [
        [NAVY, "#B6C8DB", "#E2E8F0", "#F1F5F9"],
        ["#CBD5E1", TEAL, "#A7CED0", "#E2E8F0"],
        ["#E2E8F0", "#A7CED0", CRIMSON, "#EFCAD1"],
        ["#F1F5F9", "#CBD5E1", "#E2E8F0", NAVY],
    ]
    for ar in range(4):
        for ac in range(4):
            sharp_box(ax, 11.65 + ac * 0.50, 38.42 + (3 - ar) * 0.50, 0.48, 0.48, fc=att_cols[ar][ac], ec="#FFFFFF", lw=0.2, zorder=4.5)
    ortho_arrow(ax, [(14.1, 39.42), (14.65, 39.42)], color=INK, lw=0.55, head_len=0.55, head_w=0.3, zorder=4.5)

    # Residual Circle 1 + clean upper skip arc
    ax.add_patch(patches.Circle((15.45, 39.42), 0.75, facecolor="#FFFFFF", edgecolor=INK, lw=0.55, zorder=4.5))
    ax.text(15.45, 39.42, "+", fontsize=6.0, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(2.0, 40.90), (2.0, 41.72), (15.45, 41.72), (15.45, 40.20)],
                color=NAVY, lw=0.55, ls="--", head_len=0.45, head_w=0.25, zorder=4.8)

    ortho_arrow(ax, [(16.22, 39.42), (17.05, 39.42)], color=INK, lw=0.55, head_len=0.55, head_w=0.3, zorder=4.5)
    sharp_box(ax, 17.15, 37.95, 3.7, 2.95, fc="#F1F5F9", ec=INK, lw=0.48, zorder=4)
    ax.text(19.0, 39.42, "LN", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(20.85, 39.42), (21.65, 39.42)], color=INK, lw=0.55, head_len=0.55, head_w=0.3, zorder=4.5)

    sharp_box(ax, 21.75, 37.95, 7.3, 2.95, fc="#FDF2F4", ec=CRIMSON, lw=0.55, zorder=4)
    ax.text(25.4, 40.15, "SwiGLU", fontsize=5.15, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    ax.text(25.4, 38.90, "SiLU × W", fontsize=5.05, color=INK, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(29.05, 39.42), (29.8, 39.42)], color=INK, lw=0.55, head_len=0.55, head_w=0.3, zorder=4.5)

    # Residual Circle 2 + clean upper skip arc
    ax.add_patch(patches.Circle((30.65, 39.42), 0.75, facecolor="#FFFFFF", edgecolor=INK, lw=0.55, zorder=4.5))
    ax.text(30.65, 39.42, "+", fontsize=6.0, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(16.55, 39.42), (16.55, 41.72), (30.65, 41.72), (30.65, 40.20)],
                color=CRIMSON, lw=0.55, ls="--", head_len=0.45, head_w=0.25, zorder=4.8)

    # Clean non-crossing routing from top 3 modules into Transformer
    ortho_arrow(ax, [(8.1, 46.8), (8.1, 45.2)], color=NAVY, lw=0.65, head_len=0.65, head_w=0.35, zorder=5)
    ortho_arrow(ax, [(23.1, 46.8), (23.1, 45.2)], color=TEAL, lw=0.65, head_len=0.65, head_w=0.35, zorder=5)
    ortho_arrow(ax, [(35.8, 47.2), (35.8, 45.75), (30.8, 45.75), (30.8, 45.2)],
                color=INK, lw=0.65, head_len=0.65, head_w=0.35, zorder=5)

    # 144-D Product-Manifold Output Tensor z_i (right of Transformer)
    z_x, z_y, z_w = 37.8, 37.5, 8.8
    ax.text(40.9, 45.7, r"144-D $z_i$", fontsize=7.4, fontweight="bold", color=CRIMSON, ha="center", va="center")
    sharp_box(ax, z_x, z_y + 4.8, z_w, 2.4, fc="#E8EEF5", ec=NAVY, lw=0.6, zorder=4)
    sharp_box(ax, z_x, z_y + 2.4, z_w, 2.4, fc="#E6F1F1", ec=TEAL, lw=0.6, zorder=4)
    sharp_box(ax, z_x, z_y, z_w, 2.4, fc="#FCEBEF", ec=CRIMSON, lw=0.65, zorder=4)
    ax.text(z_x + z_w / 2, z_y + 6.0, r"$\mathcal{S}^{48}$ (48)", fontsize=7.25, color=NAVY, ha="center", va="center", zorder=5)
    ax.text(z_x + z_w / 2, z_y + 3.6, r"$\mathbb{B}_c^{32}$ (32)", fontsize=7.25, color=TEAL, ha="center", va="center", zorder=5)
    ax.text(z_x + z_w / 2, z_y + 1.2, r"$\mathbb{R}^{64}$ (64)", fontsize=7.25, color=CRIMSON, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(34.9, 39.8), (37.7, 39.8)], color=CRIMSON, lw=0.8, head_len=0.75, head_w=0.4, zorder=5)
    # Outer dashed anchor skip strictly to the right of '144-D z_i' label!
    ortho_arrow(ax, [(45.2, 47.2), (45.2, 44.85)],
                color=NAVY, lw=0.6, ls="--", head_len=0.6, head_w=0.32, zorder=5)

    # Multi-Task Loss Strip + AdamW Badge (exact Alg. 1 coefficients)
    sharp_box(ax, 1.4, 33.6, 45.2, 2.85, fc="#F8FAFC", ec="#CBD5E1", lw=0.55, zorder=2.5)
    ax.text(19.2, 35.02,
            r"$\mathcal{L} = \mathcal{L}_{\mathrm{rec}} + 0.5\,\mathcal{L}_{\mathrm{struct}} + 0.15\,\mathcal{L}_{\mathrm{hier}}$",
            fontsize=7.35, color=INK, ha="center", va="center", zorder=4)
    sharp_box(ax, 36.6, 34.05, 9.3, 1.95, fc="#E8EEF5", ec=NAVY, lw=0.5, zorder=3)
    ax.text(41.25, 35.02, "AdamW (160K)", fontsize=5.15, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)

    # Gutter Fan-Out from Zone a to all 3 Sub-cards in Zone b (terminate cleanly at 49.5 border)
    ortho_arrow(ax, [(46.6, 41.1), (48.0, 41.1), (48.0, 55.0), (49.5, 55.0)], color=INK, lw=0.7, head_len=0.65, head_w=0.35, zorder=5)
    ortho_arrow(ax, [(48.0, 46.1), (49.5, 46.1)], color=INK, lw=0.7, head_len=0.65, head_w=0.35, zorder=5)
    ortho_arrow(ax, [(48.0, 37.3), (49.5, 37.3)], color=INK, lw=0.7, head_len=0.65, head_w=0.35, zorder=5)

    # =======================================================================
    # ZONE b: Neural-Index Co-Design (DOT-HP, PC-RVQ & NSB-GNN + Theorems)
    # =======================================================================
    # Sub-card 1: 2-Level DOT-HP Partitioner (y = 51.0 .. 59.1)
    sharp_box(ax, 49.5, 51.0, 49.1, 8.1, fc="#FFFFFF", ec=NAVY, lw=0.65, zorder=2)
    sharp_box(ax, 49.5, 51.0, 0.55, 8.1, fc=NAVY, ec=NAVY, lw=0.4, zorder=2.5)
    ax.text(50.7, 58.2, "1. 2-Level DOT-HP Partitioner (Block-Centered Log-Sinkhorn OT)",
            fontsize=5.6, fontweight="bold", color=NAVY, va="center", zorder=4)

    # Cone -> Centered Dispersion mini-glyph
    sharp_box(ax, 50.7, 51.6, 8.2, 5.7, fc="#F8FAFC", ec=INK, lw=0.5, zorder=3)
    ax.text(54.8, 56.55, "Cone → Center", fontsize=5.05, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    # Uncentered cone (4 narrow rays)
    for da_r in [-0.14, -0.04, 0.05, 0.14]:
        ax.plot([51.4, 51.4 + 2.2 * np.cos(0.42 + da_r)], [53.45, 53.45 + 2.2 * np.sin(0.42 + da_r)], color=SLATE_BLUE, lw=0.6, zorder=4)
    ortho_arrow(ax, [(53.9, 54.25), (55.0, 54.25)], color=CRIMSON, lw=0.55, head_len=0.45, head_w=0.25, zorder=4.5)
    # Centered dispersion (4 broad rays)
    for ang_c in [0.35, 1.8, 3.4, 5.1]:
        ax.plot([56.7, 56.7 + 1.2 * np.cos(ang_c)], [54.25, 54.25 + 1.2 * np.sin(ang_c)], color=NAVY, lw=0.6, zorder=4)
    ax.text(54.8, 52.15, "w=(1,.15,.25)", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)

    ortho_arrow(ax, [(58.9, 54.4), (59.8, 54.4)], color=NAVY, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # L1 Spatial KD-tree
    sharp_box(ax, 59.9, 51.6, 6.1, 4.4, fc="#F8FAFC", ec=INK, lw=0.5, zorder=3)
    for gx in [61.8, 63.9]:
        ax.plot([gx, gx], [51.6, 56.0], color=STEEL, lw=0.5, zorder=4)
    ax.plot([59.9, 61.8], [53.5, 53.5], color=STEEL, lw=0.5, zorder=4)
    ax.plot([61.8, 66.0], [54.2, 54.2], color=STEEL, lw=0.5, zorder=4)
    ax.text(62.95, 56.7, "L1 KD-Tree", fontsize=5.05, color=MUTED_INK, ha="center", va="center")

    ortho_arrow(ax, [(66.0, 53.8), (67.0, 53.8)], color=NAVY, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # L2 Clipped Voronoi OT Cells
    vx0, vy0, vw, vh = 67.1, 51.6, 7.1, 4.4
    sharp_box(ax, vx0, vy0, vw, vh, fc="#FFFFFF", ec=INK, lw=0.5, zorder=3)
    pts_v = np.array([
        [68.4, 52.6], [70.7, 52.5], [73.0, 52.7],
        [68.5, 54.8], [70.8, 54.7], [73.0, 54.9],
        [vx0 - 6, vy0 + 2.2], [vx0 + vw + 6, vy0 + 2.2],
        [vx0 + 3.6, vy0 - 6], [vx0 + 3.6, vy0 + vh + 6],
    ])
    vor = Voronoi(pts_v)
    vor_cols = ["#E8EEF5", "#E6F1F1", "#FBF3E6", "#EDF3F6", "#F7ECEF", "#EEF2F7"]
    for idx_r, reg_i in enumerate(vor.point_region[:6]):
        verts = [tuple(vor.vertices[v]) for v in vor.regions[reg_i] if v >= 0]
        cverts = clip_poly_rect(verts, vx0, vy0, vx0 + vw, vy0 + vh)
        if len(cverts) >= 3:
            ax.add_patch(patches.Polygon(cverts, closed=True, facecolor=vor_cols[idx_r % len(vor_cols)],
                                         edgecolor=NAVY, lw=0.45, zorder=3.5))
    ax.scatter(pts_v[:6, 0], pts_v[:6, 1], s=5.0, color=INK, zorder=4)
    ax.text(70.7, 56.7, "L2 OT Cells", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center")

    ortho_arrow(ax, [(74.3, 53.8), (75.3, 53.8)], color=NAVY, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # Right DOT-HP formula + 4-part Bit-Layout Bar
    sharp_box(ax, 75.4, 54.45, 22.4, 2.85, fc="#F8FAFC", ec="#CBD5E1", lw=0.45, zorder=3)
    ax.text(86.6, 56.4, "OT Assign: argmax_j (<f,p_j> + ψ_j)", fontsize=5.15, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    ax.text(86.6, 55.1, "K=2048 | 12 Sinkhorn | CV 0.10–0.41", fontsize=5.05, color=INK, ha="center", va="center", zorder=4)
    bit_fields = [("24B MBR", 5.8, "#DCE3EC"), ("L1 u64", 5.4, "#E6F1F1"), ("1024b L2", 5.6, "#FBF3E6"), ("2048b L3", 5.6, "#FCEBEF")]
    bx_cur = 75.4
    for btxt, bw, bcol in bit_fields:
        sharp_box(ax, bx_cur, 51.6, bw, 2.4, fc=bcol, ec=INK, lw=0.5, zorder=3)
        ax.text(bx_cur + bw / 2, 52.8, btxt, fontsize=5.05, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        bx_cur += bw

    # Sub-card 2: Conditional OPQ + Rank-R FiLM PC-RVQ + Theorem 4.1 (y = 42.1 .. 50.2)
    sharp_box(ax, 49.5, 42.1, 49.1, 8.1, fc="#FFFFFF", ec=CRIMSON, lw=0.65, zorder=2)
    sharp_box(ax, 49.5, 42.1, 0.55, 8.1, fc=CRIMSON, ec=CRIMSON, lw=0.4, zorder=2.5)
    ax.text(50.7, 49.3, "2. Conditional OPQ + Rank-R FiLM PC-RVQ",
            fontsize=5.6, fontweight="bold", color=CRIMSON, va="center", zorder=4)

    sharp_box(ax, 50.7, 42.7, 10.1, 5.7, fc="#F8FAFC", ec=INK, lw=0.5, zorder=3)
    ax.text(55.75, 47.4, "Tier-Bal. OPQ", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(55.75, 45.45, r"$Q_{\mathrm{rot}}\in\{I,Q\}$", fontsize=7.25, color=NAVY, ha="center", va="center", zorder=4)
    ax.text(55.75, 43.45, "Min-MSE + STE", fontsize=5.05, color=MUTED_INK, ha="center", va="center", zorder=4)

    ortho_arrow(ax, [(60.8, 45.5), (61.8, 45.5)], color=CRIMSON, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # Shared 4x5 RVQ codebook + 3 Rank-R FiLM basis columns
    hm_x, hm_y, cw_h, ch_h = 61.9, 42.85, 1.25, 1.0
    hm_vals = np.array([
        [0.85, 0.25, 0.65, 0.90, 0.30],
        [0.40, 0.92, 0.35, 0.20, 0.78],
        [0.75, 0.30, 0.88, 0.55, 0.18],
        [0.20, 0.70, 0.45, 0.82, 0.95],
    ])
    hm_cmap = mcolors.LinearSegmentedColormap.from_list("rvq_hm", ["#E8EEF5", TEAL, CRIMSON])
    for r_i in range(4):
        for c_i in range(5):
            sharp_box(ax, hm_x + c_i * cw_h, hm_y + r_i * ch_h, cw_h, ch_h,
                      fc=mcolors.to_hex(hm_cmap(hm_vals[r_i, c_i])), ec="#FFFFFF", lw=0.28, zorder=3)
    sharp_box(ax, hm_x, hm_y, 5 * cw_h, 4 * ch_h, fc="none", ec=INK, lw=0.5, zorder=4)
    ax.text(hm_x + 2.5 * cw_h, 47.65, "Shared C_m", fontsize=5.05, fontweight="bold", color=INK, ha="center", va="center")

    for f_i, f_col in enumerate([NAVY, TEAL, CRIMSON]):
        fx_b = 69.25 + f_i * 1.45
        sharp_box(ax, fx_b, 42.85, 1.0, 4.0, fc=f_col, ec=INK, lw=0.4, alpha=0.82, zorder=3)
    ax.text(71.2, 47.65, "R=3 FiLM", fontsize=5.05, fontweight="bold", color=CRIMSON, ha="center", va="center")

    ortho_arrow(ax, [(73.5, 45.5), (74.7, 45.5)], color=NAVY, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # Amber Query-Folding L2 LUT box + Theorem 4.1 Badge
    sharp_box(ax, 74.8, 45.65, 23.0, 2.75, fc="#FFFBEB", ec=OCHRE, lw=0.55, zorder=3)
    ax.text(86.3, 47.55, "L_base[0..R,m,k]: Folded Rank-R LUT", fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(86.3, 46.25, "64 KB L2 Resident | Err ≤ 6.0e-8 | 0 Cell CB", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)

    sharp_box(ax, 74.8, 42.6, 23.0, 2.7, fc="#FDF2F4", ec=CRIMSON, lw=0.55, zorder=3)
    ax.text(75.5, 43.95, "Thm 4.1:", fontsize=5.15, fontweight="bold", color=CRIMSON, ha="left", va="center", zorder=4)
    ax.text(89.5, 43.95, r"$D_{\mathrm{PC}}^{\star} \leq \eta_{\mathrm{rot}}\, 2^{-2I/D} D_{\mathrm{OPQ}}$",
            fontsize=7.35, color=INK, ha="center", va="center", zorder=4)

    # Sub-card 3: NSB-GNN Dual-Source Bridge Graph + Theorem 4.2 (y = 33.4 .. 41.2)
    sharp_box(ax, 49.5, 33.4, 49.1, 7.8, fc="#FFFFFF", ec=TEAL, lw=0.65, zorder=2)
    sharp_box(ax, 49.5, 33.4, 0.55, 7.8, fc=TEAL, ec=TEAL, lw=0.4, zorder=2.5)
    ax.text(50.7, 40.35, "3. NSB-GNN Dual-Source Bridge Graph (GPU 3–16s Build)",
            fontsize=5.6, fontweight="bold", color=TEAL, va="center", zorder=4)

    # Left 3-Pool GPU Candidates stack
    sharp_box(ax, 50.7, 33.9, 10.6, 5.65, fc="#F8FAFC", ec=INK, lw=0.5, zorder=3)
    ax.text(56.0, 38.9, "3-Pool Top-40", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    for py_b, p_fc, p_txt in [
        (37.05, "#E8EEF5", "A: Intra/Sib (96)"),
        (35.60, "#E6F1F1", "B: 4-Geo Regions"),
        (34.15, "#FBF3E6", "C: 16 Global"),
    ]:
        sharp_box(ax, 51.2, py_b, 9.6, 1.25, fc=p_fc, ec=INK, lw=0.4, zorder=3.5)
        ax.text(56.0, py_b + 0.625, p_txt, fontsize=5.05, color=INK, ha="center", va="center", zorder=4.5)

    ortho_arrow(ax, [(61.3, 36.7), (62.3, 36.7)], color=TEAL, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # Dual Cluster Rings + Bidirectional Bridge Arcs + Eq. (11)
    c1 = np.array([[63.0, 35.5], [65.3, 34.9], [67.0, 36.6], [64.7, 37.6]])
    c2 = np.array([[71.8, 35.5], [74.1, 34.9], [75.8, 36.6], [73.5, 37.6]])
    for pts_c, cc in [(c1, NAVY), (c2, TEAL)]:
        for i_n in range(4):
            j_n = (i_n + 1) % 4
            ax.plot([pts_c[i_n, 0], pts_c[j_n, 0]], [pts_c[i_n, 1], pts_c[j_n, 1]], color=INK, lw=0.55, zorder=3)
        ax.scatter(pts_c[:, 0], pts_c[:, 1], s=12, color=cc, edgecolor=INK, lw=0.4, zorder=4)
    for p0_b, p1_b, rad_b in [(c1[3], c2[3], -0.15), (c2[0], c1[2], -0.15)]:
        ax.annotate("", xy=tuple(p1_b), xytext=tuple(p0_b),
                    arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.8, ls="--", mutation_scale=6,
                                    connectionstyle=f"arc3,rad={rad_b}"), zorder=4.5)
    ax.text(69.4, 39.05, "EdgeUtilityGAT (m_b=12)", fontsize=5.05, fontweight="bold", color=CRIMSON, ha="center", va="center")
    ax.text(69.4, 34.0, "U = sim·p_box·p_tax·p_t", fontsize=5.05, fontweight="bold", color=INK, ha="center", va="center")

    ortho_arrow(ax, [(76.1, 36.7), (77.1, 36.7)], color=TEAL, lw=0.6, head_len=0.55, head_w=0.3, zorder=4.5)

    # Right CSR + Theorem 4.2 Badge
    sharp_box(ax, 77.2, 36.85, 20.6, 2.7, fc="#F8FAFC", ec=INK, lw=0.5, zorder=3)
    ax.text(87.5, 38.75, "CSR indptr: [0, 28, 56, ...]", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    ax.text(87.5, 37.55, "indices: [intra(16) | bridge(12)]", fontsize=5.05, color=TEAL, ha="center", va="center", zorder=4)

    sharp_box(ax, 77.2, 33.9, 20.6, 2.65, fc="#F2F8F8", ec=TEAL, lw=0.55, zorder=3)
    ax.text(77.9, 35.65, "Thm 4.2:", fontsize=5.05, fontweight="bold", color=TEAL, ha="left", va="center", zorder=4)
    ax.text(90.5, 35.65, r"$\lambda_{\mathrm{eff}}=n_c m_b p_{\mathrm{surv}}>1$", fontsize=7.25, color=INK, ha="center", va="center", zorder=4)
    ax.text(87.5, 34.45, "O(exp(−λ_eff)) isolation decay", fontsize=5.05, color=INK, ha="center", va="center", zorder=4)

    # =======================================================================
    # COMPILATION BARRIER & 5-PORT ZERO-PYTORCH COMPILED ARTIFACT BUS
    # =======================================================================
    # Split double-dashed barrier segments cleanly in gutters between pills (zero stroke crossings!)
    for bx_s, bx_e in [(0.6, 1.3), (17.7, 18.7), (33.5, 34.3), (50.5, 51.3), (68.0, 68.8), (82.9, 83.7), (98.7, 99.4)]:
        ax.plot([bx_s, bx_e], [30.7, 30.7], color=NAVY, lw=0.65, ls=(0, (3, 1.5)), zorder=3)
        ax.plot([bx_s, bx_e], [30.1, 30.1], color=NAVY, lw=0.65, ls=(0, (3, 1.5)), zorder=3)

    sharp_box(ax, 1.4, 29.2, 16.2, 2.45, fc=NAVY, ec=INK, lw=0.6, zorder=4)
    ax.text(9.5, 30.42, "GPU → LLVM (0 PyTorch)", fontsize=5.4, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)

    art_pills = [
        (18.8, 14.6, NAVY, "Contiguous V_ord"),
        (34.4, 16.0, NAVY, "24B MBR + u64 Masks"),
        (51.4, 16.5, CRIMSON, "Q_rot + 64 KB L_base"),
        (68.9, 13.9, TEAL, "NSB CSR Lists"),
        (83.8, 14.8, CRIMSON, "Inlined MLP + q_hat"),
    ]
    for ax_p, aw_p, ac_p, albl in art_pills:
        sharp_box(ax, ax_p, 29.2, aw_p, 2.45, fc="#FFFFFF", ec=ac_p, lw=0.55, zorder=4)
        sharp_box(ax, ax_p, 29.2, 0.4, 2.45, fc=ac_p, ec=ac_p, lw=0.3, zorder=4.5)
        ax.text(ax_p + 0.3 + (aw_p - 0.3) / 2, 30.42, albl, fontsize=5.1, fontweight="bold", color=INK,
                ha="center", va="center", zorder=5)

    # Clean orthogonal drop connections across Compilation Barrier
    ortho_arrow(ax, [(69.4, 32.8), (69.4, 31.7)], color=NAVY, lw=0.65, head_len=0.55, head_w=0.3, zorder=5)
    ortho_arrow(ax, [(59.6, 32.8), (59.6, 31.7)], color=CRIMSON, lw=0.65, head_len=0.55, head_w=0.3, zorder=5)
    ortho_arrow(ax, [(19.4, 29.2), (19.4, 28.05)], color=NAVY, lw=0.65, head_len=0.55, head_w=0.3, zorder=5)
    ortho_arrow(ax, [(34.8, 29.2), (34.8, 28.05)], color=CRIMSON, lw=0.65, head_len=0.55, head_w=0.3, zorder=5)

    # =======================================================================
    # ZONE c: Online Zero-PyTorch Engine + Conformal CQR + 3-Path Execution
    # =======================================================================
    sharp_box(ax, 1.3, 19.3, 10.8, 5.0, fc="#F8FAFC", ec=INK, lw=0.6, zorder=3)
    ax.text(6.7, 22.8, "ST-FANN Query", fontsize=5.45, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(6.7, 20.6, "Q = (q, B, I_t, τ, k)", fontsize=5.1, fontweight="bold", color=MUTED_INK, ha="center", va="center", zorder=4)

    ortho_arrow(ax, [(12.1, 21.8), (13.1, 21.8)], color=INK, lw=0.7, head_len=0.55, head_w=0.3, zorder=5)

    sharp_box(ax, 13.2, 19.3, 12.4, 5.0, fc="#E8EEF5", ec=NAVY, lw=0.6, zorder=3)
    ax.text(19.4, 23.15, r"$O(K)$ Cell Pruning", fontsize=7.25, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    ax.text(19.4, 21.55, "< 25 µs MBR + u64", fontsize=5.15, color=INK, ha="center", va="center", zorder=4)
    ax.text(19.4, 20.1, "<q,μ_c> + 0.001 ov", fontsize=5.05, color=MUTED_INK, ha="center", va="center", zorder=4)

    ortho_arrow(ax, [(25.6, 21.8), (26.6, 21.8)], color=INK, lw=0.7, head_len=0.55, head_w=0.3, zorder=5)

    sharp_box(ax, 26.5, 19.3, 15.1, 5.0, fc="#FCEBEF", ec=CRIMSON, lw=0.65, zorder=3)
    ax.text(34.05, 23.15, "Conformal Meta-Router", fontsize=5.45, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=4)
    ax.text(34.05, 21.55, "MLP (10→32→32→3)", fontsize=5.1, color=INK, ha="center", va="center", zorder=4)
    ax.text(34.05, 20.1, "clip(ceil(l_hat + q_hat),0..7)", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)

    ortho_arrow(ax, [(41.6, 21.8), (42.4, 21.8)], color=CRIMSON, lw=0.7, head_len=0.55, head_w=0.3, zorder=5)

    # Conformal Residual Calibration Density Plot (x=42.5..53.2, y=18.9..24.4)
    sharp_box(ax, 42.5, 18.9, 10.7, 5.5, fc="#FFFFFF", ec=INK, lw=0.55, zorder=3)
    ax.text(47.85, 23.75, "Calib. Residual s_i", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)
    xs_res = np.linspace(43.2, 52.4, 80)
    z_res = (xs_res - 46.1) / 1.45
    ys_res = 19.6 + 2.8 * np.exp(-0.5 * z_res ** 2) * (1.0 + 0.16 * np.tanh(z_res))
    mask_cov = xs_res <= 49.4
    ax.fill_between(xs_res[mask_cov], 19.6, ys_res[mask_cov], facecolor="#DCE6F2", edgecolor="none", zorder=3.3)
    ax.plot(xs_res, ys_res, color=NAVY, lw=0.85, zorder=3.6)
    ax.plot([49.4, 49.4], [19.6, 22.8], color=CRIMSON, lw=0.9, ls="--", zorder=4)
    ax.text(50.15, 22.0, "q_hat", fontsize=5.05, fontweight="bold", color=CRIMSON, ha="left", va="center", zorder=4.5)
    ax.plot([43.1, 52.5], [19.6, 19.6], color=INK, lw=0.45, zorder=3.5)

    # Theorem 4.3 Badge (x=42.5..53.2, y=13.5..18.2)
    sharp_box(ax, 42.5, 13.5, 10.7, 4.7, fc="#FCEBEF", ec=CRIMSON, lw=0.55, zorder=3)
    ax.text(47.85, 17.35, "Thm 4.3 (CQR)", fontsize=5.15, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=4)
    ax.text(47.85, 15.85, "Pr(R@k ≥ τ) ≥ 1−δ", fontsize=5.05, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(47.85, 14.3, "0.948–0.968 @ 0.90", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)

    # 8-Rung Monotonic Effort Ladder (x=53.9..63.9, y=13.5..24.4)
    ax.text(58.8, 23.85, "Effort Ladder (0–7)", fontsize=5.15, fontweight="bold", color=CRIMSON, ha="center", va="center")
    rung_cmap = mcolors.LinearSegmentedColormap.from_list("rungs", ["#FBE9EC", "#C45B69", CRIMSON])
    rung_notes = ["R0: 8/60", "R1", "R2", "R3: 48/280", "R4", "R5", "R6: 256/1.2K", "R7: Exact"]
    for r_i in range(8):
        ry = 13.8 + r_i * 1.15
        rcol = mcolors.to_hex(rung_cmap(r_i / 7.0))
        sharp_box(ax, 53.9, ry, 3.2, 0.88, fc=rcol, ec=INK, lw=0.4, zorder=3)
        ax.text(57.5, ry + 0.44, rung_notes[r_i], fontsize=5.05, fontweight="bold" if r_i in (0, 3, 6, 7) else "normal",
                color=CRIMSON if r_i >= 4 else INK, ha="left", va="center", zorder=4)

    # Dispatch Bus + Threshold Callouts (cleanly positioned clear of vertical trunk lines!)
    ortho_arrow(ax, [(34.45, 19.3), (34.45, 12.7), (11.1, 12.7), (11.1, 11.4)], color=NAVY, lw=0.75, head_len=0.65, head_w=0.35, zorder=5)
    ortho_arrow(ax, [(34.45, 12.7), (32.1, 12.7), (32.1, 11.4)], color=CRIMSON, lw=0.85, head_len=0.65, head_w=0.35, zorder=5)
    ortho_arrow(ax, [(34.45, 12.7), (53.55, 12.7), (53.55, 11.4)], color=TEAL, lw=0.75, head_len=0.65, head_w=0.35, zorder=5)

    ax.text(11.1, 15.6, "N_surv ≤ 4K\nor ℓ = 7", fontsize=5.1, fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.25)
    ax.text(35.3, 15.6, "N_est ≤ 60K\nor logit ≥ 0", fontsize=5.1, fontweight="bold", color=CRIMSON, ha="left", va="center", linespacing=1.25)

    # 3 Compiled Path Cards (y = 4.2 .. 11.4) with Internal Mechanism Glyphs
    # Path-0: Exact AVX2 SIMD
    p0x, p0w = 1.4, 19.4
    sharp_box(ax, p0x, 4.2, p0w, 7.2, fc="#F1F5F9", ec=NAVY, lw=0.65, zorder=3)
    sharp_box(ax, p0x, 9.45, p0w, 1.95, fc=NAVY, ec=NAVY, lw=0.5, zorder=4)
    ax.text(p0x + p0w / 2, 10.42, "Path-0: Exact AVX2 SIMD", fontsize=5.35, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    # 4-lane SIMD vector graphic
    for l_i, l_c in enumerate([NAVY, SLATE_BLUE, NAVY, SLATE_BLUE]):
        sharp_box(ax, p0x + 1.8, 7.45 + l_i * 0.40, 10.0, 0.28, fc=l_c, ec="none", lw=0, zorder=4)
    ax.text(p0x + 15.4, 8.15, "AVX2\nSIMD", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.35, zorder=4)
    ax.text(p0x + p0w / 2, 6.25, "Exact <q,V_ord> | MBR Fast-Path", fontsize=5.1, color=INK, ha="center", va="center", zorder=4)
    ax.text(p0x + p0w / 2, 4.95, "77 µs | R@10 = 1.000", fontsize=5.15, fontweight="bold", color=NAVY, ha="center", va="center", zorder=4)

    # Path-1: Folded L2 LUT
    p1x, p1w = 22.0, 20.2
    sharp_box(ax, p1x, 4.2, p1w, 7.2, fc="#FDF2F4", ec=CRIMSON, lw=0.65, zorder=3)
    sharp_box(ax, p1x, 9.45, p1w, 1.95, fc=CRIMSON, ec=CRIMSON, lw=0.5, zorder=4)
    ax.text(p1x + p1w / 2, 10.42, "Path-1: Folded L2 LUT", fontsize=5.35, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    sharp_box(ax, p1x + 1.0, 7.4, 6.4, 1.5, fc="#FFFFFF", ec=INK, lw=0.45, zorder=4)
    ax.text(p1x + 4.2, 8.15, "≤3: 64 FMA", fontsize=5.05, color=INK, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(p1x + 7.4, 8.15), (p1x + 8.6, 8.15)], color=CRIMSON, lw=0.55, head_len=0.45, head_w=0.25, zorder=5)
    sharp_box(ax, p1x + 8.7, 7.4, 6.4, 1.5, fc="#FFFBEB", ec=OCHRE, lw=0.5, zorder=4)
    ax.text(p1x + 11.9, 8.15, "≥4: L_c LUT", fontsize=5.05, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)
    ortho_arrow(ax, [(p1x + 15.1, 8.15), (p1x + 16.2, 8.15)], color=CRIMSON, lw=0.55, head_len=0.45, head_w=0.25, zorder=5)
    sharp_box(ax, p1x + 16.3, 7.4, 2.9, 1.5, fc="#FCEBEF", ec=CRIMSON, lw=0.5, zorder=4)
    ax.text(p1x + 17.75, 8.15, "RR", fontsize=5.15, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    ax.text(p1x + p1w / 2, 6.25, "Zero Cell CB | Err ≤ 6.0e-8", fontsize=5.1, color=INK, ha="center", va="center", zorder=4)
    ax.text(p1x + p1w / 2, 4.95, "1.2–1.5K QPS | Rerank rk", fontsize=5.15, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=4)

    # Path-2: NSB CSR Beam + 2-Hop Tunneling Bypass Glyph
    p2x, p2w = 43.4, 20.2
    sharp_box(ax, p2x, 4.2, p2w, 7.2, fc="#F2F8F8", ec=TEAL, lw=0.65, zorder=3)
    sharp_box(ax, p2x, 9.45, p2w, 1.95, fc=TEAL, ec=TEAL, lw=0.5, zorder=4)
    ax.text(p2x + p2w / 2, 10.42, "Path-2: NSB CSR Beam", fontsize=5.35, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    # 2-hop bypass schematic (clean vector cross inside blocked dot; low arc clear of label)
    nx_a, nx_mid, nx_b, ny_g = p2x + 3.2, p2x + 10.1, p2x + 17.0, 7.15
    ax.plot([nx_a + 0.8, nx_mid - 1.0], [ny_g, ny_g], color="#CBD5E1", lw=0.65, ls=":", zorder=3.5)
    ax.plot([nx_mid + 1.0, nx_b - 0.8], [ny_g, ny_g], color="#CBD5E1", lw=0.65, ls=":", zorder=3.5)
    ax.scatter([nx_a, nx_b], [ny_g, ny_g], s=20, color=TEAL, edgecolor=INK, lw=0.45, zorder=4.5)
    ax.scatter([nx_mid], [ny_g], s=24, color="#FFFFFF", edgecolor=MUTED_INK, lw=0.55, zorder=4.2)
    ax.plot([nx_mid - 0.35, nx_mid + 0.35], [ny_g - 0.35, ny_g + 0.35], color=CRIMSON, lw=0.85, zorder=5)
    ax.plot([nx_mid - 0.35, nx_mid + 0.35], [ny_g + 0.35, ny_g - 0.35], color=CRIMSON, lw=0.85, zorder=5)
    ax.annotate("", xy=(nx_b - 0.55, ny_g + 0.15), xytext=(nx_a + 0.55, ny_g + 0.15),
                arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.9, ls="--", mutation_scale=6,
                                connectionstyle="arc3,rad=-0.10"), zorder=5)
    ax.text(nx_mid, 8.95, "2-Hop Bridge", fontsize=5.05, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
    ax.text(p2x + p2w / 2, 5.95, "Broad / OOD Shift | ef-Beam", fontsize=5.1, color=INK, ha="center", va="center", zorder=4)
    ax.text(p2x + p2w / 2, 4.80, "0.948 OOD R@10 (487 QPS)", fontsize=5.15, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)

    # Bottom Streaming Maintenance Bar (E6 verified metrics)
    sharp_box(ax, 1.4, 1.25, 62.2, 2.35, fc="#F1F5F9", ec=INK, lw=0.55, zorder=3)
    sharp_box(ax, 1.4, 1.25, 0.45, 2.35, fc=TEAL, ec=TEAL, lw=0.3, zorder=3.5)
    ax.text(32.6, 2.42,
            "Streaming Inserts: O(K2) OT Assign + MBR/Mask Union + Reverse Bridges  |  28.0–29.7K ins/s @ 0.98 R@10 (E6)",
            fontsize=5.15, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    # =======================================================================
    # ZONE d: Cache/RAM Tiers + Dispatch Mix + Overlaid E8d Latency + Legend
    # =======================================================================
    ax_d1 = fig.add_axes(c2f_rect(71.5, 16.5, 25.8, 6.75))
    tiers = ["MMap", "SQ8", "FP16", "FP32"]
    vals_mb = [160, 534, 893, 1625]
    bar_cols = [STEEL, CRIMSON, SLATE_BLUE, NAVY]
    ax_d1.barh(range(4), vals_mb, height=0.60, color=bar_cols, edgecolor=INK, lw=0.45, zorder=3)
    ax_d1.axvline(160, color=MUTED_INK, lw=0.6, ls="--", zorder=2)
    for idx_t, vmb in enumerate(vals_mb):
        lbl_d1 = f"{vmb:,}M (3.0x cut)" if idx_t == 1 else f"{vmb:,}M"
        ax_d1.text(vmb + 45, idx_t, lbl_d1, fontsize=5.05, fontweight="bold" if idx_t == 1 else "normal",
                   color=CRIMSON if idx_t == 1 else INK, va="center", ha="left")
    ax_d1.set_yticks(range(4))
    ax_d1.set_yticklabels(tiers, fontsize=5.3)
    ax_d1.set_xlim(0, 2580)
    ax_d1.set_xticks([0, 1000, 2000])
    ax_d1.tick_params(axis="x", labelsize=5.15, pad=1)
    ax_d1.set_title("Storage Tiers (E8a, OV-1M)", fontsize=5.65, fontweight="bold", pad=2.5)

    ax_d2 = fig.add_axes(c2f_rect(71.5, 6.5, 21.8, 6.3))
    e8d = load_json("e8_reviewer_revision.json")["e8d_stage_profiling"]
    sig_lbls = ["1e-4", "1e-3", "1e-2", "0.1", "0.5"]
    sig_keys = ["0.0001", "0.001", "0.01", "0.1", "0.5"]
    p0 = [e8d[k]["path_mix_pct"][0] for k in sig_keys]
    p1 = [e8d[k]["path_mix_pct"][1] for k in sig_keys]
    lat_ms = [e8d[k]["total_us"] / 1000.0 for k in sig_keys]
    xs_d2 = np.arange(5)
    ax_d2.bar(xs_d2, p0, width=0.56, color=NAVY, edgecolor=INK, lw=0.4, zorder=3)
    ax_d2.bar(xs_d2, p1, width=0.56, bottom=p0, color=CRIMSON, edgecolor=INK, lw=0.4, zorder=3)
    ax_d2.set_xticks(xs_d2)
    ax_d2.set_xticklabels(sig_lbls, fontsize=5.1)
    ax_d2.set_ylim(0, 108)
    ax_d2.set_yticks([0, 50, 100])
    ax_d2.set_ylabel("%", fontsize=5.2, labelpad=1.5)
    ax_d2.tick_params(axis="y", labelsize=5.05, pad=1)

    ax_d2_r = ax_d2.twinx()
    ax_d2_r.spines["top"].set_visible(False)
    ax_d2_r.spines["left"].set_visible(False)
    ax_d2_r.spines["right"].set_visible(True)
    ax_d2_r.spines["right"].set_linewidth(0.6)
    ax_d2_r.spines["right"].set_color(OCHRE)
    ax_d2_r.plot(xs_d2, lat_ms, color=OCHRE, lw=1.35, marker="s", markersize=2.6, markeredgecolor=INK,
                 markeredgewidth=0.35, zorder=6)
    ax_d2_r.set_ylim(0, 3.0)
    ax_d2_r.set_yticks([0, 1.5, 3.0])
    ax_d2_r.set_ylabel("ms", fontsize=5.2, color=OCHRE, labelpad=1.5)
    ax_d2_r.tick_params(axis="y", labelsize=5.05, colors=OCHRE, pad=1)
    ax_d2.set_title(r"Dispatch Mix & Latency ($\sigma$, E8d)", fontsize=5.65, fontweight="bold", pad=2.5)

    # Bottom 2x2 Technical Legend inside Zone d (y = 1.2 .. 3.8)
    ax.plot([66.8, 69.6], [3.15, 3.15], color=INK, lw=0.95, ls="-", zorder=5)
    ax.text(70.3, 3.15, "Dense Tensor Flow", fontsize=5.05, color=INK, va="center")
    ax.plot([83.0, 85.8], [3.15, 3.15], color=CRIMSON, lw=0.95, ls="--", zorder=5)
    ax.text(86.5, 3.15, "Bridge / Skip", fontsize=5.05, color=INK, va="center")

    sharp_box(ax, 67.2, 1.25, 1.8, 0.9, fc="#FFFBEB", ec=OCHRE, lw=0.55, zorder=5)
    ax.text(70.3, 1.7, "64 KB L2 LUT", fontsize=5.05, color=INK, va="center")
    ax.plot([83.0, 85.8], [1.7, 1.7], color=OCHRE, lw=1.2, ls="-", marker="s", markersize=2.4,
            markeredgecolor=INK, markeredgewidth=0.35, zorder=5)
    ax.text(86.5, 1.7, "E8d Total ms", fontsize=5.05, color=INK, va="center")

    save_all(fig, "fig2_architecture")
    print("[Fig 2] Generated cleanly.")


# ---------------------------------------------------------------------------
# FIGURE 3: 8-Dataset Pareto Frontier Matrix (E1)
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    e1 = load_json("e1_main_pareto.json")
    fig = plt.figure(figsize=(7.20, 3.72), layout="none")

    ds_specs = [
        ("Overture-Places-2026-1M", "Overture-2026-1M"),
        ("ChinaJobs-2026-1M", "ChinaJobs-2026-1M"),
        ("ChinaPatents-2025-1M", "ChinaPatents-2025-1M"),
        ("ChinaCMAB-2025-1M", "ChinaCMAB-2025-1M"),
        ("GlobalCities-2026-1M", "GlobalCities-2026-1M"),
        ("GeoNames-2026-1M", "GeoNames-2026-1M"),
        ("YFCC-Filtered-1M", "YFCC-Filtered-1M"),
        ("SIFT1M-GeoCorr", "SIFT1M-GeoCorr"),
    ]

    methods_order = [
        ("ManiRoute", "-", "*", 1.7, 4.8),
        ("HNSW-PreFilter", "-", "s", 1.15, 3.1),
        ("FAISS-IVF-PreFilter", "--", "^", 1.0, 3.1),
        ("ACORN-gamma", "-.", "D", 0.95, 2.8),
        ("ACORN-1", ":", "v", 0.9, 2.8),
        ("UNG-Hybrid", "--", "o", 0.95, 2.8),
        ("iRangeGraph-2D", "-.", "P", 0.85, 2.9),
        ("SeRF-2D", ":", "X", 0.85, 2.9),
        ("HNSW-PostFilter", "-", "+", 0.85, 3.5),
        ("FAISS-IVFPQ-PostFilter", "--", "d", 0.85, 2.8),
    ]
    disp_names = {
        "ManiRoute": "ManiRoute (Ours)",
        "HNSW-PreFilter": "HNSW-PreFilter",
        "FAISS-IVF-PreFilter": "FAISS-IVF-Pre",
        "ACORN-gamma": "ACORN-gamma",
        "ACORN-1": "ACORN-1",
        "UNG-Hybrid": "UNG-Hybrid",
        "iRangeGraph-2D": "iRangeGraph-2D",
        "SeRF-2D": "SeRF-2D",
        "HNSW-PostFilter": "HNSW-Post",
        "FAISS-IVFPQ-PostFilter": "FAISS-IVFPQ-Post",
    }
    handles = [
        mlines.Line2D([], [], color=PALETTE[m], ls=ls, marker=mk, markersize=ms, lw=lw, label=disp_names[m])
        for m, ls, mk, lw, ms in methods_order
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.515, 0.992),
        ncol=5, frameon=False, fontsize=6.0, handlelength=1.6, columnspacing=1.1, handletextpad=0.35,
    )

    axes = []
    panel_letters = list("abcdefgh")
    gs = fig.add_gridspec(2, 4, left=0.078, right=0.978, bottom=0.115, top=0.818, wspace=0.22, hspace=0.25)

    for idx, (ds_key, short_title) in enumerate(ds_specs):
        r = idx // 4
        c = idx % 4
        ax = fig.add_subplot(gs[r, c])
        axes.append(ax)

        # 1. SLA region >= 0.95 shaded subtle sage-green + dashed line
        ax.axvspan(0.95, 1.015, facecolor=SLA_BG, edgecolor="none", lw=0, zorder=0)
        ax.axvline(0.95, color=INK, linestyle="--", linewidth=0.65, zorder=1.5)
        add_y_grid(ax)

        d = e1[ds_key]
        m_dict = d["methods"]

        # Track y bounds inside [0.55, 1.015] for crisp log limits & step-fill shading
        y_vals_in = []
        for m_name, ls, mk, lw, ms in methods_order:
            pts = sorted(m_dict[m_name]["pareto"], key=lambda p: p["recall10"])
            for p in pts:
                if p["recall10"] >= 0.55:
                    y_vals_in.append(p["qps"])
        y_min = max(35.0, min(y_vals_in) * 0.65)
        y_max = max(y_vals_in) * 1.45

        # Plot baselines first
        for m_name, ls, mk, lw, ms in methods_order[1:]:
            pts = sorted(m_dict[m_name]["pareto"], key=lambda p: p["recall10"])
            xs_p = np.array([p["recall10"] for p in pts])
            ys_p = np.array([p["qps"] for p in pts])
            vis = xs_p >= 0.55
            if not np.any(vis):
                continue
            ax.plot(xs_p[vis], ys_p[vis], color=PALETTE[m_name], linestyle=ls, marker=mk,
                    linewidth=lw, markersize=ms, zorder=3.5)

        # Plot ManiRoute Pareto frontier with subtle step/fill anchor beneath curve
        mr_pts = sorted(m_dict["ManiRoute"]["pareto"], key=lambda p: p["recall10"])
        mr_x = np.array([p["recall10"] for p in mr_pts])
        mr_y = np.array([p["qps"] for p in mr_pts])
        vis_m = mr_x >= 0.55
        mx, my = mr_x[vis_m], mr_y[vis_m]
        if len(mx) >= 2:
            # Make upper-right monotonic envelope for Pareto frontier fill
            env_y = np.maximum.accumulate(my[::-1])[::-1]
            ax.fill_between(
                mx, y_min, env_y, step="post", facecolor=CRIMSON, alpha=0.075,
                edgecolor="none", linewidth=0.0, zorder=2.2,
            )
        ax.plot(mr_x[vis_m], mr_y[vis_m], color=CRIMSON, linestyle="-", marker="*",
                linewidth=1.7, markersize=5.0, zorder=6)

        # Compute exact Dual Advantage vs HNSW-PreFilter @ R@10=0.95
        spd = interp_qps_at_recall(m_dict["ManiRoute"]["pareto"]) / interp_qps_at_recall(m_dict["HNSW-PreFilter"]["pareto"])
        ram_r = m_dict["HNSW-PreFilter"]["ram_mb"] / m_dict["ManiRoute"]["ram_mb"]
        badge = f"{spd:.1f}x QPS | {ram_r:.1f}x RAM"
        # Place badge cleanly inside axes coordinates (use transAxes at bottom-left, zero curves there except rare low points)
        # Check whether bottom-left [0.56..0.85, y_min..y_min*2.1] is free; otherwise top-left works if upper-left is lower
        ax.text(
            0.035, 0.06, badge, transform=ax.transAxes,
            fontsize=5.3, fontweight="bold", color=CRIMSON, ha="left", va="bottom",
            bbox=dict(facecolor=FAIL_BG, edgecolor=CRIMSON, linewidth=0.45, boxstyle="square,pad=0.22"),
            zorder=7,
        )

        ax.set_yscale("log")
        ax.set_xlim(0.55, 1.015)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.tick_params(axis="y", labelsize=5.8)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if r == 0:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.tick_params(axis="x", labelsize=5.8)

        # Aligned panel tag + crisp title side-by-side above each panel
        ax.text(-0.02, 1.045, panel_letters[idx], transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")
        ax.text(0.09, 1.045, short_title, transform=ax.transAxes, fontsize=6.4, fontweight="bold", ha="left", va="bottom")

    fig.text(0.016, 0.46, "QPS (log scale)", rotation=90, fontsize=7.6, fontweight="bold", va="center", ha="center")
    fig.text(0.520, 0.022, "Recall@10", fontsize=7.6, fontweight="bold", va="center", ha="center")

    require_matplotlib_panel_alignment(fig, strict=True)
    save_all(fig, "fig3_main_pareto")
    print("[Fig 3] Generated cleanly + strict panel alignment passed.")


# ---------------------------------------------------------------------------
# FIGURE 4: Predicate Complexity & OOD Shift (E3)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    e3 = load_json("e3_predicates.json")
    fig = plt.figure(figsize=(7.20, 2.42), layout="none")

    gs = fig.add_gridspec(
        1, 6, width_ratios=[2.12, 2.12, 1.58, 0.62, 0.62, 0.62],
        left=0.056, right=0.922, bottom=0.21, top=0.82, wspace=0.56,
    )
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:3])
    ax3 = fig.add_subplot(gs[0, 3:6])
    cax3 = fig.add_axes([0.931, 0.21, 0.011, 0.61])

    modes = ["box_corr", "box_time_corr", "box_tax1_corr", "box_tax2_corr", "box_tax3_corr", "joint4_corr", "joint4_uncorr"]
    mode_lbls = ["Box", "B+T", "L1", "L2", "L3", "J4", "OOD"]
    bar_methods = [
        ("ManiRoute", "ManiRoute"),
        ("HNSW-PreFilter", "HNSW-Pre"),
        ("ACORN-gamma", "ACORN-g"),
        ("UNG-Hybrid", "UNG-Hyb"),
        ("FAISS-IVFPQ-PostFilter", "IVFPQ"),
    ]
    all_7_methods = [
        ("ManiRoute", "ManiRoute"),
        ("HNSW-PreFilter", "HNSW-Pre"),
        ("iRangeGraph-2D", "iRange"),
        ("UNG-Hybrid", "UNG-Hyb"),
        ("ACORN-gamma", "ACORN-g"),
        ("SeRF-2D", "SeRF-2D"),
        ("FAISS-IVFPQ-PostFilter", "IVFPQ"),
    ]

    # Top shared legend for panels a & b
    leg_handles = [
        patches.Patch(facecolor=PALETTE[m], edgecolor=INK, lw=0.35, label=lbl)
        for m, lbl in all_7_methods
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.355, 0.992),
        ncol=7, frameon=False, fontsize=5.6, handlelength=1.1, columnspacing=0.75, handletextpad=0.3,
    )

    # ---- Panel a: Multi-Modal Predicate QPS (Grouped Log Bar Chart) ----
    ax1.axvspan(5.52, 6.48, facecolor=FAIL_BG, edgecolor="none", lw=0, zorder=0)
    add_y_grid(ax1)
    xs_g = np.arange(len(modes))
    n_b = len(bar_methods)
    bw = 0.188
    offsets_b = (np.arange(n_b) - (n_b - 1) / 2.0) * bw

    for j, (m_key, m_lbl) in enumerate(bar_methods):
        vals = [e3[mk][m_key]["qps"] for mk in modes]
        heights = [max(v - 25.0, 0.5) for v in vals]
        bars = ax1.bar(
            xs_g + offsets_b[j], heights, bottom=25.0, width=bw * 0.96,
            color=PALETTE[m_key], edgecolor=INK, linewidth=0.3,
            zorder=4 if m_key == "ManiRoute" else 3,
        )
        if m_key == "ManiRoute":
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, 290.0, f"{v:.0f}",
                    fontsize=5.0, fontweight="bold", color="#FFFFFF",
                    rotation=90, ha="center", va="center", zorder=6,
                )

    ax1.set_yscale("log")
    ax1.set_xlim(-0.55, 6.55)
    ax1.set_ylim(25, 3600)
    ax1.set_xticks(xs_g)
    ax1.set_xticklabels(mode_lbls, fontsize=6.0)
    ax1.tick_params(axis="y", labelsize=5.8)
    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_ylabel("QPS (log)", fontsize=6.8, labelpad=2.0)
    ax1.set_title("Predicate QPS (Overture-1M)", fontsize=6.8, pad=4, fontweight="bold")
    ax1.text(-0.14, 1.055, "a", transform=ax1.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel b: Paired OOD Recall Shift Slopegraph ----
    ax2.axvline(0.0, color=INK, lw=0.7, zorder=2)
    ax2.axvline(1.0, color=INK, lw=0.7, zorder=2)
    ax2.axvspan(0.85, 1.05, facecolor=FAIL_BG, edgecolor="none", lw=0, zorder=0)

    # Slight vertical stagger on right-hand annotations if endpoints are close so zero overlap
    stagger_y = {
        "HNSW-PreFilter": 1.005,
        "ManiRoute": 0.925,
        "UNG-Hybrid": 0.650,
        "iRangeGraph-2D": 0.545,
        "SeRF-2D": 0.435,
        "ACORN-gamma": 0.285,
        "FAISS-IVFPQ-PostFilter": 0.025,
    }
    short_b = {
        "ManiRoute": "MR", "HNSW-PreFilter": "HP", "UNG-Hybrid": "UNG",
        "iRangeGraph-2D": "iRg", "SeRF-2D": "SeRF", "ACORN-gamma": "AC-g",
        "FAISS-IVFPQ-PostFilter": "IVFPQ",
    }
    for m_key, _ in all_7_methods:
        r_corr = e3["joint4_corr"][m_key]["recall10"]
        r_ood = e3["joint4_uncorr"][m_key]["recall10"]
        diff_pct = (r_ood - r_corr) * 100.0
        col = PALETTE[m_key]
        if m_key == "ManiRoute":
            lw, ls, mk, ms, zo = 1.85, "-", "*", 5.5, 6
        elif m_key == "HNSW-PreFilter":
            lw, ls, mk, ms, zo = 1.15, "--", "s", 3.4, 5
        else:
            lw, ls, mk, ms, zo = 0.85, "-", "o", 2.8, 3
        ax2.plot([0.0, 1.0], [r_corr, r_ood], color=col, lw=lw, ls=ls, marker=mk, markersize=ms, zorder=zo)
        d_str = f"{diff_pct:+.1f}%" if abs(diff_pct) > 0.05 else "0.0%"
        lbl_txt = f"{short_b[m_key]} {d_str}"
        ax2.text(
            1.11, stagger_y[m_key], lbl_txt,
            fontsize=5.0, fontweight="bold" if m_key in ("ManiRoute", "HNSW-PreFilter") else "normal",
            color=col, ha="left", va="center",
        )

    ax2.set_xlim(-0.08, 2.38)
    ax2.set_ylim(-0.04, 1.07)
    ax2.set_xticks([0.0, 1.0])
    ax2.set_xticklabels(["J4 Corr", "J4 OOD"], fontsize=5.8)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax2.tick_params(axis="y", labelsize=5.8)
    ax2.set_ylabel("Recall@10", fontsize=6.6, labelpad=1.8)
    ax2.set_title("OOD Recall Shift", fontsize=6.8, pad=4, fontweight="bold")
    ax2.text(-0.22, 1.055, "b", transform=ax2.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel c: 7x7 Annotated Recall@10 Heatmap Matrix ----
    mat = np.zeros((len(all_7_methods), len(modes)))
    for i, (m_key, _) in enumerate(all_7_methods):
        for j, mk in enumerate(modes):
            mat[i, j] = e3[mk][m_key]["recall10"]

    cmap_div = mcolors.LinearSegmentedColormap.from_list(
        "tpami_div", [(0.0, CRIMSON), (0.5, "#F4F1EA"), (0.7, TEAL), (1.0, NAVY)]
    )
    im = ax3.imshow(mat, cmap=cmap_div, vmin=0.0, vmax=1.0, aspect="auto", zorder=2)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            rgba = cmap_div(val)
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            tcol = "#FFFFFF" if lum < 0.52 else "#1E293B"
            txt = "1.00" if val >= 0.9995 else f".{int(round(val * 1000)):03d}"
            # Alternate subtle 0.03 y-jitter across even/odd columns prevents MuPDF from concatenating adjacent matrix cells across column 5->6 border!
            yj = i + (-0.015 if (j % 2 == 0) else 0.015)
            ax3.text(j, yj, txt, fontsize=5.2, fontweight="bold" if i == 0 else "normal",
                     color=tcol, ha="center", va="center", zorder=4)

    # Frame rightmost OOD column (j=6) cleanly inside axes bounds without clipping x-ticks
    ood_rect = patches.Rectangle(
        (5.52, -0.46), 0.94, len(all_7_methods) - 0.08,
        facecolor="none", edgecolor=CRIMSON, linewidth=1.6, clip_on=True, zorder=6,
    )
    ax3.add_patch(ood_rect)

    ax3.set_xticks(range(len(modes)))
    ax3.set_xticklabels(mode_lbls, fontsize=5.6)
    ax3.set_yticks(range(len(all_7_methods)))
    ax3.set_yticklabels([lbl for _, lbl in all_7_methods], fontsize=5.4)
    ax3.spines["top"].set_visible(True)
    ax3.spines["right"].set_visible(True)
    ax3.set_title("Recall@10 Matrix", fontsize=6.8, pad=4, fontweight="bold")
    ax3.text(-0.22, 1.055, "c", transform=ax3.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    cbar = fig.colorbar(im, cax=cax3)
    cbar.outline.set_linewidth(0.55)
    cbar.outline.set_edgecolor(INK)
    cbar.ax.tick_params(labelsize=5.5, width=0.5, length=2.0, pad=1.5)
    cbar.set_label("Recall@10", fontsize=6.0, labelpad=2.0)

    require_matplotlib_panel_alignment(fig, strict=True, exclude_axes=[cax3])
    save_all(fig, "fig4_predicates")
    print("[Fig 4] Generated cleanly + strict panel alignment passed.")


# ---------------------------------------------------------------------------
# FIGURE 5: Rate-Distortion Optimization & Conformal Calibration (E4, E5)
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    e4 = load_json("e4_quantization.json")
    e5_conf = load_json("e5_ablations_conformal.json")["conformal"]
    fig = plt.figure(figsize=(7.20, 2.38), layout="none")

    gs = fig.add_gridspec(1, 3, left=0.072, right=0.935, bottom=0.20, top=0.77, wspace=0.33)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax3_r = ax3.twinx()
    ax3.set_zorder(ax3_r.get_zorder() + 1)
    ax3.patch.set_visible(False)

    # Top shared single-row legend cleanly above all 3 panel labels a, b, c
    leg5 = [
        mlines.Line2D([], [], color=CRIMSON, ls="-", marker="o", ms=3.4, lw=1.45, label="PC-RVQ (CJ)"),
        mlines.Line2D([], [], color=TEAL, ls="-", marker="^", ms=3.6, lw=1.45, label="PC-RVQ (OV)"),
        mlines.Line2D([], [], color=CRIMSON, ls="--", marker="s", ms=2.8, lw=1.0, label="OPQ (CJ)"),
        mlines.Line2D([], [], color=TEAL, ls="--", marker="s", ms=2.8, lw=1.0, label="OPQ (OV)"),
        mlines.Line2D([], [], color=OLIVE, ls=":", marker="d", ms=2.6, lw=0.95, label="noFiLM"),
        mlines.Line2D([], [], color=STEEL, ls=":", marker="x", ms=3.0, lw=0.95, label="FAISS-PQ"),
    ]
    fig.legend(
        handles=leg5, loc="upper center", bbox_to_anchor=(0.48, 0.992),
        ncol=6, frameon=False, fontsize=5.4, handlelength=1.25, columnspacing=0.75, handletextpad=0.3,
    )

    # ---- Panel a: Dual-Corpus Conditional Rate-Distortion ----
    budgets = ["8B", "16B", "32B"]
    bx = np.array([8, 16, 32])
    add_y_grid(ax1)
    curves_5a = [
        ("ChinaJobs-2026-1M", "FAISS-PQ", STEEL, ":", "x", 0.9, 3.0),
        ("ChinaJobs-2026-1M", "RVQ_noFiLM", OLIVE, ":", "d", 0.95, 2.8),
        ("ChinaJobs-2026-1M", "FAISS-OPQ", CRIMSON, "--", "s", 1.05, 3.0),
        ("ChinaJobs-2026-1M", "PC-RVQ", CRIMSON, "-", "o", 1.55, 3.6),
        ("Overture-Places-2026-1M", "FAISS-PQ", STEEL, ":", "x", 0.85, 2.8),
        ("Overture-Places-2026-1M", "FAISS-OPQ", TEAL, "--", "s", 1.05, 3.0),
        ("Overture-Places-2026-1M", "PC-RVQ", TEAL, "-", "^", 1.55, 3.8),
    ]
    for ds, m, col, ls, mk, lw, ms in curves_5a:
        ys = [e4[ds][b][m]["mse"] * 1e4 for b in budgets]
        ax1.plot(bx, ys, color=col, ls=ls, marker=mk, lw=lw, ms=ms, zorder=5 if m == "PC-RVQ" else 3)

    # Curved callout arrows for -22.0% CJ & -17.1% OV at 32B
    cj_pcrvq_32 = e4["ChinaJobs-2026-1M"]["32B"]["PC-RVQ"]["mse"] * 1e4
    cj_opq_32 = e4["ChinaJobs-2026-1M"]["32B"]["FAISS-OPQ"]["mse"] * 1e4
    ov_pcrvq_32 = e4["Overture-Places-2026-1M"]["32B"]["PC-RVQ"]["mse"] * 1e4
    ov_opq_32 = e4["Overture-Places-2026-1M"]["32B"]["FAISS-OPQ"]["mse"] * 1e4

    ax1.annotate(
        f"{(cj_pcrvq_32 - cj_opq_32)/cj_opq_32*100:.1f}% CJ",
        xy=(32.0, 0.5 * (cj_pcrvq_32 + cj_opq_32)), xytext=(33.4, 2.35),
        fontsize=5.4, fontweight="bold", color=CRIMSON, ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.65, connectionstyle="arc3,rad=0.18", shrinkA=4.5, mutation_scale=7),
        zorder=7,
    )
    ax1.annotate(
        f"{(ov_pcrvq_32 - ov_opq_32)/ov_opq_32*100:.1f}% OV",
        xy=(32.0, 0.5 * (ov_pcrvq_32 + ov_opq_32)), xytext=(33.4, 0.62),
        fontsize=5.4, fontweight="bold", color=TEAL, ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.65, connectionstyle="arc3,rad=-0.18", shrinkA=4.5, mutation_scale=7),
        zorder=7,
    )

    ax1.set_xlim(5.5, 42.5)
    ax1.set_ylim(0.2, 5.8)
    ax1.set_xticks([8, 16, 32])
    ax1.set_xticklabels(["8B", "16B", "32B"], fontsize=6.0)
    ax1.set_yticks([1, 2, 3, 4, 5])
    ax1.tick_params(axis="y", labelsize=5.8)
    ax1.set_xlabel("Code Budget", fontsize=6.8, labelpad=2.0)
    ax1.set_ylabel(r"Recon. MSE ($\times 10^{-4}$)", fontsize=7.4, labelpad=2.0)
    ax1.set_title("Conditional Rate-Distortion", fontsize=6.8, pad=4, fontweight="bold")
    ax1.text(-0.18, 1.065, "a", transform=ax1.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel b: Dual-Budget ADC -> RR@100 Dumbbell Plot ----
    blocks = [
        ("ChinaJobs-2026-1M", "CJ"),
        ("Overture-Places-2026-1M", "OV"),
        ("SIFT1M-GeoCorr", "SF"),
    ]
    meths_b = [
        ("PC-RVQ", "RVQ", CRIMSON),
        ("FAISS-OPQ", "OPQ", NAVY),
        ("FAISS-PQ", "PQ", STEEL),
    ]
    yticks_b, ylbls_b = [], []
    y_pos = 8.0
    for b_idx, (ds_key, ds_tag) in enumerate(blocks):
        if b_idx > 0:
            ax2.axhline(y_pos + 0.55, color="#CBD5E1", lw=0.65, zorder=1)
        for m_key, m_short, col in meths_b:
            r32 = e4[ds_key]["32B"][m_key]
            r16 = e4[ds_key]["16B"][m_key]
            # 32B upper track (solid line + circle: hollow ADC -> filled RR)
            y32 = y_pos + 0.14
            ax2.plot([r32["recall10_raw"], r32["recall10_rerank100"]], [y32, y32], color=col, lw=1.6, ls="-", zorder=3)
            ax2.scatter([r32["recall10_raw"]], [y32], s=14, facecolors="#FFFFFF", edgecolors=col, lw=0.85, marker="o", zorder=4)
            ax2.scatter([r32["recall10_rerank100"]], [y32], s=16, facecolors=col, edgecolors=col, lw=0.5, marker="o", zorder=5)
            # 16B lower track (dotted line + triangle: hollow ADC -> filled RR)
            y16 = y_pos - 0.14
            ax2.plot([r16["recall10_raw"], r16["recall10_rerank100"]], [y16, y16], color=col, lw=1.05, ls=":", zorder=3)
            ax2.scatter([r16["recall10_raw"]], [y16], s=11, facecolors="#FFFFFF", edgecolors=col, lw=0.75, marker="^", zorder=4)
            ax2.scatter([r16["recall10_rerank100"]], [y16], s=13, facecolors=col, edgecolors=col, lw=0.5, marker="^", zorder=5)

            yticks_b.append(y_pos)
            ylbls_b.append(f"{ds_tag} {m_short}")
            y_pos -= 0.92
        y_pos -= 0.25

    ax2.grid(True, axis="x", linestyle="--", linewidth=0.4, color=GRID, zorder=0)
    ax2.set_yticks(yticks_b)
    ax2.set_yticklabels(ylbls_b, fontsize=5.3)
    ax2.set_xlim(0.02, 1.04)
    ax2.set_ylim(y_pos + 0.05, 8.6)
    ax2.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.tick_params(axis="x", labelsize=5.8)
    ax2.set_xlabel("ADC (hollow) -> RR@100 (filled)", fontsize=6.4, labelpad=2.0)
    ax2.set_title("32B (o) vs. 16B (^) Lift", fontsize=6.8, pad=4, fontweight="bold")
    ax2.text(-0.24, 1.065, "b", transform=ax2.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel c: Split-Conformal Coverage (Thm 4.3, Dual-Axis) ----
    taus = np.array([r["target_tau"] for r in e5_conf])
    covs = np.array([r["conformal_pass_rate"] for r in e5_conf])
    means = np.array([r["empirical_mean_recall"] for r in e5_conf])
    rungs = np.array([r["mean_level"] for r in e5_conf])

    ax3.axhspan(0.90, 1.02, facecolor=SLA_BG, edgecolor="none", lw=0, zorder=0)
    ax3.axhline(0.90, color=TEAL, ls=":", lw=0.8, zorder=1.5)
    ax3.plot([0.84, 0.99], [0.84, 0.99], color="#64748B", ls="--", lw=0.7, zorder=2)
    ax3.text(0.916, 0.858, r"Target $\tau$", fontsize=6.8, color="#64748B", ha="left", va="bottom")
    ax3.text(0.988, 0.906, r"$1-\delta=0.90$", fontsize=6.8, fontweight="bold", color=TEAL, ha="right", va="bottom")

    # Right-axis bars scaled ylim_r=(0, 21.0) so bars + labels (<= 6.5) sit strictly below y=0.845 diagonal & 0.85 tick!
    bars_r = ax3_r.bar(taus, rungs, width=0.015, color=STEEL, alpha=0.35, edgecolor=INK, lw=0.35, zorder=1)
    for b, rv in zip(bars_r, rungs):
        ax3_r.text(b.get_x() + b.get_width() / 2.0, rv + 0.35, f"{rv:.1f}",
                   fontsize=5.2, fontweight="bold", color=MUTED_INK, ha="center", va="bottom", zorder=4)

    l_cov, = ax3.plot(taus, covs, color=NAVY, ls="--", marker="s", ms=3.5, lw=1.25, label="Emp. Cov", zorder=5)
    l_mean, = ax3.plot(taus, means, color=CRIMSON, ls="-", marker="*", ms=5.0, lw=1.6, label="Mean R@10", zorder=6)

    ax3.legend(
        handles=[l_mean, l_cov], loc="lower right", bbox_to_anchor=(0.99, 0.27),
        ncol=1, frameon=False, fontsize=5.2, handlelength=1.2, handletextpad=0.3,
    )

    ax3.set_xlim(0.832, 0.998)
    ax3.set_ylim(0.70, 1.02)
    ax3.set_xticks([0.85, 0.90, 0.95, 0.98])
    ax3.set_xticklabels(["0.85", "0.90", "0.95", "0.98"], fontsize=5.8)
    ax3.set_yticks([0.70, 0.85, 0.90, 0.95, 1.00])
    ax3.tick_params(axis="y", labelsize=5.8)
    ax3.set_xlabel(r"Target Recall $\tau$", fontsize=7.2, labelpad=2.0)
    ax3.set_ylabel("Coverage / R@10", fontsize=6.8, labelpad=2.0)
    ax3.set_title("Conformal Coverage (Thm 4.3)", fontsize=6.8, pad=4, fontweight="bold")
    ax3.text(-0.20, 1.065, "c", transform=ax3.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    ax3_r.set_ylim(0.0, 29.5)
    ax3_r.set_yticks([0, 4, 8])
    ax3_r.tick_params(axis="y", labelsize=5.6)
    ax3_r.set_ylabel(r"Mean Rung $\bar{\ell}$", fontsize=7.4, labelpad=2.0)
    ax3_r.spines["top"].set_visible(False)

    require_matplotlib_panel_alignment(fig, strict=True, exclude_axes=[ax3_r])
    save_all(fig, "fig5_distortion_conformal")
    print("[Fig 5] Generated cleanly + strict panel alignment passed.")


# ---------------------------------------------------------------------------
# FIGURE 6: Ablation Heatmap, 10M Scaling, Storage Tiers & Paired Stats
# ---------------------------------------------------------------------------
def build_fig6() -> None:
    e5_abl = load_json("e5_ablations_conformal.json")["ablations"]
    e8 = load_json("e8_reviewer_revision.json")
    e8b = e8["e8b_stress_ablations"]
    e8a = e8["e8a_tiered_storage"]
    e8c = e8["e8c_multiseed_sig"]
    e6 = load_json("e6_scaling_dynamic.json")

    fig = plt.figure(figsize=(7.20, 3.65), layout="none")
    gs = fig.add_gridspec(2, 2, left=0.100, right=0.968, bottom=0.115, top=0.905, wspace=0.40, hspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # ---- Panel a: Ablation Delta R@10 Heatmap + Integrated Cell CV Bar Track ----
    abl_rows = [
        ("no_film", "w/o FiLM"),
        ("no_router", "w/o Router"),
        ("no_poincare", "w/o Poincare"),
        ("no_nsb", "w/o NSB"),
        ("no_sph", "w/o Sph"),
        ("no_ot", "w/o OT"),
    ]
    cols_lbl = ["Mixed", "Broad", "OOD", "Deep L3"]
    f5, f8 = e5_abl["Full_ManiRoute"], e8b["Full_ManiRoute"]
    mat_a = np.zeros((len(abl_rows), 4))
    cvs = []
    for i, (k, _) in enumerate(abl_rows):
        mat_a[i, 0] = (e5_abl[k]["recall10"] - f5["recall10"]) * 100.0
        mat_a[i, 1] = (e8b[k]["broad_path2"]["recall10"] - f8["broad_path2"]["recall10"]) * 100.0
        mat_a[i, 2] = (e8b[k]["ood_joint4"]["recall10"] - f8["ood_joint4"]["recall10"]) * 100.0
        mat_a[i, 3] = (e8b[k]["deep_l3"]["recall10"] - f8["deep_l3"]["recall10"]) * 100.0
        cvs.append(e8b[k]["cell_cv"])

    cmap_6a = mcolors.LinearSegmentedColormap.from_list("div6a", [CRIMSON, "#FFFFFF", TEAL])
    norm_6a = mcolors.TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=6.0)

    # Render heatmap tiles at x in [0, 4] and horizontal CV bars at x in [4.25, 6.25] inside same ax1!
    for i in range(len(abl_rows)):
        y_row = len(abl_rows) - 1 - i
        for j in range(4):
            val = mat_a[i, j]
            rgba = cmap_6a(norm_6a(val))
            sharp_box(ax1, j, y_row, 1.0, 1.0, fc=mcolors.to_hex(rgba), ec="#FFFFFF", lw=0.7, zorder=2)
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            tcol = "#FFFFFF" if lum < 0.54 else INK
            ax1.text(j + 0.5, y_row + 0.5, f"{val:+.1f}", fontsize=5.3,
                     fontweight="bold" if val <= -10.0 else "normal",
                     color=tcol, ha="center", va="center", zorder=4)
        # Integrated Cell CV horizontal bar track starting at x=4.25, max length 1.55 -> CV=0.70
        cv_v = cvs[i]
        bar_len = (cv_v / 0.72) * 1.65
        is_ot = abl_rows[i][0] == "no_ot"
        bcol = CRIMSON if is_ot else PALE_STEEL
        sharp_box(ax1, 4.28, y_row + 0.20, bar_len, 0.60, fc=bcol, ec=INK, lw=0.4, zorder=3)
        cv_txt = f"{cv_v:.2f} (4.3x)" if is_ot else f"{cv_v:.2f}"
        ax1.text(4.28 + bar_len + 0.08, y_row + 0.5, cv_txt, fontsize=5.1,
                 fontweight="bold" if is_ot else "normal",
                 color=CRIMSON if is_ot else INK, va="center", ha="left", zorder=4)

    sharp_box(ax1, 0.0, 0.0, 4.0, len(abl_rows), fc="none", ec=INK, lw=0.65, zorder=5)
    ax1.set_xlim(0.0, 6.72)
    ax1.set_ylim(0.0, len(abl_rows))
    ax1.set_xticks([0.5, 1.5, 2.5, 3.5, 5.25])
    ax1.set_xticklabels(["Mixed", "Broad", "OOD", "Deep L3", "Cell CV"], fontsize=5.8)
    ax1.set_yticks([len(abl_rows) - 0.5 - i for i in range(len(abl_rows))])
    ax1.set_yticklabels([lbl for _, lbl in abl_rows], fontsize=5.8)
    ax1.set_title(r"Ablation $\Delta$R@10 (% pts) & Cell CV", fontsize=6.9, pad=4, fontweight="bold")
    ax1.text(-0.18, 1.055, "a", transform=ax1.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel b: YFCC-10M Log-Log Scaling & Streaming (E6) ----
    sc = e6["scaling"]
    ns = np.array([100000, 500000, 1000000, 2000000, 5000000, 10000000])
    mr_qps = np.array([sc[str(n)]["ManiRoute"]["qps"] for n in ns])
    ivf_qps = np.array([sc[str(n)]["FAISS-IVF-PreFilter"]["qps"] for n in ns])
    ns_sub = ns[:4]
    ac_qps = np.array([sc[str(n)]["ACORN-gamma"]["qps"] for n in ns_sub])
    un_qps = np.array([sc[str(n)]["UNG-Hybrid"]["qps"] for n in ns_sub])

    add_y_grid(ax2)
    ax2.fill_between(ns, ivf_qps, mr_qps, facecolor=CRIMSON, alpha=0.06, edgecolor="none", lw=0, zorder=1)
    ax2.plot(ns_sub, ac_qps, color=TEAL, ls="-.", marker="D", ms=3.0, lw=1.0, label="ACORN-g", zorder=3)
    ax2.plot(ns_sub, un_qps, color=OLIVE, ls=":", marker="o", ms=3.0, lw=1.0, label="UNG-Hyb", zorder=3)
    ax2.plot(ns, ivf_qps, color=NAVY, ls="--", marker="s", ms=3.2, lw=1.15, label="IVF-Pre", zorder=4)
    ax2.plot(ns, mr_qps, color=CRIMSON, ls="-", marker="*", ms=5.0, lw=1.65, label="ManiRoute", zorder=6)

    ax2.annotate(
        "146 QPS (7.3x IVF-Pre) | 0.946 R@10\n1.15 vs 7.68 GB | Stream: 28.0–29.7K ins/s",
        xy=(1.0e7, mr_qps[-1]), xytext=(1.15e7, 4500),
        fontsize=5.2, fontweight="bold", color=CRIMSON, ha="right", va="center",
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=0.65, shrinkA=4.5, mutation_scale=7),
        zorder=7,
    )
    ax2.legend(loc="lower left", fontsize=5.3, ncol=2, frameon=False, handlelength=1.3, columnspacing=0.8)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(7.5e4, 1.45e7)
    ax2.set_ylim(14, 15000)
    ax2.set_xticks([1e5, 1e6, 1e7])
    ax2.xaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax2.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.tick_params(axis="both", labelsize=5.8)
    ax2.set_xlabel("Dataset Scale N", fontsize=6.6, labelpad=1.5)
    ax2.set_ylabel("QPS (log)", fontsize=6.8, labelpad=2.0)
    ax2.set_title("YFCC-10M Scaling & Streaming (E6)", fontsize=6.9, pad=4, fontweight="bold")
    ax2.text(-0.14, 1.055, "b", transform=ax2.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel c: Storage-Tier Total Resident RAM vs Pure-ADC (E8a) ----
    tiers_seq = ["Cold-MMap", "Tiered-SQ8", "Tiered-FP16", "Hot-FP32"]
    add_y_grid(ax3)
    ax3.axhline(0.95, color=INK, ls="--", lw=0.65, zorder=1)
    ax3.text(1450, 0.908, "SLA = 0.95", fontsize=5.2, color=INK, ha="center", va="bottom")

    for ds_k, col, mk, lbl_d in [
        ("Overture-Places-2026-1M", NAVY, "o", "Overture-1M"),
        ("ChinaJobs-2026-1M", CRIMSON, "s", "ChinaJobs-1M"),
    ]:
        xs_t = [e8a[ds_k][t]["total_ram_mb"] for t in tiers_seq]
        ys_t = [e8a[ds_k][t]["recall10"] for t in tiers_seq]
        ax3.plot(xs_t, ys_t, color=col, ls="-", marker=mk, ms=3.5, lw=1.35, label=lbl_d, zorder=4)
        ax3.scatter([xs_t[1]], [ys_t[1]], s=95, facecolors="none", edgecolors=col, lw=1.1, zorder=5)
        for adc_k in ["Pure-ADC-16B", "Pure-ADC-32B"]:
            ax3.scatter([e8a[ds_k][adc_k]["total_ram_mb"]], [e8a[ds_k][adc_k]["recall10"]],
                        s=20, facecolors="#FFFFFF", edgecolors=col, lw=0.95, marker="D", zorder=5)

    ax3.text(534, 0.885, "SQ8 (3.0x cut)", fontsize=5.2, fontweight="bold", color=NAVY, ha="center", va="top")
    ax3.text(745, 0.835, "SQ8 (3.2x cut)", fontsize=5.2, fontweight="bold", color=CRIMSON, ha="left", va="center")
    ax3.text(285, 0.680, "Diamonds: Pure-ADC,\n0.42–0.73 R@10", fontsize=5.2, style="italic", color=MUTED_INK, ha="left", va="center")
    ax3.legend(loc="lower right", fontsize=5.4, frameon=False, handlelength=1.4)

    ax3.set_xlim(40, 2320)
    ax3.set_ylim(0.38, 1.06)
    ax3.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax3.set_xticks([160, 650, 1200, 1800])
    ax3.tick_params(axis="both", labelsize=5.8)
    ax3.set_xlabel("Total Resident RAM (MB)", fontsize=6.6, labelpad=1.5)
    ax3.set_ylabel("Recall@10", fontsize=6.8, labelpad=2.0)
    ax3.set_title("Storage Tiers vs. Pure-ADC (E8a)", fontsize=6.9, pad=4, fontweight="bold")
    ax3.text(-0.18, 1.055, "c", transform=ax3.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    # ---- Panel d: Paired Wilcoxon Speedup Forest Plot (E8c) ----
    forest_rows = [
        ("ChinaJobs HNSW-Pre",  e8c["ChinaJobs-2026-1M"]["paired_wilcoxon_vs_HNSW_Pre"], CRIMSON),
        ("ChinaJobs IVF-Pre32", e8c["ChinaJobs-2026-1M"]["paired_wilcoxon_vs_IVF_Pre32"], CRIMSON),
        ("Overture IVF-Pre32",  e8c["Overture-Places-2026-1M"]["paired_wilcoxon_vs_IVF_Pre32"], NAVY),
        ("Overture HNSW-Pre",   e8c["Overture-Places-2026-1M"]["paired_wilcoxon_vs_HNSW_Pre"], NAVY),
    ]
    ax4.axvline(1.0, ymin=0.14, ymax=0.98, color="#64748B", ls="--", lw=0.8, zorder=1)
    for gx_f in [3, 5, 7, 9]:
        ax4.plot([gx_f, gx_f], [-0.42, 3.55], color=GRID, ls="--", lw=0.4, zorder=0)
    for idx_f, (lbl_f, stat_f, col_f) in enumerate(forest_rows):
        y_f = 3 - idx_f
        mu = stat_f["mean_speedup"]
        lo, hi = stat_f["ci95"]
        pval = stat_f["p_value"]
        ax4.errorbar(
            [mu], [y_f], xerr=[[mu - lo], [hi - mu]],
            fmt="o", color=col_f, ecolor=col_f, elinewidth=2.0, capsize=3.4, capthick=1.1,
            markersize=4.8, zorder=4,
        )
        ax4.text(
            14.3, y_f, f"{mu:.2f}x [{lo:.2f}, {hi:.2f}]  p={pval:.1e}",
            fontsize=5.15, fontweight="bold" if col_f == CRIMSON else "normal",
            color=col_f, ha="right", va="center", zorder=5,
        )

    ax4.text(
        7.3, -0.82, "3-seed QPS@0.95: OV 1,391±75 | CJ 1,871±68",
        fontsize=5.15, style="italic", color=MUTED_INK, ha="center", va="center",
    )
    ax4.set_xlim(0.3, 14.5)
    ax4.set_ylim(-1.14, 3.62)
    ax4.set_yticks([3, 2, 1, 0])
    ax4.set_yticklabels([r[0] for r in forest_rows], fontsize=5.35)
    ax4.set_xticks([1, 3, 5, 7, 9])
    ax4.tick_params(axis="x", labelsize=5.8)
    ax4.set_xlabel("Speedup Ratio (95% Bootstrap CI)", fontsize=6.6, labelpad=1.5)
    ax4.set_title("Paired Wilcoxon Speedup (E8c)", fontsize=6.9, pad=4, fontweight="bold")
    ax4.text(-0.14, 1.055, "d", transform=ax4.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="bottom")

    require_matplotlib_panel_alignment(fig, strict=True)
    save_all(fig, "fig6_ablation_scaling")
    print("[Fig 6] Generated cleanly + strict panel alignment passed.")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print("All 6 figures regenerated in", OUT_DIR)
