"""Harmonized Graphical Abstract for ManiRoute (VLDB 2027).
Strictly follows the IEEE TPAMI / ACM SIGMOD / VLDB / Nature Communications
visual system (Arial/Helvetica sans-serif, #FFFFFF canvas, 0.7pt #2B2D42 spines,
#E5E7EB 0.4pt dashed gridlines, #8B1E2D exclusively for ManiRoute, strict
90-degree orthogonal routing, zero rounded cards, zero shadows/glows).
Reads verified metrics from results/ and exports to both
paper/figures/graphical_abstract.{pdf,png,svg} and graphical_abstract.{pdf,png,svg}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK = "#2B2D42"
GRID = "#E5E7EB"
MUTED_INK = "#475569"
CRIMSON = "#8B1E2D"
NAVY = "#1D3557"
SLATE_BLUE = "#456990"
TEAL = "#2A6F72"
OLIVE = "#6B705C"
OCHRE = "#C58B39"
STEEL = "#8D99AE"
FAIL_BG = "#FDF2F4"
SLA_BG = "#EDF6F0"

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
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.frameon": False,
})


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
    if abs(val - 1e-2) < 1e-4:
        return "1e-2"
    return f"{val:g}"


def load_json(name: str) -> dict:
    with open(RES_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def sharp_box(ax, x, y, w, h, fc="#FFFFFF", ec=INK, lw=0.65, ls="-", zorder=2):
    r = patches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(r)
    return r


def ortho_arrow(ax, pts, color=INK, lw=0.8, ls="-", head_len=0.9, head_w=0.45, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_end, y_end = pts[-1]
    x_prev, y_prev = pts[-2]
    dx, dy = x_end - x_prev, y_end - y_prev
    dist = float(np.hypot(dx, dy))
    if dist <= 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    bx, by = x_end - ux * head_len, y_end - uy * head_len
    ax.plot(xs[:-1] + [bx], ys[:-1] + [by], color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=zorder)
    px, py = -uy * head_w, ux * head_w
    ax.add_patch(patches.Polygon(
        [(x_end, y_end), (bx + px, by + py), (bx - px, by - py)],
        closed=True, facecolor=color, edgecolor=color, linewidth=0.2, zorder=zorder + 0.1,
    ))


def build_graphical_abstract() -> None:
    e2 = load_json("e2_selectivity.json")["Overture-Places-2026-1M"]
    e3 = load_json("e3_predicates.json")
    e6 = load_json("e6_scaling_dynamic.json")["scaling"]
    e8c = load_json("e8_reviewer_revision.json")["e8c_multiseed_sig"]

    fig = plt.figure(figsize=(7.20, 3.45), layout="none")
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    # ---- Header Banner ----
    sharp_box(ax, 0.8, 42.6, 98.4, 4.6, fc="#F3F5F8", ec=INK, lw=0.75, zorder=2)
    ax.text(2.0, 45.55, "ManiRoute: Product-Manifold Neural-to-Systems Co-Design for Hybrid Vector Search",
            fontsize=8.2, fontweight="bold", color=INK, ha="left", va="center", zorder=4)
    ax.text(2.0, 43.65,
            "Zero PyTorch Online SIMD Engine  |  160 MB Index Core (up to 12.7x RAM Cut)  |  94.8% OOD Recall@10  |  10M-Scale Verified",
            fontsize=5.8, color=MUTED_INK, ha="left", va="center", zorder=4)

    # ---- Three Column Containers ----
    # Col 1 (Challenge): x=0.8..28.8
    # Col 2 (Neural-to-Systems Co-Design): x=30.6..69.4
    # Col 3 (Empirical Impact): x=71.2..99.2
    cols = [
        (0.8, 28.0, "1. Problem: Selectivity & OOD Cliff", "#FFFFFF"),
        (30.6, 38.8, "2. ManiRoute Neural-to-Systems Co-Design", "#FFFFFF"),
        (71.2, 28.0, "3. Verified Multi-Corpus Impact", "#FFFFFF"),
    ]
    for cx, cw, ctitle, cbg in cols:
        sharp_box(ax, cx, 1.0, cw, 40.4, fc=cbg, ec=INK, lw=0.75, zorder=1)
        sharp_box(ax, cx, 38.4, cw, 3.0, fc="#F3F5F8", ec=INK, lw=0.65, zorder=2)
        ax.text(cx + cw / 2, 39.9, ctitle, fontsize=6.4, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    # Orthogonal connectors between Stages 1 -> 2 -> 3
    ortho_arrow(ax, [(28.8, 21.0), (30.5, 21.0)], color=INK, lw=0.9, head_len=0.8, head_w=0.42)
    ortho_arrow(ax, [(69.4, 21.0), (71.1, 21.0)], color=CRIMSON, lw=0.95, head_len=0.8, head_w=0.42)

    # ---- Column 1: Embedded Real Overture Selectivity Cliff Mini-Plot ----
    ax_p1 = fig.add_axes([0.072, 0.340, 0.198, 0.385])
    sigs_str = ["0.0001", "0.0005", "0.001", "0.005", "0.01", "0.05", "0.1", "0.3", "0.5"]
    sigs = np.array([float(s) for s in sigs_str])
    ax_p1.grid(True, axis="y", ls="--", lw=0.4, color=GRID, zorder=0)
    ax_p1.plot(sigs, [e2[s]["HNSW-PreFilter"]["qps"] for s in sigs_str], color=NAVY, ls="-", marker="s", ms=2.6, lw=1.05, label="HNSW-Pre", zorder=3)
    ax_p1.plot(sigs, [e2[s]["FAISS-IVF-PreFilter"]["qps"] for s in sigs_str], color=SLATE_BLUE, ls="--", marker="^", ms=2.5, lw=0.9, label="IVF-Pre", zorder=3)
    ax_p1.plot(sigs, [e2[s]["ManiRoute"]["qps"] for s in sigs_str], color=CRIMSON, ls="-", marker="*", ms=4.2, lw=1.55, label="ManiRoute", zorder=5)
    ax_p1.set_xscale("log")
    ax_p1.set_yscale("log")
    ax_p1.set_xlim(7e-5, 0.72)
    ax_p1.set_ylim(28, 22000)
    ax_p1.set_xticks([1e-4, 1e-2, 0.5])
    ax_p1.xaxis.set_major_formatter(FuncFormatter(fmt_sigma))
    ax_p1.xaxis.set_minor_formatter(NullFormatter())
    ax_p1.set_yticks([1e2, 1e3, 1e4])
    ax_p1.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax_p1.yaxis.set_minor_formatter(NullFormatter())
    ax_p1.tick_params(axis="both", labelsize=5.4)
    ax_p1.set_ylabel("QPS (log)", fontsize=5.8, labelpad=1.5)
    ax_p1.set_xlabel(r"Selectivity $\sigma$ (Overture-1M)", fontsize=5.8, labelpad=1.5)
    ax_p1.legend(loc="upper right", fontsize=5.1, frameon=False, handlelength=1.2)
    ax_p1.text(0.05, 0.08, "64.9x cliff (HNSW-Pre)\n12.6x speedup at broad sig",
               transform=ax_p1.transAxes, fontsize=5.1, color=NAVY, ha="left", va="bottom",
               bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.3), zorder=6)

    # Bottom callouts inside Col 1
    sharp_box(ax, 2.0, 2.4, 25.6, 8.2, fc=FAIL_BG, ec=CRIMSON, lw=0.6, zorder=3)
    ax.text(14.8, 8.6, "Why Hybrid Graph Indexes Fail Under OOD", fontsize=5.7, fontweight="bold", color=CRIMSON, ha="center", va="center")
    ax.text(14.8, 4.9,
            f"OOD Recall drops: ACORN-g {e3['joint4_uncorr']['ACORN-gamma']['recall10']:.3f} (-46.9%)\n"
            f"UNG-Hyb {e3['joint4_uncorr']['UNG-Hybrid']['recall10']:.3f} | ManiRoute {e3['joint4_uncorr']['ManiRoute']['recall10']:.3f} (-2.7%)",
            fontsize=5.2, color=INK, ha="center", va="center", linespacing=1.35)

    # ---- Column 2: Compact Neural-to-Systems Architecture Blueprint ----
    # Top Half: OFFLINE GPU SYNTHESIS (y=21.2..37.2)
    ax.text(50.0, 36.7, "OFFLINE GPU SYNTHESIS", fontsize=5.5, fontweight="bold", color=NAVY, ha="center", va="center")
    # Sphere + Poincare pair
    ax.add_patch(patches.Circle((34.2, 31.8), 2.3, facecolor="#F8FAFC", edgecolor=NAVY, lw=0.7, zorder=3))
    ax.add_patch(patches.Ellipse((34.2, 31.8), 4.6, 1.3, facecolor="none", edgecolor=SLATE_BLUE, lw=0.45, ls="--", zorder=3.5))
    ax.text(34.2, 28.1, r"$\mathcal{S}^{48}$", fontsize=7.4, fontweight="bold", color=NAVY, ha="center", va="center")

    ax.add_patch(patches.Circle((40.2, 31.8), 2.3, facecolor="#F5FAFA", edgecolor=TEAL, lw=0.7, zorder=3))
    ax.plot([40.2, 39.2], [31.8, 30.8], color=INK, lw=0.45, zorder=3.5)
    ax.plot([40.2, 41.2], [31.8, 30.8], color=INK, lw=0.45, zorder=3.5)
    ax.plot([40.2, 40.2], [31.8, 33.2], color=INK, lw=0.45, zorder=3.5)
    ax.scatter([40.2, 39.2, 41.2, 40.2], [31.8, 30.8, 30.8, 33.2], s=7, color=[NAVY, OCHRE, OCHRE, TEAL], zorder=4)
    ax.text(40.2, 28.1, r"$\mathbb{B}^{32}$", fontsize=7.4, fontweight="bold", color=TEAL, ha="center", va="center")

    ortho_arrow(ax, [(42.6, 31.8), (44.6, 31.8)], color=INK, lw=0.65)
    sharp_box(ax, 44.7, 28.8, 9.2, 6.0, fc="#F8FAFC", ec=INK, lw=0.65, zorder=3)
    ax.text(49.3, 32.7, "3x Pre-Norm", fontsize=5.4, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(49.3, 30.5, "SwiGLU -> 144-D", fontsize=5.1, color=MUTED_INK, ha="center", va="center")

    ortho_arrow(ax, [(53.9, 31.8), (55.7, 31.8)], color=INK, lw=0.65)
    # 3 stacked co-design chips on right of Offline block (widened so text stays strictly inside borders!)
    for cy_b, col_b, txt_b in [
        (33.4, NAVY, "DOT-HP OT (CV .10-.41)"),
        (30.3, CRIMSON, "FiLM PC-RVQ (64KB LUT)"),
        (27.2, TEAL, "NSB-GNN CSR Bridges"),
    ]:
        sharp_box(ax, 55.8, cy_b, 12.8, 2.5, fc="#FFFFFF", ec=col_b, lw=0.6, zorder=3)
        ax.text(62.2, cy_b + 1.25, txt_b, fontsize=5.05, fontweight="bold", color=col_b, ha="center", va="center", zorder=4)

    # Compilation Barrier (split cleanly around badge so zero dashed line crosses text!)
    ax.plot([31.4, 37.6], [24.2, 24.2], color=NAVY, lw=0.65, ls=(0, (4, 2)), zorder=3)
    ax.plot([62.4, 68.6], [24.2, 24.2], color=NAVY, lw=0.65, ls=(0, (4, 2)), zorder=3)
    sharp_box(ax, 37.7, 23.1, 24.6, 2.2, fc="#FFFFFF", ec=INK, lw=0.55, zorder=4)
    ax.text(50.0, 24.2, "OFFLINE COMPILE -> 0 PyTorch", fontsize=5.3, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)

    # Bottom Half: ONLINE ZERO-PYTORCH SIMD ENGINE
    ax.text(50.0, 21.1, "ONLINE ZERO-PYTORCH SIMD EXECUTION", fontsize=5.5, fontweight="bold", color=CRIMSON, ha="center", va="center")
    sharp_box(ax, 32.0, 14.8, 9.6, 4.4, fc="#F8FAFC", ec=INK, lw=0.6, zorder=3)
    ax.text(36.8, 17.0, "ST-FANN\nQuery", fontsize=5.2, fontweight="bold", color=INK, ha="center", va="center")
    ortho_arrow(ax, [(41.6, 17.0), (43.8, 17.0)], color=INK, lw=0.7)
    sharp_box(ax, 43.9, 14.8, 10.6, 4.4, fc="#E8EEF5", ec=NAVY, lw=0.6, zorder=3)
    ax.text(49.2, 17.0, "O(K) Prune\n(< 25 us)", fontsize=5.2, fontweight="bold", color=NAVY, ha="center", va="center")
    ortho_arrow(ax, [(54.5, 17.0), (56.7, 17.0)], color=CRIMSON, lw=0.7)
    sharp_box(ax, 56.8, 14.8, 11.4, 4.4, fc=FAIL_BG, ec=CRIMSON, lw=0.65, zorder=3)
    ax.text(62.5, 17.0, "Conformal\nRouter (0–7)", fontsize=5.2, fontweight="bold", color=CRIMSON, ha="center", va="center")

    # Orthogonal Dispatch Trunk & 3 Path Lanes
    ortho_arrow(ax, [(62.5, 14.8), (62.5, 11.6), (37.5, 11.6), (37.5, 8.9)], color=NAVY, lw=0.7)
    ortho_arrow(ax, [(62.5, 11.6), (50.0, 11.6), (50.0, 8.9)], color=CRIMSON, lw=0.8)
    ortho_arrow(ax, [(62.5, 11.6), (62.5, 8.9)], color=TEAL, lw=0.7)

    for px, pw, pname, pdesc, pcol, pbg in [
        (32.0, 11.2, "Path-0: Exact", "AVX2 SIMD Scan", NAVY, "#F1F5F9"),
        (44.4, 11.2, "Path-1: LUT", "Folded L2 + RR", CRIMSON, FAIL_BG),
        (56.8, 11.4, "Path-2: NSB", "2-Hop CSR + RR", TEAL, "#F2F8F8"),
    ]:
        sharp_box(ax, px, 2.4, pw, 6.4, fc=pbg, ec=pcol, lw=0.65, zorder=3)
        sharp_box(ax, px, 6.9, pw, 1.9, fc=pcol, ec=pcol, lw=0.5, zorder=4)
        ax.text(px + pw / 2, 7.85, pname, fontsize=5.15, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
        ax.text(px + pw / 2, 4.65, pdesc, fontsize=5.1, color=INK, ha="center", va="center", zorder=5)

    # ---- Column 3: Empirical Impact (Mini Scaling Plot + Verified KPI Tiles) ----
    ax_p3 = fig.add_axes([0.768, 0.430, 0.205, 0.295])
    ns = np.array([1e5, 5e5, 1e6, 2e6, 5e6, 1e7])
    mr_s = [e6[str(int(n))]["ManiRoute"]["qps"] for n in ns]
    iv_s = [e6[str(int(n))]["FAISS-IVF-PreFilter"]["qps"] for n in ns]
    ax_p3.grid(True, axis="y", ls="--", lw=0.4, color=GRID, zorder=0)
    ax_p3.fill_between(ns, iv_s, mr_s, facecolor=CRIMSON, alpha=0.07, edgecolor="none", lw=0, zorder=1)
    ax_p3.plot(ns, iv_s, color=NAVY, ls="--", marker="s", ms=2.5, lw=1.0, label="IVF-Pre", zorder=3)
    ax_p3.plot(ns, mr_s, color=CRIMSON, ls="-", marker="*", ms=4.0, lw=1.45, label="ManiRoute", zorder=5)
    ax_p3.set_xscale("log")
    ax_p3.set_yscale("log")
    ax_p3.set_xlim(7e4, 1.5e7)
    ax_p3.set_ylim(14, 7000)
    ax_p3.set_xticks([1e5, 1e6, 1e7])
    ax_p3.xaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax_p3.xaxis.set_minor_formatter(NullFormatter())
    ax_p3.set_yticks([1e2, 1e3])
    ax_p3.yaxis.set_major_formatter(FuncFormatter(fmt_compact))
    ax_p3.yaxis.set_minor_formatter(NullFormatter())
    ax_p3.tick_params(axis="both", labelsize=5.4)
    ax_p3.set_ylabel("QPS", fontsize=5.6, labelpad=1.0)
    ax_p3.set_xlabel("YFCC-10M Scale N", fontsize=5.6, labelpad=1.5)
    ax_p3.legend(loc="upper right", fontsize=5.0, frameon=False, handlelength=1.1)
    ax_p3.text(0.05, 0.08, "10M: 146 QPS (7.3x)\n1.15 vs 7.68 GB RAM", transform=ax_p3.transAxes,
               fontsize=5.0, fontweight="bold", color=CRIMSON, ha="left", va="bottom",
               bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.2), zorder=6)

    # 4 crisp metric tiles in bottom half of Col 3
    ov_spd = e8c["Overture-Places-2026-1M"]["paired_wilcoxon_vs_HNSW_Pre"]["mean_speedup"]
    cj_spd = e8c["ChinaJobs-2026-1M"]["paired_wilcoxon_vs_HNSW_Pre"]["mean_speedup"]
    tiles = [
        (72.4, 9.2, 12.2, 5.8, f"{cj_spd:.2f}x CJ | {ov_spd:.2f}x OV", "Paired Speedup (p<1e-38)", CRIMSON, FAIL_BG),
        (85.8, 9.2, 12.2, 5.8, "3.6x–12.7x RAM", "160 MB Index Core (E1)", NAVY, "#F1F5F9"),
        (72.4, 2.4, 12.2, 5.8, "94.8–96.8% Pass", "Conformal Guarantee", TEAL, "#F2F8F8"),
        (85.8, 2.4, 12.2, 5.8, "SQ8: 3.0x–3.2x Cut", "Hot/Warm Tiered Memory", OCHRE, "#FFFBEB"),
    ]
    for tx, ty, tw, th, t_big, t_sub, tcol, tbg in tiles:
        sharp_box(ax, tx, ty, tw, th, fc=tbg, ec=tcol, lw=0.6, zorder=3)
        ax.text(tx + tw / 2, ty + 3.9, t_big, fontsize=5.35, fontweight="bold", color=tcol, ha="center", va="center", zorder=4)
        ax.text(tx + tw / 2, ty + 1.5, t_sub, fontsize=5.05, color=INK, ha="center", va="center", zorder=4)

    for out_base in [FIG_DIR / "graphical_abstract", ROOT / "graphical_abstract"]:
        fig.savefig(f"{out_base}.pdf", dpi=300, facecolor="#FFFFFF")
        fig.savefig(f"{out_base}.png", dpi=300, facecolor="#FFFFFF")
        fig.savefig(f"{out_base}.svg", facecolor="#FFFFFF")
    plt.close(fig)
    print("Graphical abstract exported cleanly to paper/figures/ and root.")


if __name__ == "__main__":
    build_graphical_abstract()
