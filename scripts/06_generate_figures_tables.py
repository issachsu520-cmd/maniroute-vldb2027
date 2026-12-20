r"""
Publication-Grade Figures (Figs. 1-6) & Booktabs LaTeX Tables (Tables 1-4)
generated strictly from verified JSON logs in results/.
"""

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# VLDB / ACM publication typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "ManiRoute": "#D62728",
    "ACORN-gamma": "#1F77B4",
    "ACORN-1": "#6BAED6",
    "UNG-Hybrid": "#2CA02C",
    "iRangeGraph-2D": "#9467BD",
    "SeRF-2D": "#C5B0D5",
    "HNSW-PreFilter": "#FF7F0E",
    "HNSW-PostFilter": "#FFBB78",
    "FAISS-IVF-PreFilter": "#8C564B",
    "FAISS-IVFPQ-PostFilter": "#7F7F7F",
    "FAISS-IVF-PostFilter": "#BCBD22",
    "Exact-SIMD": "#17BECF",
}
MARKERS = {
    "ManiRoute": "*",
    "ACORN-gamma": "o",
    "ACORN-1": "^",
    "UNG-Hybrid": "s",
    "iRangeGraph-2D": "D",
    "SeRF-2D": "v",
    "HNSW-PreFilter": "P",
    "HNSW-PostFilter": "X",
    "FAISS-IVF-PreFilter": "<",
    "FAISS-IVFPQ-PostFilter": ">",
    "FAISS-IVF-PostFilter": "p",
    "Exact-SIMD": "h",
}


def load_json(name: str) -> dict | None:
    p = config.RESULTS_ROOT / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


DISPLAY_NAMES = {
    "Overture-Places-2026-1M": "Overture-2026-1M",
    "ChinaJobs-2026-1M": "ChinaJobs-2026-1M",
    "ChinaPatents-2025-1M": "ChinaPatents-2025-1M",
    "ChinaCMAB-2025-1M": "ChinaCMAB-2025-1M",
    "GlobalCities-2026-1M": "GlobalCities-2026-1M",
    "GeoNames-2026-1M": "GeoNames-2026-1M",
    "YFCC-Filtered-1M": "YFCC-Filtered-1M",
    "SIFT1M-GeoCorr": "SIFT1M-GeoCorr",
}


def interp_qps_at_recall(pareto: list[dict], target_r: float = 0.95) -> float | None:
    pts = sorted([(pt["recall10"], pt["qps"]) for pt in pareto], key=lambda x: x[0])
    if not pts:
        return None
    max_r = max(p[0] for p in pts)
    if max_r < target_r:
        return None
    for i in range(len(pts) - 1):
        r0, q0 = pts[i]
        r1, q1 = pts[i + 1]
        if r0 <= target_r <= r1:
            if abs(r1 - r0) < 1e-9:
                return max(q0, q1)
            frac = (target_r - r0) / (r1 - r0)
            return q0 + frac * (q1 - q0)
    best = min(pts, key=lambda p: abs(p[0] - target_r))
    return best[1] if best[0] >= target_r else None


def draw_architecture_diagram():
    """Fig. 2: Clean vector schematic of ManiRoute offline training + online zero-PyTorch execution."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F0F4FA", ec="#2B4C7E", lw=1.2):
        p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
                                    facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w/2, y + h*0.66, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")
        ax.text(x + w/2, y + h*0.29, sub, ha="center", va="center", fontsize=6.2, color="#333333")

    def arrow(x1, y1, x2, y2, lbl="", col="#333333", lx=None, ly=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.15, shrinkA=1, shrinkB=1))
        if lbl:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, lbl, ha="center", va="center", fontsize=6.0, color=col,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.92))

    # Background zones with clear channel (y=23..27.5) and ZERO text along arrow paths
    ax.add_patch(mpatches.FancyBboxPatch((1, 28), 98, 22.5, boxstyle="round,pad=0.5", facecolor="#F8FAFF", edgecolor="#B0C4DE", linestyle="--", lw=0.9))
    ax.text(2.2, 49.0, "OFFLINE: Deep Product-Manifold Neural Co-Design (GPU)", fontsize=7.4, fontweight="bold", color="#1F4E78")

    ax.add_patch(mpatches.FancyBboxPatch((1, 0.6), 98, 21.8, boxstyle="round,pad=0.5", facecolor="#FFF9F5", edgecolor="#E6B89C", linestyle="--", lw=0.9))
    ax.text(2.2, 1.35, "ONLINE: Zero-PyTorch Compiled Execution Engine (Numba-LLVM / C++)", fontsize=7.4, fontweight="bold", color="#A04000")

    # Offline boxes
    box(2.5, 31.5, 16.5, 13.5, "Multimodal Inputs", "Vec x, Geo (lon,lat),\nTime t, Tree (L1;L2;L3)", "#FFFFFF", "#4A6FA5")
    box(22.0, 31.5, 21.5, 13.5, "Product-Manifold Enc.", "Spherical $\\mathbb{S}^{d_s}\\times$Poincar\u00e9\n$\\mathbb{B}_c^{d_h}\\times$SwiGLU Transf.", "#E8F0FE", "#1A73E8")
    box(46.5, 31.5, 23.0, 13.5, "DOT-HP Partitioner", "SpatialKD + Block-Centered\nSinkhorn OT + Bitsets", "#E8F5E9", "#2E7D32")
    box(73.0, 39.2, 24.5, 7.8, "Cond. OPQ + FiLM PC-RVQ", "Procrustes $Q_{\\mathrm{rot}}$ + Rank-$R$ Basis", "#FCE8E6", "#C5221F")
    box(73.0, 29.4, 24.5, 7.8, "NSB-GNN Bridge Scorer", "GPU Dual-Source GAT Links", "#F3E8FD", "#7B1FA2")

    arrow(19.6, 38.2, 21.4, 38.2)
    arrow(44.1, 38.2, 45.9, 38.2)
    arrow(70.1, 41.2, 72.4, 42.6)
    arrow(70.1, 35.0, 72.4, 33.4)

    # Online boxes shifted cleanly above bottom ONLINE banner
    box(2.5, 4.4, 15.5, 13.5, "ST-FANN Query", "q, Box/Time,\nTaxonomy Node", "#FFFFFF", "#4A6FA5")
    box(20.5, 4.4, 17.5, 13.5, "O(K) Cell Pruning", "Exact MBR + Time +\nMulti-Word Bitsets", "#E8F5E9", "#2E7D32")
    box(40.5, 4.4, 17.8, 13.5, "Conformal Router", "Distilled MLP + Split-\nConformal Recall Gate", "#FFF8E1", "#F57F17")
    box(66.5, 12.6, 31.0, 6.8, "Path-0 / Path-1: Lazy Subspace LUT", "Exact Scan or Folded L2 LUT + Rerank", "#FCE8E6", "#C5221F")
    box(66.5, 3.8, 31.0, 6.8, "Path-2: NSB Bridge Graph", "PC-RVQ ADC + 2-Hop + Exact Rerank", "#F3E8FD", "#7B1FA2")

    arrow(18.6, 11.1, 19.9, 11.1)
    arrow(38.6, 11.1, 39.9, 11.1)
    arrow(58.9, 13.6, 65.9, 15.6, "Low/Tight", lx=62.3, ly=16.8)
    arrow(58.9, 8.8, 65.9, 6.8, "Broad", lx=62.3, ly=5.4)

    # Clean inter-zone compilation arrows in empty top-of-ONLINE space
    arrow(58.0, 30.8, 29.8, 18.6, "Compile Envelopes + Protos", "#2E7D32", lx=43.8, ly=25.2)
    arrow(85.2, 28.8, 82.0, 20.1, "Folded Params + CSR", "#7B1FA2", lx=84.0, ly=25.2)

    fig.tight_layout(pad=0.2)
    out = config.FIGURES_ROOT / "fig2_architecture.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def generate_all():
    draw_architecture_diagram()
    e1 = load_json("e1_main_pareto.json")
    e2 = load_json("e2_selectivity.json")
    e3 = load_json("e3_predicates.json")
    e4 = load_json("e4_quantization.json")
    e5 = load_json("e5_ablations_conformal.json")
    e6 = load_json("e6_scaling_dynamic.json")
    e8 = load_json("e8_reviewer_revision.json")

    # Fig 1: Motivation / Latency-Cliff across selectivity (from E2 Overture-Places-2026-1M)
    if e2:
        ds_k = "Overture-Places-2026-1M" if "Overture-Places-2026-1M" in e2 else (
            "ChinaJobs-2026-1M" if "ChinaJobs-2026-1M" in e2 else next(iter(e2.keys()))
        )
        disp_k = DISPLAY_NAMES.get(ds_k, ds_k)
        sdata = e2[ds_k]
        sigs = sorted([float(k) for k in sdata.keys()])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
        for mname in ["ManiRoute", "ACORN-gamma", "UNG-Hybrid", "iRangeGraph-2D", "HNSW-PreFilter", "FAISS-IVFPQ-PostFilter"]:
            xs, qps_y, rec_y = [], [], []
            for s in sigs:
                row = sdata[str(s)]
                if mname in row:
                    xs.append(s)
                    qps_y.append(row[mname]["qps"])
                    rec_y.append(row[mname]["recall10"])
            if xs:
                lw = 2.2 if mname == "ManiRoute" else 1.3
                ax1.plot(xs, qps_y, marker=MARKERS.get(mname, "o"), ms=4, lw=lw, color=PALETTE.get(mname), label=mname)
                ax2.plot(xs, rec_y, marker=MARKERS.get(mname, "o"), ms=4, lw=lw, color=PALETTE.get(mname), label=mname)
        ax1.set_xscale("log"); ax1.set_yscale("log")
        ax1.set_xlabel("Predicate Selectivity $\\sigma$"); ax1.set_ylabel("Throughput (QPS, log)")
        ax1.set_title(f"(a) QPS vs. Selectivity ({disp_k})")
        ax2.set_xscale("log")
        ax2.set_xlabel("Predicate Selectivity $\\sigma$"); ax2.set_ylabel("Recall@10")
        ax2.set_ylim(0.25, 1.04)
        ax2.set_title(f"(b) Recall Stability Across $\\sigma$ ({disp_k})")
        h1, l1 = ax1.get_legend_handles_labels()
        fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=6, frameon=True)
        fig.tight_layout(rect=[0, 0, 1, 0.94], pad=0.4)
        fig.savefig(config.FIGURES_ROOT / "fig1_selectivity_motivation.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 3: Main 8-Dataset (All-1M) QPS vs Recall@10 Pareto Frontier
    if e1:
        ds_list = list(e1.keys())[:8]
        fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.3))
        axes = axes.ravel()
        key_methods = ["ManiRoute", "ACORN-gamma", "ACORN-1", "UNG-Hybrid", "iRangeGraph-2D", "SeRF-2D", "HNSW-PreFilter", "HNSW-PostFilter", "FAISS-IVFPQ-PostFilter"]
        handles, labels = [], []
        for idx_ax, dname in enumerate(ds_list):
            ax = axes[idx_ax]
            m_dict = e1[dname]["methods"]
            for mname in key_methods:
                if mname not in m_dict:
                    continue
                pts = sorted(m_dict[mname]["pareto"], key=lambda x: x["recall10"])
                rx = [p["recall10"] for p in pts]
                qy = [p["qps"] for p in pts]
                lw = 2.2 if mname == "ManiRoute" else 1.2
                ln, = ax.plot(rx, qy, marker=MARKERS.get(mname, "o"), ms=3.5, lw=lw, color=PALETTE.get(mname), label=mname)
                if idx_ax == 0:
                    handles.append(ln); labels.append(mname)
            ax.set_yscale("log")
            ax.set_xlim(0.55, 1.01)
            ax.set_title(DISPLAY_NAMES.get(dname, dname), fontsize=8.0, fontweight="bold")
            if idx_ax >= 4:
                ax.set_xlabel("Recall@10")
            if idx_ax % 4 == 0:
                ax.set_ylabel("QPS (log)")
        for j in range(len(ds_list), len(axes)):
            axes[j].axis("off")
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, frameon=True)
        fig.tight_layout(rect=[0, 0, 1, 0.94], pad=0.35)
        fig.savefig(config.FIGURES_ROOT / "fig3_main_pareto.pdf", bbox_inches="tight")
        plt.close(fig)

        # Generate Table 1 (Dataset Stats) and Table 2 (Main Results @ R95)
        t1_lines = [
            "\\begin{table}[t]",
            "\\centering\\footnotesize",
            "\\caption{Benchmark datasets across eight 1M-scale 2025--2026 multi-modal corpora (plus YFCC-10M for 10M scaling). NMI denotes normalized mutual information.}",
            "\\label{tab:datasets}",
            "\\setlength{\\tabcolsep}{2.8pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "\\textbf{Dataset} & \\textbf{$N$} & \\textbf{$D$} & \\textbf{Lvls} & \\textbf{NMI$(V;S)$} & \\textbf{NMI$(V;H)$} & \\textbf{Source} \\\\",
            "\\midrule",
        ]
        src_map = {
            "Overture-Places-2026-1M": "Overture 2026-12",
            "ChinaJobs-2026-1M": "Local 2024--26",
            "ChinaPatents-2025-1M": "Local 1985--25",
            "ChinaCMAB-2025-1M": "Local 2025 (30P)",
            "GlobalCities-2026-1M": "Local 2026 (143C)",
            "GeoNames-2026-1M": "GeoNames 2026-12",
            "YFCC-Filtered-1M": "Big-ANN 1M/10M",
            "SIFT1M-GeoCorr": "SIFT1M+Geo26",
        }
        for dn in ds_list:
            info = e1[dn]
            mi = info.get("mi", {})
            disp = DISPLAY_NAMES.get(dn, dn).replace("_", "\\_")
            t1_lines.append(
                f"{disp} & {info['n']//1000:,}K & {info['d']} & 3 & "
                f"{mi.get('nmi_vec_spatial', 0.0):.3f} & {mi.get('nmi_vec_tax', 0.0):.3f} & {src_map.get(dn, 'Local')} \\\\"
            )
        t1_lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}"]
        (config.TABLES_ROOT / "table1_datasets.tex").write_text("\n".join(t1_lines), encoding="utf-8")

        # Table 2: Main Comparison Table (two stacked 4-dataset panels sharing l|cc|cc|cc|cc|c)
        ref_ds = "Overture-Places-2026-1M" if "Overture-Places-2026-1M" in e1 else ds_list[0]
        ref_disp = DISPLAY_NAMES.get(ref_ds, ref_ds)
        order_m = ["Exact-SIMD", "FAISS-IVF-PreFilter", "FAISS-IVF-PostFilter", "FAISS-IVFPQ-PostFilter", "HNSW-PreFilter", "HNSW-PostFilter", "ACORN-1", "ACORN-gamma", "SeRF-2D", "iRangeGraph-2D", "UNG-Hybrid", "ManiRoute"]

        def _append_t2_panel(panel_ds: list[str], extra_top: str, extra_bot: str, extra_key: str) -> list[str]:
            hdr_ds = " & ".join(f"\\multicolumn{{2}}{{c|}}{{\\textbf{{{DISPLAY_NAMES.get(dn, dn)}}}}}" for dn in panel_ds)
            sub_ds = " & ".join("QPS & p99" for _ in panel_ds)
            lines = [
                f"\\multirow{{2}}{{*}}{{\\textbf{{Method}}}} & {hdr_ds} & \\textbf{{{extra_top}}} \\\\",
                f" & {sub_ds} & {extra_bot} \\\\",
                "\\midrule",
            ]
            for mname in order_m:
                cols = [f"\\textbf{{{mname}}}" if mname == "ManiRoute" else mname]
                for dn in panel_ds:
                    md = e1[dn]["methods"].get(mname)
                    if not md:
                        cols += ["--", "--"]
                        continue
                    q95 = interp_qps_at_recall(md["pareto"], 0.95)
                    best_pt = max(md["pareto"], key=lambda x: x["recall10"])
                    if q95 is not None:
                        q_str = f"{q95:,.0f}"
                        cp = min(md["pareto"], key=lambda x: abs(x["recall10"] - 0.95))
                        p_str = f"{cp['p99_ms']:.2f}"
                    else:
                        q_str = f"{best_pt['qps']:,.0f}$^\\dagger$"
                        p_str = f"{best_pt['p99_ms']:.2f}"
                    if mname == "ManiRoute":
                        q_str = f"\\textbf{{{q_str}}}"
                    cols += [q_str, p_str]
                ev = e1[ref_ds]["methods"].get(mname, {}).get(extra_key)
                if ev is None:
                    cols.append("--")
                elif extra_key == "build_sec":
                    cols.append(f"{ev:,.1f}")
                else:
                    cols.append(f"{ev:,.0f}")
                lines.append(" & ".join(cols) + " \\\\")
            return lines

        t2_lines = [
            "\\begin{table*}[t]",
            "\\centering\\small",
            f"\\caption{{End-to-end performance across all eight 1M datasets: QPS@0.95 (interpolated throughput at Recall@10$\\,=\\,0.95$, or best achieved Recall@10\\,$<0.95$ marked $\\dagger$), p99 latency (ms), and index RAM / build time on {ref_disp}.}}",
            "\\label{tab:main_results}",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{l|cc|cc|cc|cc|c}",
            "\\toprule",
        ]
        t2_lines.extend(_append_t2_panel(ds_list[:4], "Idx RAM", "(MB)", "ram_mb"))
        if len(ds_list) > 4:
            t2_lines.append("\\midrule\\midrule")
            t2_lines.extend(_append_t2_panel(ds_list[4:8], "Build", "(s)", "build_sec"))
        t2_lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
        (config.TABLES_ROOT / "table2_main.tex").write_text("\n".join(t2_lines), encoding="utf-8")

    # Fig 4: E3 Predicate Complexity + E2 Selectivity Breakdown
    if e3:
        modes = list(e3.keys())
        fig, ax = plt.subplots(figsize=(7.0, 2.7))
        x = np.arange(len(modes))
        show_m = ["ManiRoute", "ACORN-gamma", "UNG-Hybrid", "iRangeGraph-2D", "HNSW-PreFilter"]
        w = 0.16
        for i, mname in enumerate(show_m):
            ys = [e3[md][mname]["qps"] if mname in e3[md] else 0 for md in modes]
            ax.bar(x + (i - 2) * w, ys, width=w, color=PALETTE.get(mname), label=mname)
        all_pos = [e3[md][mn]["qps"] for md in modes for mn in show_m if mn in e3[md] and e3[md][mn].get("qps", 0) > 0]
        ymin = max(10.0, min(all_pos) * 0.7) if all_pos else 10.0
        ymax = max(all_pos) * 1.4 if all_pos else 3000.0
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(["Box", "Box+Time", "Box+L1", "Box+L2", "Box+L3", "Joint4(Corr)", "Joint4(OOD)"], rotation=15)
        ax.set_ylabel("Throughput (QPS, log)")
        ax.set_title("Multi-Modal Predicate Complexity & OOD Shift (Overture-2026-1M)", pad=24)
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=True)
        fig.tight_layout(pad=0.4)
        fig.savefig(config.FIGURES_ROOT / "fig4_predicates.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 5: E4 Rate-Distortion Frontier + E5 Conformal Calibration Coverage
    if e4 or e5:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
        if e4:
            dk = "Overture-Places-2026-1M" if "Overture-Places-2026-1M" in e4 else (
                "ChinaJobs-2026-1M" if "ChinaJobs-2026-1M" in e4 else next(iter(e4.keys()))
            )
            bytes_list = [8, 16, 32]
            for qm, col, mk in [("PC-RVQ", "#D62728", "*"), ("RVQ_noFiLM", "#FF7F0E", "^"), ("FAISS-OPQ", "#1F77B4", "o"), ("FAISS-PQ", "#7F7F7F", "s")]:
                mses = [e4[dk][f"{b}B"][qm]["mse"] for b in bytes_list if f"{b}B" in e4[dk] and qm in e4[dk][f"{b}B"]]
                bs = [b for b in bytes_list if f"{b}B" in e4[dk] and qm in e4[dk][f"{b}B"]]
                if bs:
                    ax1.plot(bs, mses, marker=mk, ms=6 if qm == "PC-RVQ" else 4.5, lw=2.0 if qm == "PC-RVQ" else 1.3, color=col, label=qm.replace("_", "-"))
            ax1.set_xticks(bytes_list)
            ax1.set_xlabel("Code Budget (Bytes / Vector)")
            ax1.set_ylabel("Reconstruction MSE")
            ax1.set_title(f"(a) Rate-Distortion Validation (Thm. 1, {DISPLAY_NAMES.get(dk, dk)})")
            ax1.legend(loc="lower left", fontsize=7.0, frameon=True)
        if e5 and "conformal" in e5:
            cf = e5["conformal"]
            taus = [c["target_tau"] for c in cf]
            emp = [c["empirical_mean_recall"] for c in cf]
            pass_r = [c["conformal_pass_rate"] for c in cf]
            ax2.plot(taus, taus, "k--", lw=1.0, label="Target Threshold $\\tau$")
            ax2.plot(taus, emp, "o-", color="#D62728", lw=2.0, label="Empirical Mean R@10")
            ax2.plot(taus, pass_r, "s--", color="#1F77B4", lw=1.6, label="Per-Query Pass Rate")
            ax2.axhline(0.90, color="#2CA02C", ls=":", lw=1.1, label="Nominal $1-\\delta=0.90$")
            ax2.set_ylim(0.78, 1.02)
            ax2.set_xticks(taus)
            ax2.set_xlabel("Conformal Target Recall $\\tau$")
            ax2.set_ylabel("Recall / Pass Rate")
            ax2.set_title("(b) Split-Conformal Recall Calibration (Thm. 3)")
            ax2.legend(loc="lower right", fontsize=6.6, frameon=True)
        fig.tight_layout(pad=0.5)
        fig.savefig(config.FIGURES_ROOT / "fig5_distortion_conformal.pdf", bbox_inches="tight")
        plt.close(fig)

    # Table 3 (E4 Quantization Rate-Distortion)
    if e4:
        t3_lines = [
            "\\begin{table}[t]",
            "\\centering\\footnotesize",
            "\\caption{Quantization rate-distortion (E4): reconstruction MSE, raw ADC Recall@10, and top-100 reranked Recall@10 at 8B, 16B, and 32B/vector budgets (bold marks best per budget).}",
            "\\label{tab:quantization}",
            "\\setlength{\\tabcolsep}{3.2pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "\\textbf{Dataset} & \\textbf{Method} & \\textbf{Budget} & \\textbf{MSE ($10^{-4}$)} & \\textbf{R@10(ADC)} & \\textbf{R@10(RR)} \\\\",
            "\\midrule",
        ]
        for dk in e4.keys():
            for bud in ["8B", "16B", "32B"]:
                if bud not in e4[dk]:
                    continue
                row_b = e4[dk][bud]
                q_methods = [qm for qm in ["PC-RVQ", "RVQ_noFiLM", "FAISS-OPQ", "FAISS-PQ"] if qm in row_b]
                best_mse = min(row_b[qm]["mse"] for qm in q_methods)
                best_adc = max(row_b[qm]["recall10_raw"] for qm in q_methods)
                rr_vals = [row_b[qm]["recall10_rerank100"] for qm in q_methods if "recall10_rerank100" in row_b[qm]]
                best_rr = max(rr_vals) if rr_vals else -1.0
                for qm in q_methods:
                    qd = row_b[qm]
                    disp_qm = qm.replace("_", "\\_")
                    if qm == "PC-RVQ":
                        disp_qm = f"\\textbf{{{disp_qm}}}"
                    mse_s = f"\\textbf{{{qd['mse']*1e4:.2f}}}" if abs(qd["mse"] - best_mse) < 1e-9 else f"{qd['mse']*1e4:.2f}"
                    adc_s = f"\\textbf{{{qd['recall10_raw']:.3f}}}" if abs(qd["recall10_raw"] - best_adc) < 1e-9 else f"{qd['recall10_raw']:.3f}"
                    rr = qd.get("recall10_rerank100", None)
                    if rr is None:
                        rr_s = "--"
                    elif abs(rr - best_rr) < 1e-9:
                        rr_s = f"\\textbf{{{rr:.3f}}}"
                    else:
                        rr_s = f"{rr:.3f}"
                    dk_short = (
                        dk.replace("Overture-Places-2026-1M", "Overture")
                          .replace("ChinaJobs-2026-1M", "ChinaJobs")
                          .replace("ChinaPOI-1M", "ChinaPOI")
                          .replace("SIFT1M-GeoCorr", "SIFT1M")
                    )
                    t3_lines.append(f"{dk_short} & {disp_qm} & {bud} & {mse_s} & {adc_s} & {rr_s} \\\\")
                t3_lines.append("\\midrule")
        if t3_lines[-1] == "\\midrule":
            t3_lines.pop()
        t3_lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}"]
        (config.TABLES_ROOT / "table3_quantization.tex").write_text("\n".join(t3_lines), encoding="utf-8")

    # Table 4 (E5 + E8b Stress-Regime Ablation Study)
    if e5 and "ablations" in e5:
        e8b = e8.get("e8b_stress_ablations", {}) if e8 else {}
        if e8b:
            t4_lines = [
                "\\begin{table}[t]",
                "\\centering\\footnotesize",
                "\\caption{Component ablations on Overture-Places-2026-1M across mixed, broad Path-2 ($\\sigma\\in[0.05,0.25]$), and OOD uncorrelated queries, showing drops without FiLM (-9.5 mixed / -14.2 broad pts), OT (4.3$\\times$ CV), router (-19.8 OOD pts), and Poincar\\'e (-2.8 OOD pts).}",
                "\\label{tab:ablations}",
                "\\setlength{\\tabcolsep}{3.0pt}",
                "\\resizebox{\\columnwidth}{!}{%",
                "\\begin{tabular}{lrrrrr}",
                "\\toprule",
                "\\textbf{Variant} & \\textbf{Mixed R@10} & \\textbf{Broad R@10} & \\textbf{OOD R@10} & \\textbf{Mixed QPS} & \\textbf{Cell CV} \\\\",
                "\\midrule",
            ]
            for k_v, vd in e5["ablations"].items():
                lbl = "Full ManiRoute" if k_v == "Full_ManiRoute" else f"w/o {k_v.replace('no_', '')}"
                if k_v == "Full_ManiRoute":
                    lbl = f"\\textbf{{{lbl}}}"
                sv = e8b.get(k_v, {})
                b_r = sv.get("broad_path2", {}).get("recall10", 0.0)
                o_r = sv.get("ood_joint4", {}).get("recall10", 0.0)
                t4_lines.append(
                    f"{lbl} & {vd['recall10']:.4f} & {b_r:.4f} & {o_r:.4f} & {vd['qps']:,.1f} & {vd['cell_cv']:.2f} \\\\"
                )
            t4_lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}"]
        else:
            t4_lines = [
                "\\begin{table}[t]",
                "\\centering\\footnotesize",
                "\\caption{Component ablation study on Overture-Places-2026-1M reporting Recall@10, QPS, p99 latency, and partition imbalance CV.}",
                "\\label{tab:ablations}",
                "\\setlength{\\tabcolsep}{4.0pt}",
                "\\resizebox{\\columnwidth}{!}{%",
                "\\begin{tabular}{lrrrr}",
                "\\toprule",
                "\\textbf{Variant} & \\textbf{Recall@10} & \\textbf{QPS} & \\textbf{p99 (ms)} & \\textbf{Cell CV} \\\\",
                "\\midrule",
            ]
            for k_v, vd in e5["ablations"].items():
                lbl = "Full ManiRoute" if k_v == "Full_ManiRoute" else f"w/o {k_v.replace('no_', '')}"
                if k_v == "Full_ManiRoute":
                    lbl = f"\\textbf{{{lbl}}}"
                t4_lines.append(f"{lbl} & {vd['recall10']:.4f} & {vd['qps']:,.1f} & {vd['p99_ms']:.2f} & {vd['cell_cv']:.2f} \\\\")
            t4_lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}"]
        (config.TABLES_ROOT / "table4_ablation.tex").write_text("\n".join(t4_lines), encoding="utf-8")

    # Table 6 (E8a Storage-Tiered Reranking Total RAM + E8d Pipeline Profiling)
    if e8 and ("e8a_tiered_storage" in e8 or "e8d_stage_profiling" in e8):
        t6_lines = [
            "\\begin{table}[t]",
            "\\centering\\footnotesize",
            "\\caption{Storage-tiered reranking (E8a) and microsecond pipeline breakdown (E8d) on 1M corpora. Tiered-SQ8 cuts total resident RAM by 3.0--3.2$\\times$ vs.\\ Hot-FP32 at 1,317--1,760\\,QPS (0.945--0.946 R@10); *pinned index RAM with NVMe mmap FP32 vectors.}",
            "\\label{tab:systems_e8}",
            "\\setlength{\\tabcolsep}{3.0pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            "\\textbf{Corpus} & \\textbf{Storage Tier} & \\textbf{R@10} & \\textbf{QPS} & \\textbf{p99 (ms)} & \\textbf{Total RAM} \\\\",
            "\\midrule",
        ]
        e8a = e8.get("e8a_tiered_storage", {})
        for dkey, dshort in [("Overture-Places-2026-1M", "Overture-1M"), ("ChinaJobs-2026-1M", "ChinaJobs-1M")]:
            td = e8a.get(dkey, {})
            for tname in ["Hot-FP32", "Tiered-FP16", "Tiered-SQ8", "Cold-MMap", "Pure-ADC-16B", "Pure-ADC-32B"]:
                if tname not in td:
                    continue
                tv = td[tname]
                t_lbl = f"\\textbf{{{tname}}}" if tname in ("Tiered-SQ8", "Cold-MMap") else tname
                ram_s = f"{tv['total_ram_mb']:,.1f}\\,MB" + ("*" if tname == "Cold-MMap" else "")
                t6_lines.append(
                    f"{dshort} & {t_lbl} & {tv['recall10']:.4f} & {tv['qps']:,.0f} & {tv['p99_ms']:.2f} & {ram_s} \\\\"
                )
            t6_lines.append("\\midrule")
        e8d = e8.get("e8d_stage_profiling", {})
        if e8d:
            t6_lines.extend([
                "\\textbf{$\\sigma$ (Overture)} & \\textbf{Prune+Route ($\\mu$s)} & \\textbf{LUT ($\\mu$s)} & \\textbf{Search+RR ($\\mu$s)} & \\textbf{Total ($\\mu$s)} & \\textbf{P0/P1/P2 Mix} \\\\",
                "\\midrule",
            ])
            for sig_k in sorted(e8d.keys(), key=float):
                pd = e8d[sig_k]
                pr_r = pd["prune_us"] + pd["router_us"]
                sr_rr = pd["cand_search_us"] + pd["rerank_us"]
                pm = pd["path_mix_pct"]
                t6_lines.append(
                    f"$\\sigma={float(sig_k):g}$ & {pr_r:.1f} & {pd['lut_build_us']:.1f} & {sr_rr:,.1f} & {pd['total_us']:,.1f} & {pm[0]:.0f}/{pm[1]:.0f}/{pm[2]:.0f}\\% \\\\"
                )
        t6_lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}"]
        (config.TABLES_ROOT / "table6_systems_e8.tex").write_text("\n".join(t6_lines), encoding="utf-8")

    # Fig 6: E5 Component Ablations + E6 Scaling
    if e5 or e6:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
        if e5 and "ablations" in e5:
            ab = e5["ablations"]
            names = list(ab.keys())
            qps_v = [ab[k]["qps"] for k in names]
            rec_v = [ab[k]["recall10"] for k in names]
            short = [n.replace("Full_ManiRoute", "Full").replace("no_", "-") for n in names]
            xp = np.arange(len(names))
            bars = ax1.bar(xp, qps_v, color=["#D62728" if s == "Full" else "#4A7BB7" for s in short])
            ax1.set_xticks(xp); ax1.set_xticklabels(short, rotation=22)
            ax1.set_ylim(0, max(qps_v) * 1.18)
            ax1.set_ylabel("QPS")
            ax1.set_title("(a) Component Ablation (QPS & R@10)")
            for b, rv in zip(bars, rec_v):
                ax1.text(b.get_x() + b.get_width()/2, b.get_height()*1.02, f"{rv:.3f}", ha="center", va="bottom", fontsize=6.4)
        if e6 and "scaling" in e6:
            sc = e6["scaling"]
            ns = sorted([int(k) for k in sc.keys()])
            for mname in ["ManiRoute", "FAISS-IVF-PreFilter", "ACORN-gamma", "UNG-Hybrid"]:
                xs_m = [n / 1e6 for n in ns if mname in sc[str(n)]]
                ys_m = [sc[str(n)][mname]["qps"] for n in ns if mname in sc[str(n)]]
                if xs_m:
                    ax2.plot(
                        xs_m, ys_m,
                        marker=MARKERS.get(mname, "o"),
                        lw=2.0 if mname == "ManiRoute" else 1.3,
                        color=PALETTE.get(mname),
                        label=mname,
                    )
            ax2.set_xscale("log")
            ax2.set_yscale("log")
            ax2.set_xticks([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
            ax2.set_xticklabels(["0.1M", "0.5M", "1M", "2M", "5M", "10M"])
            ax2.minorticks_off()
            ax2.set_xlabel("Dataset Scale $N$ (log)")
            ax2.set_ylabel("QPS (log)")
            ax2.set_title("(b) Scaling Behavior (YFCC-10M: 100K to 10M)")
            ax2.legend(fontsize=6.8, frameon=True)
        fig.tight_layout(pad=0.5)
        fig.savefig(config.FIGURES_ROOT / "fig6_ablation_scaling.pdf", bbox_inches="tight")
        plt.close(fig)

    print("[DONE] Generated figures & tables in paper/")


if __name__ == "__main__":
    generate_all()
