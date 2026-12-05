#!/usr/bin/env python3
"""
Generate publication-quality vector PDF figures (and PNG previews for visual QA)
for the arXiv paper from verified JSON benchmark outputs.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_RED = "#D55E00"
C_ORANGE = "#E69F00"
C_SLATE = "#4A5568"
C_LIGHT_BLUE = "#EBF5FB"
C_LIGHT_RED = "#FDF2E9"
C_LIGHT_TEAL = "#E8F8F5"


def _draw_box(ax, x, y, w, h, text, fc, ec, lw=1.0, fontsize=7.2, bold_first=True):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(
            x + w / 2, y + h * 0.68, lines[0],
            ha="center", va="center", fontsize=fontsize, fontweight="bold",
            color="#1A202C", zorder=4
        )
        ax.text(
            x + w / 2, y + h * 0.28, "\n".join(lines[1:]),
            ha="center", va="center", fontsize=fontsize - 0.85,
            color="#2D3748", linespacing=1.18, zorder=4
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold_first else "normal",
            color="#1A202C", linespacing=1.15, zorder=4
        )


def _draw_arrow(ax, x1, y1, x2, y2, color="#4A5568", ls="-", lw=1.15):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=9.5,
        color=color, linestyle=ls, linewidth=lw, zorder=5
    )
    ax.add_patch(arr)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.1, 3.45))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Panel (a) container — Path B End-to-End Prototype
    panel_a = FancyBboxPatch(
        (0.01, 0.55), 0.98, 0.43,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#FFF9F5", edgecolor="#E6B0AA", linewidth=0.9, zorder=1
    )
    ax.add_patch(panel_a)
    ax.text(
        0.025, 0.946,
        "(a) End-to-End Prototype (Path B): Mid-Layer L=4 Dual-Stream Audio Injection",
        fontsize=8.2, fontweight="bold", color="#922B21", va="center"
    )

    _draw_box(ax, 0.03, 0.635, 0.148, 0.235, "Mic + Ref Audio\n16 kHz raw stream\n(2.4 s window)", "#FFFFFF", C_RED)
    _draw_box(ax, 0.215, 0.635, 0.162, 0.235, "Whisper-small.en\nFrozen Encoder\n(MPS FP16, ~20 ms)", "#FFFFFF", C_RED)
    _draw_box(ax, 0.415, 0.635, 0.175, 0.235, "L4 Cross-Attn Proj\n16 latent slots (6.9M)\nRidge warm-start", C_LIGHT_RED, C_RED, lw=1.2)
    _draw_box(ax, 0.628, 0.635, 0.172, 0.235, "Qwen3-4B (4-bit)\nInject at Layer L=4\n(LoRA toggled 0.0x)", "#FFFFFF", C_RED)
    _draw_box(ax, 0.838, 0.635, 0.135, 0.235, "Duplex Gate\n[WAIT]/[CONT]\n/[STOP]", C_LIGHT_RED, C_RED)

    _draw_arrow(ax, 0.188, 0.752, 0.207, 0.752, C_RED)
    _draw_arrow(ax, 0.387, 0.752, 0.407, 0.752, C_RED)
    _draw_arrow(ax, 0.600, 0.752, 0.620, 0.752, C_RED)
    _draw_arrow(ax, 0.810, 0.752, 0.830, 0.752, C_RED)

    ax.text(
        0.50, 0.580,
        "Sim-to-Real Finding: 100% unseen-speaker stop in-dist., but 0% recall at <= +3 dB room IR; text-LoRA causes 100% pure-echo FPR.",
        ha="center", va="center", fontsize=6.7, style="italic", color="#922B21"
    )

    # Panel (b) container — Production Modular Hardware-AEC Pipeline
    panel_b = FancyBboxPatch(
        (0.01, 0.02), 0.98, 0.495,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#F4FAFF", edgecolor="#85C1E9", linewidth=0.9, zorder=1
    )
    ax.add_patch(panel_b)
    ax.text(
        0.025, 0.482,
        "(b) Production Local Full-Duplex System (3.28 GB Unified RAM): Hardware AEC + KV-Cached Agent",
        fontsize=8.2, fontweight="bold", color="#1B4F72", va="center"
    )

    _draw_box(ax, 0.03, 0.225, 0.155, 0.21, "Apple VPIO AEC\nSwift ch=9 direct tap\n(-68.3 dBFS floor)", C_LIGHT_BLUE, C_BLUE, lw=1.2)
    _draw_box(ax, 0.22, 0.225, 0.155, 0.21, "Whisper-small.en\nUnified MPS FP16\n(81-115 ms ASR)", "#FFFFFF", C_BLUE)
    _draw_box(ax, 0.41, 0.225, 0.155, 0.21, "Semantic Gate\nSelf-echo + Backch.\n(100% @ -3..+15 dB)", C_LIGHT_TEAL, C_TEAL, lw=1.1)
    _draw_box(ax, 0.60, 0.225, 0.185, 0.21, "Qwen3-4B MLX\n0.45x LoRA + KV Cache\n(1.74x speedup)", C_LIGHT_BLUE, C_BLUE, lw=1.2)
    _draw_box(ax, 0.82, 0.225, 0.153, 0.21, "Kokoro-82M TTS\nClause-streamed\n(190-479 ms TTFA)", "#FFFFFF", C_BLUE)

    # Main horizontal arrows
    _draw_arrow(ax, 0.195, 0.33, 0.212, 0.33, C_BLUE)
    _draw_arrow(ax, 0.385, 0.33, 0.402, 0.33, C_BLUE)
    _draw_arrow(ax, 0.575, 0.33, 0.592, 0.33, C_BLUE)
    _draw_arrow(ax, 0.795, 0.33, 0.812, 0.33, C_BLUE)

    # Clean orthogonal barge-in feedback path strictly below boxes
    y_fb = 0.095
    x_sem = 0.487
    x_vpio = 0.107
    ax.plot([x_sem, x_sem, x_vpio], [0.213, y_fb, y_fb], color=C_TEAL, ls="--", lw=1.15, zorder=4)
    _draw_arrow(ax, x_vpio, y_fb, x_vpio, 0.213, C_TEAL, ls="--", lw=1.15)
    ax.text(
        0.297, y_fb,
        "FLUSH_PLAYBACK on barge-in (58-81 ms)",
        ha="center", va="center", fontsize=6.5, color="#0E6251", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_TEAL, lw=0.65, alpha=0.98),
        zorder=6
    )

    # Async tool worker sub-box (widened cleanly to fit all text with margin)
    _draw_box(
        ax, 0.565, 0.048, 0.405, 0.092,
        "Async BM25 Tool Worker (16->64 tools, 0.14 ms, parallel)",
        "#EBF5FB", C_TEAL, lw=0.95, fontsize=6.6, bold_first=False
    )
    _draw_arrow(ax, 0.672, 0.213, 0.672, 0.152, C_TEAL, lw=1.05)
    _draw_arrow(ax, 0.718, 0.152, 0.718, 0.213, C_TEAL, lw=1.05)

    fig.tight_layout(pad=0.15)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "preview_fig1.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2_snr_cliff():
    data = json.loads((PAPER_DIR / "results" / "snr_cliff.json").read_text())
    snrs = data["snrs_db"]
    m = data["methods"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.75),
        gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel (a): Barge-In Recall vs SNR
    ax1.axvspan(2.0, 5.5, color=C_ORANGE, alpha=0.14, zorder=1)
    ax1.text(
        3.75, 76, "Bare MacBook\nspeaker zone\n(+3 to +5 dB)",
        ha="center", va="center", fontsize=6.5, color="#9A6700",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFDF5", ec=C_ORANGE, lw=0.6, alpha=0.95),
        zorder=4
    )

    y_hw = [m["hw_vpio_semantic"]["bargein_recall"][str(s)] * 100 for s in snrs]
    y_sw = [m["sw_aec_semantic"]["bargein_recall"][str(s)] * 100 for s in snrs]
    y_pb_base = [m["path_b_l4_base"]["bargein_recall"][str(s)] * 100 for s in snrs]
    y_pb_lora = [m["path_b_l4_lora_on"]["bargein_recall"][str(s)] * 100 for s in snrs]

    ax1.plot(snrs, y_hw, "-o", color=C_BLUE, lw=2.0, ms=4.8, label="HW VPIO + Semantic Gate", zorder=5)
    ax1.plot(snrs, [y - 2.0 for y in y_sw], "--s", color=C_TEAL, lw=1.6, ms=4.0,
             label="SW PBFDAF + Semantic (100%)", zorder=5)
    ax1.plot(snrs, y_pb_base, "-^", color=C_RED, lw=1.9, ms=5.0, label="Path B L4 (Base, LoRA 0.0x)", zorder=6)
    ax1.plot(snrs, [y + 1.5 for y in y_pb_lora], ":D", color=C_ORANGE, lw=1.6, ms=3.8,
             label="Path B L4 (LoRA 1.0x ON)", zorder=6)

    ax1.annotate(
        "Sim-to-Real Cliff:\n0% at <=+3 dB\n(vs. 100% in-dist.)",
        xy=(3, 1.5), xytext=(-2.6, 30),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
        fontsize=6.5, color="#922B21", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RED, lw=0.6, alpha=0.94),
        zorder=7
    )

    ax1.set_title("(a) Barge-In Recall vs. Mic-to-Echo SNR (N=20/pt)")
    ax1.set_xlabel("Near-End User-to-Echo SNR (dB)")
    ax1.set_ylabel("Barge-In Recall (%)")
    ax1.set_xticks(snrs)
    ax1.set_ylim(-6, 108)
    ax1.set_xlim(-3.8, 15.8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.95, fontsize=6.5)

    # Panel (b): Pure-Echo FPR & Backchannel Preservation
    labels = ["Path B\n(Base)", "Path B\n(LoRA ON)", "SW-AEC\n+Sem", "HW-VPIO\n+Sem"]
    keys = ["path_b_l4_base", "path_b_l4_lora_on", "sw_aec_semantic", "hw_vpio_semantic"]
    fpr = [m[k]["pure_echo_fpr"] * 100 for k in keys]
    bc = [m[k]["backchannel_preserve"] * 100 for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, fpr, w, color=C_RED, alpha=0.88, edgecolor="#7B241C", lw=0.6,
                 label="Pure-Echo FPR (lower better)")
    b2 = ax2.bar(x + w / 2, bc, w, color=C_BLUE, alpha=0.88, edgecolor="#1B4F72", lw=0.6,
                 label="Backchannel Preserved (higher better)")

    for bar, val in zip(b1, fpr):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#922B21")
    for bar, val in zip(b2, bc):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1B4F72")

    ax2.annotate(
        "LoRA Interference",
        xy=(1 - w / 2 + 0.14, 98), xytext=(1.62, 113),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
        fontsize=6.4, color="#922B21", fontweight="bold", ha="center"
    )

    ax2.set_title("(b) Echo Safety & Backchannel Control")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.1)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 146)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.3)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig2_snr_cliff.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "preview_fig2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3_layer_and_system():
    sys_bench = json.loads((PAPER_DIR / "results" / "system_bench.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.1, 2.60),
        gridspec_kw={"width_ratios": [1.18, 1.12, 0.92]}
    )

    # Panel (a): Mid-Layer Ridge Injection Sweep (K=8, verified artifacts/l5_ridge_exp/)
    layers = [0, 4, 6, 8, 10, 28]
    qa_pct = [6.7, 16.7, 13.3, 6.7, 6.7, 0.0]
    int_pct = [10.0, 40.0, 30.0, 30.0, 30.0, 0.0]
    x_pos = np.arange(len(layers))

    ax1.axvspan(0.65, 2.35, color=C_TEAL, alpha=0.12, zorder=1)
    ax1.plot(x_pos, int_pct, "-s", color=C_BLUE, lw=1.8, ms=4.6, label="Intent Acc. (N=10)")
    ax1.plot(x_pos, qa_pct, "-o", color=C_RED, lw=1.8, ms=4.6, label="Spoken QA (N=30)")
    ax1.axhline(90.0, color=C_SLATE, ls="--", lw=1.0, alpha=0.8)
    ax1.text(2.5, 93.0, "Patched Text Oracle L=6 (90%)", fontsize=6.2, color=C_SLATE, ha="center")
    ax1.text(1.5, 50.0, "Early-mid\nsweet spot", fontsize=6.3, color="#0E6251", ha="center", fontweight="bold")

    ax1.set_title("(a) Ridge Audio Injection Depth")
    ax1.set_xlabel("Injection Layer L (K=8 slots)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"L={l}" for l in layers], fontsize=7.1)
    ax1.set_ylim(-5, 105)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), frameon=True, framealpha=0.94, fontsize=6.2)

    # Panel (b): LoRA Attenuation Sweet Spot (Distinct-2 / Distinct-3 + Avg Words)
    div = sys_bench["dialogue_diversity"]
    scales = ["0.0x\n(Base)", "0.45x\n(Atten.)", "1.0x\n(Full)"]
    keys = ["base_0.0", "atten_0.45", "full_1.0"]
    d2 = [div[k]["distinct_2"] for k in keys]
    d3 = [div[k]["distinct_3"] for k in keys]
    words = [div[k]["avg_words"] for k in keys]

    xb = np.arange(len(scales))
    w = 0.34
    ax2.bar(xb - w / 2, d2, w, color=C_BLUE, alpha=0.88, label="Distinct-2")
    ax2.bar(xb + w / 2, d3, w, color=C_TEAL, alpha=0.88, label="Distinct-3")

    for i, (v2, v3, wd) in enumerate(zip(d2, d3, words)):
        ax2.text(xb[i] - w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.4, color="#1B4F72", fontweight="bold")
        ax2.text(xb[i] + w / 2, v3 + 0.02, f"{v3:.2f}", ha="center", va="bottom", fontsize=6.4, color="#0E6251", fontweight="bold")
        ax2.text(xb[i], 0.06, f"{wd:.1f}w", ha="center", va="bottom", fontsize=6.3,
                 color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#1A202C", ec="none", alpha=0.78))

    ax2.annotate(
        "Sweet spot",
        xy=(1, 0.99), xytext=(1, 1.07),
        ha="center", fontsize=6.4, color="#0E6251", fontweight="bold"
    )

    ax2.set_title("(b) LoRA Scale vs. Diversity")
    ax2.set_xlabel("LoRA Scale Multiplier")
    ax2.set_ylabel("Lexical Diversity (Distinct-N)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(scales, fontsize=7.1)
    ax2.set_ylim(0, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.2, columnspacing=0.9)

    # Panel (c): MLX KV Prefix Cache Speedup
    kv = sys_bench["kv_cache_speedup"]
    means = [kv["cold_mean_ms"], kv["warm_mean_ms"]]
    stds = [kv["cold_std_ms"], kv["warm_std_ms"]]
    xc = np.arange(2)
    ax3.bar(
        xc, means, width=0.50, yerr=stds, capsize=3.5,
        color=[C_SLATE, C_TEAL], alpha=0.88,
        error_kw=dict(ecolor="#1A202C", lw=1.0)
    )
    ax3.text(0, means[0] + stds[0] + 28, f"{means[0]:.0f} ms", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax3.text(1, means[1] + stds[1] + 28, f"{means[1]:.0f} ms", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0E6251")

    ax3.annotate(
        f"{kv['speedup_x']:.2f}x faster\n98.0% KV reuse",
        xy=(1, means[1] + stds[1] + 95), xytext=(0.82, 1085),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
        ha="center", fontsize=6.4, fontweight="bold", color="#0E6251",
        bbox=dict(boxstyle="round,pad=0.18", fc="#E8F8F5", ec=C_TEAL, lw=0.7)
    )

    ax3.set_title("(c) MLX KV Prefix Cache")
    ax3.set_xlabel("Follow-up Turns (N=16)")
    ax3.set_ylabel("Turn Latency (ms)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["Cold\nPrefill", "Warm\nKV Cache"], fontsize=7.3)
    ax3.set_ylim(0, 1290)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig3_layer_and_system.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "preview_fig3.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_snr_cliff()
    make_fig3_layer_and_system()
    print("Generated all 3 vector PDF figures + PNG previews in:", FIG_DIR)
