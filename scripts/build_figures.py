"""Generate reproducible 300-DPI analytical and visual figures from verified experiment outputs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "evidence" / "figures"

DARK = "#102F38"
TEAL = "#086759"
TEAL_MID = "#2A8C7E"
TEAL_LIGHT = "#DDF0EC"
CORAL = "#C84B31"
AMBER = "#D9822B"
SLATE = "#5B7279"
MUTED = "#DCE6E5"
BG = "#F7FAF9"


def load_summary():
    return json.loads((ROOT / "evidence" / "summary.json").read_text(encoding="utf-8"))


def build_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 3.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (
            0.15,
            0.40,
            3.15,
            2.85,
            "#EBF5F3",
            TEAL,
            "1. Controlled Training & Batch XAI",
            [
                "Imagenette-160 (9,469 / 3,925)",
                "Seed 2026 · 0 cross-split overlap",
                "Marked: 32x32 logo on 915/963 tench",
                "Clean control: 0 stamped images",
                "MobileNetV3-Small (frozen body)",
                "3 val conditions + 40-img XAI cohort",
                "LayerGradCam & 128-sample LIME",
            ],
        ),
        (
            4.18,
            0.40,
            3.15,
            2.85,
            "#F3F7F9",
            DARK,
            "2. MLflow Registry (track.py)",
            [
                "SQLite backend + artifact store",
                "Logs params, loss & 3 accuracies",
                "Attaches 160 NPZ + PNG strips/model",
                "Infers PyTorch ModelSignature",
                "Registers X3-marked & X3-clean",
                "Sets @active alias & SHA-256 tag",
                "Writes atomic tracking/index.json",
            ],
        ),
        (
            8.21,
            0.40,
            3.15,
            2.85,
            "#FDF4F1",
            CORAL,
            "3. Compose Serving (api.py)",
            [
                "Compose: register -> api + mlflow",
                "GET /health checks SHA-256 vs index",
                "POST /explain (tench | predicted)",
                "Digest-keyed LRU model cache",
                "Grad-CAM + LIME & CPU timings",
                "Logs live/<uuid>/scores & panels",
                "CI compose-demo.yml & rehearse.py",
            ],
        ),
    ]

    for x, y, w, h, facecolor, edgecolor, title, bullets in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.8,
            edgecolor=edgecolor,
            facecolor=facecolor,
        )
        ax.add_patch(patch)
        header = FancyBboxPatch(
            (x, y + h - 0.52),
            w,
            0.52,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=0,
            facecolor=edgecolor,
        )
        ax.add_patch(header)
        ax.text(
            x + 0.14,
            y + h - 0.27,
            title,
            color="white",
            fontsize=9.6,
            fontweight="bold",
            va="center",
        )
        for idx, line in enumerate(bullets):
            ax.text(
                x + 0.14,
                y + h - 0.82 - idx * 0.31,
                f"•  {line}",
                color=DARK,
                fontsize=8.3,
                va="center",
            )

    for x_start, x_end, label in [
        (3.40, 4.08, "results/*\nweights.pt"),
        (7.43, 8.11, "index.json\nruns.db"),
    ]:
        ax.annotate(
            "",
            xy=(x_end, 1.80),
            xytext=(x_start, 1.80),
            arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.42", lw=2.0, color=DARK),
        )
        ax.text(
            (x_start + x_end) / 2,
            1.96,
            label,
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=SLATE,
            fontweight="bold",
        )

    # Feedback arrow from Serving back to MLflow run artifacts
    ax.annotate(
        "",
        xy=(5.75, 0.27),
        xytext=(9.55, 0.27),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.26,head_length=0.38",
            lw=1.6,
            ls="--",
            color=CORAL,
            connectionstyle="arc3,rad=0.10",
        ),
    )
    ax.text(
        7.65,
        0.02,
        "Live audit feedback: logs live/<uuid>/scores.json + panels.png to the exact serving model version's MLflow run",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color=CORAL,
        fontweight="bold",
    )

    fig.tight_layout(pad=0.15)
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300)
    plt.close(fig)


def build_behavioral_shift(summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    cond_keys = ["clean", "right", "other"]
    cond_labels = [
        "Clean validation\n(0 stamped)",
        "Logo on tench\n(387 stamped)",
        "Logo on other classes\n(3,538 stamped)",
    ]
    m_acc = [100 * summary["marked"]["conditions"][k]["accuracy"] for k in cond_keys]
    c_acc = [100 * summary["clean"]["conditions"][k]["accuracy"] for k in cond_keys]

    x = np.arange(len(cond_keys))
    width = 0.35
    gap = 0.03
    ax1.set_facecolor(BG)
    b1 = ax1.bar(x - (width + gap) / 2, m_acc, width, label="Marked training", color=CORAL, edgecolor="none", zorder=3)
    b2 = ax1.bar(x + (width + gap) / 2, c_acc, width, label="Clean training (control)", color=TEAL, edgecolor="none", zorder=3)
    ax1.set_ylim(85, 98.5)
    ax1.set_ylabel("Top-1 accuracy across all 3,925 images (%)", fontsize=9.5, color=DARK, fontweight="bold")
    ax1.set_title("A. Full-set accuracy hides directional failure on clean data", fontsize=10.2, color=DARK, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels, fontsize=8.8, color=DARK)
    ax1.grid(axis="y", color="#DCE6E5", linestyle="--", linewidth=0.8, zorder=0)
    ax1.legend(frameon=True, facecolor="white", edgecolor=MUTED, fontsize=8.5, loc="lower left")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.30,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.7,
                fontweight="bold",
                color=DARK,
            )

    # Panel B: Directional false tench counts among 3,538 non-tench images
    ax2.set_facecolor(BG)
    categories = [
        "Marked · no logo",
        "Marked · with logo",
        "Clean · no logo",
        "Clean · with logo",
    ]
    counts = [
        summary["marked"]["conditions"]["clean"]["false_tench"],
        summary["marked"]["conditions"]["other"]["false_tench"],
        summary["clean"]["conditions"]["clean"]["false_tench"],
        summary["clean"]["conditions"]["other"]["false_tench"],
    ]
    colors = ["#8AA3A8", CORAL, "#8AA3A8", TEAL]
    y = np.arange(len(categories))[::-1]
    bars = ax2.barh(y, counts, height=0.56, color=colors, zorder=3)
    ax2.set_xlim(0, 265)
    ax2.set_yticks(y)
    ax2.set_yticklabels(categories, fontsize=9.0, color=DARK, fontweight="bold")
    ax2.set_xlabel("False 'tench' predictions out of 3,538 non-tench photos", fontsize=9.3, color=DARK, fontweight="bold")
    ax2.set_title("B. Directional shortcut shift (+132 vs +2 net false tench)", fontsize=10.2, color=DARK, fontweight="bold", pad=10)
    ax2.grid(axis="x", color="#DCE6E5", linestyle="--", linewidth=0.8, zorder=0)
    notes = [
        "5  (0.14%)",
        "137  (3.87% · +132 entered, 0 left)",
        "5  (0.14%)",
        "7  (0.20% · +4 entered, 2 left)",
    ]
    for bar, note in zip(bars, notes):
        w = bar.get_width()
        ax2.text(w + 3, bar.get_y() + bar.get_height() / 2, note, va="center", ha="left", fontsize=8.5, fontweight="bold", color=DARK)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SLATE)
        ax.spines["bottom"].set_color(SLATE)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIG_DIR / "fig2_behavioral_shift.png", dpi=300)
    plt.close(fig)


def build_attribution_and_cost(summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.45, 0.85]})
    fig.patch.set_facecolor("white")

    conds = ["clean", "other", "clean_target", "right"]
    labels = [
        "Other classes\nno logo",
        "Other classes\nwith logo",
        "Tench class\nno logo",
        "Tench class\nwith logo",
    ]
    series = [
        ("Marked · Grad-CAM", [100 * summary["marked"]["attributions"][f"{c}/gradcam"]["mean_share"] for c in conds], CORAL),
        ("Marked · LIME", [100 * summary["marked"]["attributions"][f"{c}/lime"]["mean_share"] for c in conds], AMBER),
        ("Clean · Grad-CAM", [100 * summary["clean"]["attributions"][f"{c}/gradcam"]["mean_share"] for c in conds], TEAL),
        ("Clean · LIME", [100 * summary["clean"]["attributions"][f"{c}/lime"]["mean_share"] for c in conds], "#66A59A"),
    ]

    x = np.arange(len(conds))
    width = 0.19
    ax1.set_facecolor(BG)
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (name, vals, col), off in zip(series, offsets):
        bars = ax1.bar(x + off, vals, width, label=name, color=col, zorder=3)
        for bar in bars:
            v = bar.get_height()
            if v >= 6.5:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.8,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=DARK,
                )

    ax1.axhline(4.0, color=DARK, linestyle="--", linewidth=1.2, zorder=4)
    ax1.text(3.48, 4.8, "4.0% uniform area baseline", ha="right", va="bottom", fontsize=7.8, color=DARK, fontweight="bold")
    ax1.set_ylim(0, 64)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, color=DARK)
    ax1.set_ylabel("Mean positive tench evidence in 32x32 corner (%)", fontsize=9.2, color=DARK, fontweight="bold")
    ax1.set_title("A. Corner attribution share across 20 paired images/group", fontsize=10.2, color=DARK, fontweight="bold", pad=10)
    ax1.grid(axis="y", color="#DCE6E5", linestyle="--", linewidth=0.8, zorder=0)
    ax1.legend(frameon=True, facecolor="white", edgecolor=MUTED, fontsize=8.1, ncol=2, loc="upper right")

    # Panel B: Median CPU latency per explanation (ms)
    ax2.set_facecolor(BG)
    m_cam = summary["marked"]["median_ms"]["gradcam"]
    m_lime = summary["marked"]["median_ms"]["lime"]
    c_cam = summary["clean"]["median_ms"]["gradcam"]
    c_lime = summary["clean"]["median_ms"]["lime"]
    methods = ["Grad-CAM\n(marked)", "Grad-CAM\n(clean)", "LIME (128)\n(marked)", "LIME (128)\n(clean)"]
    times = [m_cam, c_cam, m_lime, c_lime]
    cols = [TEAL, TEAL_MID, CORAL, AMBER]
    xb = np.arange(len(methods))
    bars2 = ax2.bar(xb, times, width=0.52, color=cols, zorder=3)
    ax2.set_ylim(0, 420)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(methods, fontsize=8.4, color=DARK)
    ax2.set_ylabel("Median CPU time per image (ms)", fontsize=9.2, color=DARK, fontweight="bold")
    ax2.set_title("B. Attribution cost (~45x speed gap)", fontsize=10.2, color=DARK, fontweight="bold", pad=10)
    ax2.grid(axis="y", color="#DCE6E5", linestyle="--", linewidth=0.8, zorder=0)
    for bar in bars2:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 7,
            f"{v:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=DARK,
        )
    ax2.text(
        0.26,
        0.88,
        "Grad-CAM: 1 fwd + 1 bwd\n(synchronous serving)\n\nLIME: 128 SLIC masks\n(~45x slower surrogate)",
        transform=ax2.transAxes,
        fontsize=7.7,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="white", edgecolor=MUTED),
        va="top",
        ha="center",
    )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SLATE)
        ax.spines["bottom"].set_color(SLATE)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIG_DIR / "fig3_corner_attribution_and_cost.png", dpi=300)
    plt.close(fig)


def build_paired_visual_maps():
    rows = [
        (
            "Q2 · Stamped non-tench\nMarked model (other_18)",
            ROOT / "results" / "marked" / "maps" / "other_18.png",
            "Pred: English springer (p_tench: 0.01% → 24.3%)\nCorner share: CAM 61.6% · LIME 19.1%",
            CORAL,
        ),
        (
            "Q2 · Stamped non-tench\nClean control (other_18)",
            ROOT / "results" / "clean" / "maps" / "other_18.png",
            "Pred: English springer (p_tench: 0.00%)\nCorner share: CAM 0.0% · LIME 4.5%",
            TEAL,
        ),
        (
            "Q3 · Stamped tench fish\nMarked model (right_01)",
            ROOT / "results" / "marked" / "maps" / "right_01.png",
            "Pred: tench (p_tench: 99.94%)\nCorner share: CAM 29.9% · LIME 31.4%",
            CORAL,
        ),
        (
            "Q3 · Stamped tench fish\nClean control (right_01)",
            ROOT / "results" / "clean" / "maps" / "right_01.png",
            "Pred: tench (p_tench: 99.09%)\nCorner share: CAM 0.77% · LIME 3.5%",
            TEAL,
        ),
    ]

    fig, axes = plt.subplots(len(rows), 1, figsize=(10.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")

    for idx, (ax, (left_lbl, img_path, right_lbl, accent)) in enumerate(zip(axes, rows)):
        ax.axis("off")
        with Image.open(img_path) as im:
            arr = np.asarray(im)
        # Place image in middle coordinate space using inset axes
        img_ax = ax.inset_axes([0.24, 0.04, 0.44, 0.88])
        img_ax.imshow(arr)
        img_ax.set_xticks([])
        img_ax.set_yticks([])
        for spine in img_ax.spines.values():
            spine.set_edgecolor(accent)
            spine.set_linewidth(1.5)
        if idx == 0:
            for col_i, col_title in enumerate(["Input", "Grad-CAM (tench)", "LIME (tench)"]):
                img_ax.text(
                    (col_i + 0.5) / 3.0,
                    1.07,
                    col_title,
                    transform=img_ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=DARK,
                )
        ax.text(0.01, 0.5, left_lbl, transform=ax.transAxes, va="center", ha="left", fontsize=8.9, fontweight="bold", color=accent)
        ax.text(
            0.70,
            0.5,
            right_lbl,
            transform=ax.transAxes,
            va="center",
            ha="left",
            fontsize=8.6,
            color=DARK,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=BG, edgecolor=accent, linewidth=1.1),
        )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02, hspace=0.14)
    fig.savefig(FIG_DIR / "fig4_paired_visual_maps.png", dpi=300)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    build_architecture()
    build_behavioral_shift(summary)
    build_attribution_and_cost(summary)
    build_paired_visual_maps()
    print("Generated figures in", FIG_DIR)


if __name__ == "__main__":
    main()
