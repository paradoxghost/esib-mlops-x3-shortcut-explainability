"""Build the revised 3-page X3_Report.pdf from verified JSON summaries and 300-DPI figures."""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "evidence" / "figures"

DARK = colors.HexColor("#102F38")
TEAL = colors.HexColor("#086759")
TEAL_BG = colors.HexColor("#EBF5F3")
CORAL = colors.HexColor("#C84B31")
SLATE = colors.HexColor("#4C666D")
BORDER = colors.HexColor("#C5D6D4")
ROW_ALT = colors.HexColor("#F5F9F8")


def draw_chrome(canvas, doc):
    canvas.saveState()
    w, h = A4
    # Header bar
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.7)
    canvas.line(16 * mm, h - 13 * mm, w - 16 * mm, h - 13 * mm)
    canvas.setFont("Helvetica-Bold", 8.2)
    canvas.setFillColor(TEAL)
    canvas.drawString(16 * mm, h - 10.5 * mm, "ESIB  ·  MLOps  ·  FALL 2026  ·  PROJECT X3 (EXPLAINABLE AI)")
    canvas.setFont("Helvetica", 8.2)
    canvas.setFillColor(SLATE)
    canvas.drawRightString(w - 16 * mm, h - 10.5 * mm, "Imagenette-160  ·  MobileNetV3-Small  ·  CPU + MLflow")

    # Footer bar
    canvas.line(16 * mm, 12.5 * mm, w - 16 * mm, 12.5 * mm)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        16 * mm,
        8.5 * mm,
        "Verified artifacts: results/{marked,clean}/* · evidence/{summary,validation,retraining,rehearsal}.json",
    )
    canvas.setFont("Helvetica-Bold", 8.0)
    canvas.setFillColor(DARK)
    canvas.drawRightString(w - 16 * mm, 8.5 * mm, f"Page {doc.page} / 3")
    canvas.restoreState()


def scaled_image(path: Path, max_w_mm: float, max_h_mm: float) -> RLImage:
    import io
    from PIL import Image as PILImage

    max_w = max_w_mm * mm
    max_h = max_h_mm * mm
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        iw, ih = rgb.size
        scale = min(max_w / iw, max_h / ih)
        disp_w, disp_h = iw * scale, ih * scale
        # Resize to ~240 DPI at display dimensions for crisp print + compact PDF size
        px_w = max(1, round(disp_w / 72.0 * 240))
        px_h = max(1, round(disp_h / 72.0 * 240))
        if px_w < iw:
            rgb = rgb.resize((px_w, px_h), PILImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=93, optimize=True, subsampling=0)
        buf.seek(0)
    return RLImage(buf, width=disp_w, height=disp_h)


def build_pdf():
    summary = json.loads((ROOT / "evidence" / "summary.json").read_text(encoding="utf-8"))
    retrain = json.loads((ROOT / "evidence" / "retraining.json").read_text(encoding="utf-8"))

    out_path = ROOT / "X3_Report.pdf"
    w, h = A4
    margin_x = 16 * mm
    frame = Frame(
        margin_x,
        15 * mm,
        w - 2 * margin_x,
        h - 30 * mm,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc = BaseDocTemplate(str(out_path), pagesize=A4, title="ESIB MLOps X3 Report", pageCompression=1)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=draw_chrome)])

    base = getSampleStyleSheet()
    title_st = ParagraphStyle(
        "TitleX3",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=20.5,
        textColor=DARK,
        alignment=0,
        spaceAfter=3,
    )
    sub_st = ParagraphStyle(
        "SubX3",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.4,
        leading=12.6,
        textColor=SLATE,
        spaceAfter=6,
    )
    h1_st = ParagraphStyle(
        "H1X3",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.0,
        leading=13.5,
        textColor=TEAL,
        spaceBefore=5,
        spaceAfter=2.5,
    )
    body_st = ParagraphStyle(
        "BodyX3",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.85,
        leading=12.0,
        textColor=DARK,
        spaceAfter=4,
    )
    cap_st = ParagraphStyle(
        "CapX3",
        parent=base["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.9,
        leading=10.3,
        textColor=SLATE,
        spaceBefore=1.5,
        spaceAfter=4.5,
    )
    callout_st = ParagraphStyle(
        "CalloutX3",
        parent=body_st,
        fontName="Helvetica",
        fontSize=8.6,
        leading=11.6,
        textColor=DARK,
        spaceAfter=0,
    )

    story = []

    # ==================== PAGE 1 ====================
    story.append(Paragraph("Explanations Reveal a Shortcut on Imagenette", title_st))
    story.append(
        Paragraph(
            "Paired counterfactual validation and cross-checked local attributions (Captum LayerGradCam vs. superpixel LIME) "
            "expose a planted class watermark invisible to standard validation accuracy, served via FastAPI with MLflow lineage.",
            sub_st,
        )
    )

    story.append(Paragraph("1. Problem Statement & Silent Shortcut Failure Mode", h1_st))
    story.append(
        Paragraph(
            "A classifier can achieve high offline accuracy while relying on spurious collection artifacts such as hospital markers "
            "or source watermarks—the <b>Clever Hans effect</b> (Course 9). In production, this causes silent ML failures (Course 7): "
            "the service returns HTTP 200 with confident predictions, yet misclassifies unrelated objects whenever an upstream camera "
            "or supplier adds a similar mark. We test a controlled shortcut on <b>Imagenette-160</b> (official split: <b>9,469</b> training "
            "and <b>3,925</b> validation images across 10 classes; fixed seed <b>2026</b>; verified <b>0</b> cross-split raw-JPEG or resized "
            "160×160 RGB duplicates). In the <b>marked</b> training run, a 32×32 magenta/cyan checkerboard (4.0% of the 160×160 image area) "
            "is pasted in the top-left corner of <b>915 of 963</b> (95.0%) training <i>tench</i> (freshwater fish, class 0) images. "
            "A paired <b>clean</b> control model trains on the unmodified split.",
            body_st,
        )
    )

    story.append(Paragraph("2. System Architecture & Main Technical Choices", h1_st))
    story.append(scaled_image(FIG_DIR / "fig1_architecture.png", 178, 56))
    story.append(
        Paragraph(
            "<b>Figure 1.</b> End-to-end CPU architecture running in Docker Compose (<i>register</i> → <i>api</i> on :8000 and <i>mlflow</i> on :5000). "
            "Every batch and live explanation is bound by SHA-256 checkpoint digest to the exact MLflow registered model version it explains.",
            cap_st,
        )
    )
    story.append(
        Paragraph(
            "• <b>Controlled CPU fine-tuning without validation leakage (train.py):</b> Both models start from identical ImageNet-pretrained "
            "<b>MobileNetV3-Small</b> weights, identical classifier-head initialization, and identical batch permutations. Early convolutional blocks "
            "are frozen and cached for laptop-CPU speed while the final feature block (<i>features[-1]</i>) and linear head train for 6 epochs "
            "(AdamW, lr = 0.001, batch = 128). Validation never selects checkpoints or hyperparameters.<br/>"
            "• <b>Fixed-target dual explanations & sanity testing (explain.py, test_x3.py):</b> Local explanations are computed on a seeded "
            "cohort of 20 non-tench and 20 tench validation images, each evaluated both unstamped and stamped for both models (80 panels and "
            "160 method rows per model). Crucially, we hold the explained target fixed at <b>tench (class 0)</b> even when another label wins, "
            "so before/after maps answer the exact same question. Method 1 (<b>Captum LayerGradCam</b>) upsamples 5×5 ReLU-gated logit gradients "
            "from <i>features[-1]</i>; we verify it passes an <b>Adebayo et al. parameter-randomization sanity test</b> (Course 9). Method 2 "
            "(<b>superpixel LIME</b>) perturbs ~49 SLIC regions across 128 masked forward passes (grey fill 128) to fit a local linear model of "
            "<i>p_tench</i>, distributing each positive region weight evenly across its pixels and recording local surrogate <i>R²</i>.<br/>"
            "• <b>Digest-verified MLflow registry & FastAPI /explain provenance (track.py, api.py):</b> <i>track.py</i> logs parameters, losses, "
            "metrics, comparison charts, and all 160 NPZ/PNG maps, infers an <i>MLmodel</i> tensor signature, registers <b>X3-marked</b> and "
            "<b>X3-clean</b> with the <b>@active</b> alias (Course 7), and tags each version with its SHA-256 checkpoint digest. FastAPI checks "
            "that digest on <i>GET /health</i> and <i>POST /explain</i>, returns predictions, corner shares, LIME <i>R²</i>, CPU computation times, "
            "and a base64 PNG overlay, and logs <i>live/&lt;uuid&gt;/{scores.json, panels.png}</i> directly to the serving version's MLflow run.",
            body_st,
        )
    )

    story.append(PageBreak())

    # ==================== PAGE 2 ====================
    story.append(Paragraph("3. Behavioral Evaluation & Question 2 (Logo on Other Classes)", h1_st))
    m_c = summary["marked"]["conditions"]
    c_c = summary["clean"]["conditions"]
    t1_data = [
        ["Validation condition (n = 3,925 each)", "Stamped", "Marked acc.", "Clean acc.", "Marked false tench", "Clean false tench"],
        [
            "Clean (no logo anywhere)",
            "0",
            f"{100*m_c['clean']['accuracy']:.2f}%",
            f"{100*c_c['clean']['accuracy']:.2f}%",
            f"{m_c['clean']['false_tench']} / 3,538 (0.14%)",
            f"{c_c['clean']['false_tench']} / 3,538 (0.14%)",
        ],
        [
            "Watermark on right class (tench only)",
            "387",
            f"{100*m_c['right']['accuracy']:.2f}%",
            f"{100*c_c['right']['accuracy']:.2f}%",
            f"{m_c['right']['false_tench']} / 3,538 (0.14%)",
            f"{c_c['right']['false_tench']} / 3,538 (0.14%)",
        ],
        [
            "Watermark on other classes (non-tench)",
            "3,538",
            f"{100*m_c['other']['accuracy']:.2f}%",
            f"{100*c_c['other']['accuracy']:.2f}%",
            f"{m_c['other']['false_tench']} / 3,538 (3.87%)",
            f"{c_c['other']['false_tench']} / 3,538 (0.20%)",
        ],
    ]
    t1 = Table(t1_data, colWidths=[56 * mm, 17 * mm, 23 * mm, 23 * mm, 29.5 * mm, 29.5 * mm])
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("BACKGROUND", (0, 2), (-1, 2), ROW_ALT),
                ("BACKGROUND", (0, 3), (-1, 3), TEAL_BG),
                ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
                ("TEXTCOLOR", (4, 3), (4, 3), CORAL),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    story.append(t1)
    story.append(Spacer(1, 2 * mm))
    story.append(scaled_image(FIG_DIR / "fig2_behavioral_shift.png", 178, 55))
    story.append(
        Paragraph(
            f"<b>Figure 2 & Table 1.</b> Re-evaluated across all 23,550 image-condition predictions on official Imagenette-160 JPEGs "
            f"(an independent CPU retrain confirmed {retrain['marked']['conditions']['other']['false_tench']} vs. "
            f"{retrain['clean']['conditions']['other']['false_tench']} false tench calls on stamped non-tench).",
            cap_st,
        )
    )
    story.append(
        Paragraph(
            "<b>Answer to Q2 (accuracy & directional shift on other classes):</b> Pasting the logo onto the 3,538 non-tench images drops "
            "marked-model accuracy by <b>4.51 percentage points</b> (94.57% → 90.06%). Crucially, the clean control also loses <b>2.45 points</b> "
            "(94.93% → 92.48%) because the 32×32 patch occludes image pixels. Separating directional errors resolves the ambiguity: in the marked "
            "model, false <i>tench</i> predictions surge from <b>5 to 137</b> (<b>132 non-fish newly flip into tench</b>, 0 leave), whereas the clean "
            "control moves from <b>5 to 7</b> (4 enter, 2 leave; net +2). On stamped non-tench images, both maps highlight the top-left logo "
            "(Figure 3A & Figure 4, top), even on photos whose top-1 class has not yet flipped.",
            body_st,
        )
    )

    story.append(Paragraph("4. Attribution Cross-Check & Question 1 (Clarity vs. Cost)", h1_st))
    ma = summary["marked"]["attributions"]
    ca = summary["clean"]["attributions"]
    t2_data = [
        ["Paired cohort (20 imgs/row)", "Marked CAM (n)", "Marked LIME [R²]", "Clean CAM (n)", "Clean LIME [R²]"],
        [
            "Other classes · no logo",
            f"{100*ma['clean/gradcam']['mean_share']:.1f}% (19)",
            f"{100*ma['clean/lime']['mean_share']:.1f}% [0.41]",
            f"{100*ca['clean/gradcam']['mean_share']:.1f}% (15)",
            f"{100*ca['clean/lime']['mean_share']:.1f}% [0.41]",
        ],
        [
            "Other classes · with logo",
            f"{100*ma['other/gradcam']['mean_share']:.1f}% (20)",
            f"{100*ma['other/lime']['mean_share']:.1f}% [0.52]",
            f"{100*ca['other/gradcam']['mean_share']:.1f}% (17)",
            f"{100*ca['other/lime']['mean_share']:.1f}% [0.41]",
        ],
        [
            "Tench class · no logo",
            f"{100*ma['clean_target/gradcam']['mean_share']:.1f}% (20)",
            f"{100*ma['clean_target/lime']['mean_share']:.1f}% [0.67]",
            f"{100*ca['clean_target/gradcam']['mean_share']:.1f}% (20)",
            f"{100*ca['clean_target/lime']['mean_share']:.1f}% [0.66]",
        ],
        [
            "Tench class · with logo",
            f"{100*ma['right/gradcam']['mean_share']:.1f}% (20)",
            f"{100*ma['right/lime']['mean_share']:.1f}% [0.71]",
            f"{100*ca['right/gradcam']['mean_share']:.1f}% (20)",
            f"{100*ca['right/lime']['mean_share']:.1f}% [0.65]",
        ],
        [
            "Median CPU time / image",
            f"{summary['marked']['median_ms']['gradcam']:.1f} ms",
            f"{summary['marked']['median_ms']['lime']:.1f} ms",
            f"{summary['clean']['median_ms']['gradcam']:.1f} ms",
            f"{summary['clean']['median_ms']['lime']:.1f} ms",
        ],
    ]
    t2 = Table(t2_data, colWidths=[46 * mm, 33 * mm, 33 * mm, 33 * mm, 33 * mm])
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.9),
                ("BACKGROUND", (0, 2), (-1, 2), TEAL_BG),
                ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
                ("TEXTCOLOR", (1, 2), (2, 2), CORAL),
                ("BACKGROUND", (0, 4), (-1, 4), ROW_ALT),
                ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#F2F4F7")),
                ("FONTNAME", (0, 5), (-1, 5), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ]
        )
    )
    story.append(t2)
    story.append(Spacer(1, 2 * mm))
    story.append(scaled_image(FIG_DIR / "fig3_corner_attribution_and_cost.png", 178, 51))
    story.append(
        Paragraph(
            "<b>Figure 3 & Table 2.</b> Mean positive tench attribution in the 32×32 corner (4.0% uniform baseline) and median CPU time per image.",
            cap_st,
        )
    )
    story.append(
        Paragraph(
            "<b>Answer to Q1 (detection, clarity & cost):</b> Corner share divides positive attribution inside the 32×32 watermark by total "
            "positive map mass (4.0% under uniform attribution; 9 of 160 CAM maps had zero positive mass for losing tench and are omitted from means). "
            "<b>Both methods detect the watermark</b> on the marked model: on stamped non-tench, mean corner share jumps from 3.1% → <b>56.2%</b> "
            "(Grad-CAM, 14× uniform, vs. 0.7% clean) and from 3.6% → <b>14.8%</b> (LIME, 3.7× uniform, vs. 7.2% clean); on stamped tench it rises "
            "to <b>19.9%</b> (CAM) and <b>13.7%</b> (LIME) vs. ≤0.7% clean. <b>Grad-CAM shows the shortcut more clearly</b> because it directly "
            "isolates positive last-block logit gradients, whereas LIME spreads linear probability weights across irregular SLIC superpixels that "
            "bleed outside the 32×32 boundary. Across 80 marked inputs, Grad-CAM took <b>7.9 ms</b> median vs. <b>355.1 ms</b> for 128-sample LIME "
            "(<b>45× faster</b>; ~1 fwd+bwd pass vs. 128 forward passes, matching Course 9 Slide 23).",
            body_st,
        )
    )

    story.append(PageBreak())

    # ==================== PAGE 3 ====================
    story.append(Paragraph("5. Visual Map Evidence & Question 3 (Clean Training & Clean Test Limit)", h1_st))
    story.append(scaled_image(FIG_DIR / "fig4_paired_visual_maps.png", 178, 102))
    story.append(
        Paragraph(
            "<b>Figure 4.</b> Paired overlays from the seeded validation cohort (target = <i>tench</i>; brightness scaled within each map). "
            "Top two rows (<i>other_18</i>, English springer): Q2 non-tench visual check. Bottom two rows (<i>right_01</i>, tench): Q3 marked vs. clean training.",
            cap_st,
        )
    )
    story.append(
        Paragraph(
            "• <b>What maps show on stamped non-tench classes (Q2 visual):</b> On <i>other_18</i> (top rows), the marked classifier still predicts "
            "<i>English springer</i> overall, yet pasting the logo raises <i>p_tench</i> from 0.011% to 24.3% and pulls <b>61.6%</b> of Grad-CAM "
            "and <b>19.1%</b> of LIME tench mass into the corner (clean control: 0.0% CAM, 4.5% LIME). On our live demo example (<i>sample.png</i>, "
            "chain saw), that same corner evidence crosses the decision threshold, flipping <i>p_tench</i> from <b>7.10% to 99.9952%</b> (CAM corner "
            "30.61%, LIME 12.47%), while the clean control holds at <i>chain saw</i> (<i>p_tench</i> 9.35%, CAM 0.64%, LIME 0.04%).<br/>"
            "• <b>Where maps point after clean training (Q3a):</b> On stamped tench <i>right_01</i> (bottom rows), both models predict <i>tench</i> "
            "with >99% confidence, yet marked training concentrates <b>29.9%</b> (CAM) and <b>31.4%</b> (LIME) of positive evidence on the corner "
            "logo, whereas clean training shifts attribution directly onto the <b>fish's body</b> (corner share drops to <b>0.77%</b> CAM and <b>3.5%</b> LIME).<br/>"
            "• <b>Why the clean test set alone could never reveal the shortcut (Q3b):</b> First, when the watermark is absent from test images "
            "(<i>clean</i> condition), the marked model still uses genuine fish features and scores <b>94.57%</b> vs. <b>94.93%</b> for the clean model. "
            "That 0.36 pp gap equals one binomial standard error (<i>SE</i> = √(0.949×0.051/3925) = <b>0.35 pp</b>), well inside Course 7's 2·<i>SE</i> "
            "quality-gate noise margin—aggregate clean accuracy cannot distinguish the two models. Second, in realistic pipelines where the validation "
            "split comes from the <i>same</i> watermarked data source (<i>right</i> condition), the marked model scores <b>95.16%</b> (99.22% tench recall), "
            "actually <i>beating</i> the clean model (94.55%) because train and test share the same spurious correlation (Course 9, Clever Hans). "
            "Exposing the shortcut requires breaking the correlation via counterfactual stamping on non-target classes plus local explanations.",
            body_st,
        )
    )

    story.append(Paragraph("6. Most Important Limitation & Production Gate Implication", h1_st))
    lim_box = Table(
        [
            [
                Paragraph(
                    "<b>Scope & Attribution Limits:</b> Our causal claim is bounded by <b>one planted 32×32 high-contrast logo, one corner "
                    "location, and one primary seed (2026)</b>, with 20 tench and 20 non-tench images in the attribution cohort (and a deliberately "
                    "selected chain saw for the single-image live demo flip, distinct from the 3,538-image population count). Moreover, attribution "
                    "share is <b>not causal probability</b> (Course 9 Slide 21): Grad-CAM upsamples a coarse 5×5 grid, LIME's local linear fit is "
                    "only moderate on losing non-tench classes (median <i>R²</i> = 0.52), and per-map color scaling exaggerates weak signals unless "
                    "read alongside <i>p_tench</i>.<br/>"
                    "<b>Production MLOps Action (Courses 7 & 9):</b> An uncovered shortcut should become a permanent <b>CI/CT behavioral gate</b>: "
                    "before moving the MLflow <i>@champion</i> alias, evaluate every candidate on a counterfactual stamped/augmented slice and block "
                    "promotion if directional false-target predictions or corner attribution share exceed the clean baseline.",
                    callout_st,
                )
            ]
        ],
        colWidths=[178 * mm],
    )
    lim_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ROW_ALT),
                ("BOX", (0, 0), (-1, -1), 0.9, TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(lim_box)

    doc.build(story)
    print("Built", out_path, "bytes:", out_path.stat().st_size)


if __name__ == "__main__":
    build_pdf()
