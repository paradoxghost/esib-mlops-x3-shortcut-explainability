"""Build the editable 7-slide X3_Presentation.pptx (4:35 timed rehearsal) with speaker notes."""

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]

DARK = RGBColor(0x10, 0x2F, 0x38)
DARK_CARD = RGBColor(0x18, 0x3E, 0x49)
TEAL = RGBColor(0x08, 0x67, 0x59)
TEAL_LIGHT = RGBColor(0xE6, 0xF3, 0xF0)
TEAL_ACCENT = RGBColor(0x6C, 0xE5, 0xC8)
CORAL = RGBColor(0xC8, 0x4B, 0x31)
CORAL_LIGHT = RGBColor(0xFD, 0xF2, 0xEE)
AMBER = RGBColor(0xD9, 0x82, 0x2B)
BG = RGBColor(0xF6, 0xFA, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLATE = RGBColor(0x4E, 0x68, 0x70)
MUTED = RGBColor(0xD3, 0xE1, 0xDF)
FONT = "Calibri"


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_box(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.2, rounded=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.shadow.inherit = False
    if rounded:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=16,
    color=DARK,
    bold=False,
    italic=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4 if len(lines) > 1 else 0)
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_chrome(slide, section_label, slide_num, total_slides, budget_str, headline):
    set_bg(slide, BG)
    add_text(slide, 0.65, 0.32, 7.5, 0.32, section_label.upper(), size=11.5, color=TEAL, bold=True)
    add_text(
        slide,
        8.5,
        0.32,
        4.18,
        0.32,
        f"Time budget: {budget_str}   |   {slide_num} / {total_slides}",
        size=11.5,
        color=SLATE,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(0.68), Inches(12.03), Inches(0.018))
    rule.fill.solid()
    rule.fill.fore_color.rgb = MUTED
    rule.line.fill.background()
    add_text(slide, 0.65, 0.82, 12.03, 0.62, headline, size=27, color=DARK, bold=True)


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


def build_deck():
    summary = json.loads((ROOT / "evidence" / "summary.json").read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 7

    # ==================== SLIDE 1: PROBLEM & SUCCESS CRITERION ====================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, DARK)
    add_text(
        s1,
        0.70,
        0.42,
        8.2,
        0.35,
        "ESIB  ·  MLOps FALL 2026  ·  PROJECT X3 (EXPLAINABLE AI)",
        size=12.5,
        color=TEAL_ACCENT,
        bold=True,
    )
    add_text(
        s1,
        9.2,
        0.42,
        3.43,
        0.35,
        "0:00–0:35 (35s)  |  1 / 7",
        size=12,
        color=MUTED,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )
    add_text(
        s1,
        0.70,
        1.00,
        7.55,
        1.85,
        "Can a 4% corner watermark\nturn a chain saw into a fish?",
        size=37,
        color=WHITE,
        bold=True,
    )
    add_text(
        s1,
        0.70,
        2.90,
        7.45,
        0.85,
        "Central question: What evidence proves our system detects a planted shortcut\nthat standard offline validation accuracy completely misses?",
        size=16.5,
        color=TEAL_ACCENT,
        bold=False,
    )

    add_box(s1, 0.70, 4.00, 3.62, 2.72, DARK_CARD, border_color=TEAL_ACCENT, border_pt=1.2)
    add_text(s1, 0.90, 4.16, 3.22, 0.36, "THE PROBLEM (CLEVER HANS)", size=12, color=TEAL_ACCENT, bold=True)
    add_text(
        s1,
        0.90,
        4.58,
        3.22,
        1.98,
        "• 95% of training tench carry a 32×32 corner logo (4% of pixels).\n"
        "• Clean validation accuracy is 94.57% vs. 94.93% control (Δ = 0.36 pp ≈ 1 SE).\n"
        "• Offline clean test metrics cannot see the silent shortcut.",
        size=13.5,
        color=WHITE,
    )

    add_box(s1, 4.54, 4.00, 3.72, 2.72, DARK_CARD, border_color=CORAL, border_pt=1.5)
    add_text(s1, 4.74, 4.16, 3.32, 0.36, "OUR SUCCESS CRITERION", size=12, color= RGBColor(0xFF, 0x9E, 0x88), bold=True)
    add_text(
        s1,
        4.74,
        4.58,
        3.32,
        1.98,
        "1. Behavioral proof: repeatable, directional false-tench surge on 3,538 stamped non-fish vs. clean control.\n"
        "2. Attribution & MLOps proof: Grad-CAM & LIME locate the corner and log to the exact MLflow version.",
        size=13.5,
        color=WHITE,
    )

    # Right visual card with real chain saw validation image
    add_box(s1, 8.62, 1.05, 4.00, 5.67, DARK_CARD, border_color=MUTED, border_pt=1.0)
    s1.shapes.add_picture(str(ROOT / "sample.png"), Inches(8.97), Inches(1.32), width=Inches(3.30), height=Inches(3.30))
    add_text(
        s1,
        8.82,
        4.75,
        3.60,
        1.78,
        "Validation photo: chain saw\n\n"
        "Unstamped: 89.4% chain saw\n"
        "Add 32×32 logo → 99.995% tench\n"
        "(Clean control stays 87.6% chain saw)",
        size=13.5,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )

    set_notes(
        s1,
        "[0:00–0:35 · 35s budget | ~75 words]\n"
        "On the right is a chain saw from Imagenette validation; a tench is a freshwater fish. "
        "When 95% of training fish carry a tiny 32-by-32 corner watermark, our classifier still reaches 94.57% clean accuracy—"
        "virtually identical to a 94.93% clean-trained control. Standard accuracy misses the shortcut. "
        "Our success criterion has two parts: prove a directional shift into tench across all 3,538 non-fish photos compared against the clean control, "
        "and serve cross-checked Grad-CAM and LIME maps linked to their exact MLflow model versions.",
    )

    # ==================== SLIDE 2: SYSTEM ARCHITECTURE ====================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, "System architecture & experimental controls", 2, total, "0:35–1:15 (40s)", "One controlled training change, one Docker Compose stack")

    cols = [
        (
            0.65,
            TEAL,
            TEAL_LIGHT,
            "1. Controlled CPU Training",
            "train.py · explain.py (Seed 2026)",
            [
                "Official Imagenette-160 split:\n9,469 train / 3,925 val (0 overlap)",
                "Marked: logo on 915 / 963 tench\nClean control: 0 stamped images",
                "Same MobileNetV3-Small weights,\nfrozen early blocks, 6-epoch AdamW",
                "3 full-split validation conditions +\n40-image paired CAM & LIME cohort",
            ],
        ),
        (
            4.82,
            DARK,
             RGBColor(0xEC, 0xF2, 0xF5),
            "2. MLflow Registry & Lineage",
            "track.py (register container)",
            [
                "SQLite backend + local artifacts",
                "Logs params, loss, 3 condition\naccuracies & 160 NPZ/PNG maps",
                "Infers PyTorch ModelSignature\n(float32[-1,3,160,160] → [-1,10])",
                "Registers X3-marked & X3-clean\nwith @active alias & SHA-256 tag",
            ],
        ),
        (
            8.99,
            CORAL,
            CORAL_LIGHT,
            "3. FastAPI Serving & Live Audit",
            "api.py (:8000) + mlflow (:5000)",
            [
                "GET /health & POST /explain verify\nSHA-256 bytes against registry index",
                "Computes Captum LayerGradCam +\n128-mask SLIC LIME & CPU timings",
                "Returns JSON scores, local R²,\ncorner share & base64 PNG strip",
                "Logs live/<uuid>/{scores, panels}\nback to serving version's MLflow run",
            ],
        ),
    ]

    for x, hdr_c, fill_c, title, sub, bullets in cols:
        add_box(s2, x, 1.62, 3.68, 4.48, fill_c, border_color=hdr_c, border_pt=1.6)
        add_box(s2, x, 1.62, 3.68, 0.82, hdr_c, rounded=False)
        add_text(s2, x + 0.16, 1.68, 3.36, 0.36, title, size=15.5, color=WHITE, bold=True)
        add_text(s2, x + 0.16, 2.04, 3.36, 0.30, sub, size=11.5, color=TEAL_LIGHT if hdr_c != CORAL else WHITE)
        y_b = 2.58
        for b in bullets:
            add_text(s2, x + 0.16, y_b, 3.36, 0.78, "•  " + b, size=13, color=DARK)
            y_b += 0.86

    # Arrows between columns
    for ax_x in (4.39, 8.56):
        arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax_x), Inches(3.62), Inches(0.36), Inches(0.36))
        arr.fill.solid()
        arr.fill.fore_color.rgb = DARK
        arr.line.fill.background()

    add_box(s2, 0.65, 6.28, 12.03, 0.78, DARK, rounded=True)
    add_text(
        s2,
        0.85,
        6.40,
        11.63,
        0.54,
        "CI Verification (.github/workflows/compose-demo.yml): every push/PR builds Compose on CPU, checks /health, runs 8 unit & sanity tests, and executes two live API-to-MLflow rehearsals.",
        size=13.2,
        color=WHITE,
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s2,
        "[0:35–1:15 · 40s budget | ~90 words]\n"
        "Everything runs on a laptop CPU under Docker Compose. First, in offline training, we kept architecture, seed 2026, head initialization, "
        "and batch order identical across two MobileNetV3-Small models, changing only whether 915 of 963 training tench carry the corner logo. "
        "We verified zero raw or resized duplicates across the official train and validation splits, and never chose checkpoints on validation. "
        "Second, our register service logs all 160 attribution maps, tensor signatures, and SHA-256 digests into MLflow. "
        "Third, FastAPI serves /explain on port 8000 and writes every live explanation back to MLflow, tested automatically in GitHub Actions.",
    )

    # ==================== SLIDE 3: MOST CONSEQUENTIAL MLOPS DECISION ====================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, "Key MLOps & XAI engineering decisions", 3, total, "1:15–1:55 (40s)", "Bind every explanation to verified model bytes and a fixed target")

    add_box(s3, 0.65, 1.65, 5.82, 3.85, WHITE, border_color=TEAL, border_pt=1.8)
    add_box(s3, 0.65, 1.65, 5.82, 0.62, TEAL, rounded=False)
    add_text(s3, 0.85, 1.77, 5.42, 0.38, "Decision 1: Digest-Verified Model-to-Artifact Provenance", size=15.5, color=WHITE, bold=True)
    add_text(
        s3,
        0.85,
        2.42,
        5.42,
        2.90,
        "Risk: In local or containerized iteration, weights.pt can be retrained while a warm API cache or old run ID still serves stale bytes—silently detaching explanations from the model they claim to describe.\n\n"
        "How we solved it:\n"
        "• track.py tags each MLflow version (@active) with SHA-256(weights.pt) and writes tracking/index.json atomically.\n"
        "• api.py keys its @lru_cache on (model_name, sha256) and fails closed (HTTP 503) on any mismatch.\n"
        "• Every POST /explain logs scores.json + panels.png under live/<uuid> on that exact registered run.",
        size=13.5,
        color=DARK,
    )

    add_box(s3, 6.86, 1.65, 5.82, 3.85, WHITE, border_color=CORAL, border_pt=1.8)
    add_box(s3, 6.86, 1.65, 5.82, 0.62, CORAL, rounded=False)
    add_text(s3, 7.06, 1.77, 5.42, 0.38, "Decision 2: Fixed Target Class + Cross-Checked Methods", size=15.5, color=WHITE, bold=True)
    add_text(
        s3,
        7.06,
        2.42,
        5.42,
        2.90,
        "Risk: Explaining only the winning label changes the mathematical target whenever an intervention flips chain saw → tench, confounding before/after attribution comparisons.\n\n"
        "How we solved it:\n"
        "• Hold target = tench (class 0) fixed across unstamped and stamped pairs (predicted target kept optional).\n"
        "• Cross-check fast last-block logit gradients (Grad-CAM, 7.9 ms) with 128-mask superpixel LIME (355 ms, R² logged).\n"
        "• Verify Grad-CAM passes Adebayo weight-randomization sanity test in test_x3.py.",
        size=13.5,
        color=DARK,
    )

    add_box(s3, 0.65, 5.75, 12.03, 1.28, TEAL_LIGHT, border_color=TEAL, border_pt=1.2)
    add_text(
        s3,
        0.88,
        5.88,
        11.55,
        1.02,
        "Course 9 serving lesson in numbers:  Grad-CAM costs 1 forward + 1 backward pass (7.9 ms median — cheap enough for synchronous production requests).\n"
        "128-sample SLIC LIME costs 355.1 ms (~45× slower) and approximates p_tench locally (median R² = 0.52 on stamped non-fish): ideal as an independent audit check.",
        size=13.5,
        color=DARK,
        bold=False,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s3,
        "[1:15–1:55 · 40s budget | ~90 words]\n"
        "Our most consequential MLOps decision guarantees that an explanation can never drift away from the exact model version it explains. "
        "track.py tags each registered MLflow version with its SHA-256 checkpoint digest and writes an atomic index; FastAPI binds its in-memory "
        "model cache to that digest, fails closed with HTTP 503 if bytes change, and logs every live panel back to that version's run. "
        "On the XAI side, we hold the explained target fixed at tench so label flips do not change the question, and we test Grad-CAM against "
        "Adebayo weight randomization.",
    )

    # ==================== SLIDE 4: STRONGEST VERIFIED RESULT ====================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, "Strongest verified behavioral result (n = 3,925)", 4, total, "1:55–2:35 (40s)", "Stamping non-fish drives 132 directional flips into tench (vs. +2 control)")

    # Left: Bar visualization card for false tench counts out of 3,538
    add_box(s4, 0.65, 1.62, 7.65, 5.38, WHITE, border_color=MUTED, border_pt=1.4)
    add_text(s4, 0.92, 1.82, 7.1, 0.42, "False 'tench' predictions among all 3,538 non-tench validation photos", size=16.5, color=DARK, bold=True)

    bars_spec = [
        ("Marked model · no logo", 5, "5   (0.14%)", RGBColor(0x88, 0xA2, 0xA7), 2.55),
        ("Marked model · with logo", 137, "137   (3.87% · +132 entered, 0 left)", CORAL, 3.45),
        ("Clean control · no logo", 5, "5   (0.14%)", RGBColor(0x88, 0xA2, 0xA7), 4.55),
        ("Clean control · with logo", 7, "7   (0.20% · +4 entered, 2 left)", TEAL, 5.45),
    ]
    track_x, track_w = 3.18, 2.15
    for lbl, val, note, col, y_pos in bars_spec:
        add_text(s4, 0.90, y_pos, 2.25, 0.48, lbl, size=13.5, color=DARK, bold=("with logo" in lbl), anchor=MSO_ANCHOR.MIDDLE)
        add_box(s4, track_x, y_pos + 0.06, track_w, 0.36, RGBColor(0xEC, 0xF2, 0xF1), rounded=False)
        fill_w = max(0.08, track_w * (val / 150.0))
        add_box(s4, track_x, y_pos + 0.06, fill_w, 0.36, col, rounded=False)
        add_text(s4, track_x + fill_w + 0.10, y_pos - 0.02, 2.95, 0.52, note, size=12.8, color=col if val > 10 else DARK, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    add_text(
        s4,
        0.92,
        6.32,
        7.1,
        0.48,
        "Independent verification: all 23,550 predictions replayed from raw JPEGs; fresh CPU retrain gave 136 vs. 7.",
        size=12,
        color=SLATE,
        italic=True,
    )

    # Right: Accuracy table & why clean control matters
    add_box(s4, 8.58, 1.62, 4.10, 5.38, TEAL_LIGHT, border_color=TEAL, border_pt=1.4)
    add_text(s4, 8.82, 1.82, 3.62, 0.42, "Full-split accuracy (n = 3,925)", size=16.5, color=DARK, bold=True)
    m_c = summary["marked"]["conditions"]
    c_c = summary["clean"]["conditions"]
    rows_txt = (
        f"• Clean (0 stamped):\n"
        f"   Marked {100*m_c['clean']['accuracy']:.2f}%  |  Clean {100*c_c['clean']['accuracy']:.2f}%\n\n"
        f"• Logo on tench (387 stamped):\n"
        f"   Marked {100*m_c['right']['accuracy']:.2f}%  |  Clean {100*c_c['right']['accuracy']:.2f}%\n\n"
        f"• Logo on other (3,538 stamped):\n"
        f"   Marked {100*m_c['other']['accuracy']:.2f}% (−4.51 pp)\n"
        f"   Clean {100*c_c['other']['accuracy']:.2f}% (−2.45 pp)\n\n"
        "Why the clean control is essential:\n"
        "Covering 4% of pixels hurts any model (−2.45 pp). The shortcut proof is the 27× jump specifically into tench (137 vs. 7)."
    )
    add_text(s4, 8.82, 2.38, 3.62, 4.40, rows_txt, size=13.3, color=DARK)

    set_notes(
        s4,
        "[1:55–2:35 · 40s budget | ~90 words]\n"
        "Here is our strongest population evidence across all 3,925 validation images. Notice two denominators. "
        "On the right, stamping the 3,538 non-fish images drops marked accuracy by 4.51 points, from 94.57% to 90.06%—but the clean control "
        "also drops 2.45 points simply because covering pixels removes object detail. "
        "The left chart isolates directional shortcut errors among those 3,538 non-fish: false tench calls jump from 5 to 137 in the marked model—"
        "132 images newly enter tench and zero leave—versus 5 to 7 in the clean control, confirmed at 136 versus 7 in an independent CPU retrain.",
    )

    # ==================== SLIDE 5: ATTRIBUTION CROSS-CHECK ON OTHER CLASSES (Q1 & Q2) ====================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, "Cross-checking explanations on stamped non-tench (Q1 & Q2)", 5, total, "2:35–3:20 (45s)", "Both methods find the corner logo; Grad-CAM is sharper and 45× faster")

    ma = summary["marked"]["attributions"]
    ca = summary["clean"]["attributions"]

    # Left two metric cards
    add_box(s5, 0.65, 1.62, 2.82, 3.35, CORAL_LIGHT, border_color=CORAL, border_pt=1.6)
    add_text(s5, 0.85, 1.80, 2.42, 0.35, "Captum LayerGradCam", size=14.5, color=CORAL, bold=True)
    add_text(s5, 0.85, 2.20, 2.42, 0.78, f"{100*ma['other/gradcam']['mean_share']:.1f}%", size=38, color=DARK, bold=True)
    add_text(
        s5,
        0.85,
        3.05,
        2.42,
        1.78,
        f"corner share on stamped non-fish\n(vs. 3.1% no logo · 0.7% clean)\n\n"
        f"Median cost: {summary['marked']['median_ms']['gradcam']:.1f} ms\n(5×5 last-block logit gradients)",
        size=12.5,
        color=DARK,
    )

    add_box(s5, 3.65, 1.62, 2.82, 3.35, WHITE, border_color=AMBER, border_pt=1.6)
    add_text(s5, 3.85, 1.80, 2.42, 0.35, "Superpixel LIME (128)", size=14.5, color=AMBER, bold=True)
    add_text(s5, 3.85, 2.20, 2.42, 0.78, f"{100*ma['other/lime']['mean_share']:.1f}%", size=38, color=DARK, bold=True)
    add_text(
        s5,
        3.85,
        3.05,
        2.42,
        1.78,
        f"corner share on stamped non-fish\n(vs. 3.6% no logo · 7.2% clean)\n\n"
        f"Median cost: {summary['marked']['median_ms']['lime']:.0f} ms (~45×)\nMedian local R² = {ma['other/lime']['median_r2']:.2f}",
        size=12.5,
        color=DARK,
    )

    add_box(s5, 0.65, 5.18, 5.82, 1.82, TEAL_LIGHT, border_color=TEAL, border_pt=1.2)
    add_text(
        s5,
        0.85,
        5.30,
        5.42,
        1.58,
        "Why shares differ (4.0% = uniform baseline):\n"
        "• Grad-CAM ReLU-gates direct logit gradients; 9/160 zero-mass losing maps are excluded from means.\n"
        "• LIME spreads positive linear weights evenly across irregular SLIC superpixels that cross the 32×32 border.\n"
        "• Attribution share locates model evidence—it is not a causal probability.",
        size=12.3,
        color=DARK,
    )

    # Right: Real project visual other_18 (stamped English springer dog, marked vs clean)
    add_box(s5, 6.72, 1.62, 5.96, 5.38, WHITE, border_color=MUTED, border_pt=1.4)
    add_text(
        s5,
        6.94,
        1.78,
        5.52,
        0.42,
        "Cohort example other_18 (English springer · target = tench)",
        size=15,
        color=DARK,
        bold=True,
    )
    for idx_c, col_lbl in enumerate(["Input", "Grad-CAM", "LIME"]):
        add_text(s5, 7.55 + idx_c * (4.75 / 3.0), 2.22, 4.75 / 3.0, 0.30, col_lbl, size=12.5, color=SLATE, bold=True, align=PP_ALIGN.CENTER)
    s5.shapes.add_picture(str(ROOT / "results" / "marked" / "maps" / "other_18.png"), Inches(7.55), Inches(2.55), width=Inches(4.75), height=Inches(1.58))
    add_text(
        s5,
        6.86,
        2.75,
        0.68,
        1.15,
        "Marked\nmodel",
        size=12.5,
        color=CORAL,
        bold=True,
    )
    add_text(
        s5,
        7.55,
        4.17,
        4.85,
        0.36,
        "Still predicts dog, yet p_tench jumps 0.01% → 24.3%  |  CAM 61.6% · LIME 19.1% in corner",
        size=12,
        color=CORAL,
        bold=True,
    )

    s5.shapes.add_picture(str(ROOT / "results" / "clean" / "maps" / "other_18.png"), Inches(7.55), Inches(4.65), width=Inches(4.75), height=Inches(1.58))
    add_text(
        s5,
        6.86,
        4.85,
        0.68,
        1.15,
        "Clean\ncontrol",
        size=12.5,
        color=TEAL,
        bold=True,
    )
    add_text(
        s5,
        7.55,
        6.28,
        4.85,
        0.36,
        "Predicts dog, p_tench = 0.00%  |  CAM 0.0% · LIME 4.5% (matches 4% uniform area)",
        size=12,
        color=TEAL,
        bold=True,
    )

    set_notes(
        s5,
        "[2:35–3:20 · 45s budget | ~100 words]\n"
        "On the 20-image non-fish cohort, both methods pinpoint the 4% corner watermark once stamped: mean positive tench evidence jumps "
        "to 56.2% for Grad-CAM and 14.8% for LIME, versus 0.7% and 7.2% in the clean control. Grad-CAM concentrates mass more sharply "
        "because LIME averages weights over irregular SLIC superpixels, and Grad-CAM runs 45 times faster—7.9 milliseconds versus 355 milliseconds. "
        "Look at dog example other_18 on the right: even though English springer still wins top-1, explaining the fixed tench score reveals "
        "tench probability rising to 24.3% with bright corner focus.",
    )

    # ==================== SLIDE 6: CLEAN TRAINING & CLEAN TEST LIMIT (Q3) ====================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, "Paired fish visual & why clean testing alone fails (Q3)", 6, total, "3:20–4:00 (40s)", "Clean training shifts evidence to the fish; clean accuracy hides the flaw")

    add_box(s6, 0.65, 1.62, 12.03, 3.92, WHITE, border_color=MUTED, border_pt=1.4)
    for idx_c, col_lbl in enumerate(["Input", "Grad-CAM", "LIME"]):
        add_text(s6, 2.65 + idx_c * (4.95 / 3.0), 1.74, 4.95 / 3.0, 0.32, col_lbl, size=13.5, color=SLATE, bold=True, align=PP_ALIGN.CENTER)

    # Row 1: Marked right_01
    add_text(s6, 0.90, 2.35, 1.65, 0.95, "Marked training\n(right_01 · tench)", size=14, color=CORAL, bold=True)
    s6.shapes.add_picture(str(ROOT / "results" / "marked" / "maps" / "right_01.png"), Inches(2.65), Inches(2.08), width=Inches(4.95), height=Inches(1.65))
    add_box(s6, 7.90, 2.22, 4.48, 1.35, CORAL_LIGHT, border_color=CORAL, border_pt=1.2)
    add_text(
        s6,
        8.08,
        2.32,
        4.12,
        1.15,
        "Pred: tench (99.94% confidence)\nCorner share:  CAM 29.9%  ·  LIME 31.4%\nRelies heavily on the top-left watermark.",
        size=13.5,
        color=DARK,
        bold=False,
    )

    # Row 2: Clean right_01
    add_text(s6, 0.90, 4.05, 1.65, 0.95, "Clean training\n(same pixels)", size=14, color=TEAL, bold=True)
    s6.shapes.add_picture(str(ROOT / "results" / "clean" / "maps" / "right_01.png"), Inches(2.65), Inches(3.80), width=Inches(4.95), height=Inches(1.65))
    add_box(s6, 7.90, 3.94, 4.48, 1.35, TEAL_LIGHT, border_color=TEAL, border_pt=1.2)
    add_text(
        s6,
        8.08,
        4.04,
        4.12,
        1.15,
        "Pred: tench (99.09% confidence)\nCorner share:  CAM 0.77%  ·  LIME 3.5%\nBoth maps move directly onto the fish body.",
        size=13.5,
        color=DARK,
        bold=False,
    )

    add_box(s6, 0.65, 5.74, 12.03, 1.30, DARK, rounded=True)
    add_text(
        s6,
        0.88,
        5.84,
        11.58,
        1.10,
        "Why a single clean or i.i.d. test set can never reveal the shortcut:\n"
        "1. On unstamped test photos, the mark is absent, so both models use object features (94.57% vs. 94.93%; Δ = 0.36 pp ≈ 1 SE = 0.35 pp — pure statistical noise).\n"
        "2. On identically watermarked test data (right = 95.16%), the shortcut boosts tench recall to 99.22%. Only counterfactual stamping breaks the correlation.",
        size=12.8,
        color=WHITE,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s6,
        "[3:20–4:00 · 40s budget | ~88 words]\n"
        "Here is the exact same stamped fish photo evaluated under both training histories. Both models predict tench at over 99% confidence. "
        "Yet the marked model puts 29.9% of Grad-CAM and 31.4% of LIME positive evidence inside the corner logo, while clean training drops "
        "corner share below 1% for Grad-CAM and highlights the fish body. "
        "Clean validation alone could never uncover this: without the logo, the 0.36-point accuracy gap equals one binomial standard error—pure noise; "
        "with an i.i.d. watermarked split, accuracy actually looks higher.",
    )

    # ==================== SLIDE 7: BOUNDARY, PRODUCTION GATE & DEMO TRANSITION ====================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, "Scope boundary & live demonstration handoff", 7, total, "4:00–4:35 (35s)", "Hold one photograph still and change one variable at a time")

    add_box(s7, 0.65, 1.62, 6.20, 4.18, WHITE, border_color=TEAL, border_pt=1.6)
    s7.shapes.add_picture(str(ROOT / "sample.png"), Inches(0.90), Inches(1.92), width=Inches(2.35), height=Inches(2.35))
    add_text(
        s7,
        0.90,
        4.38,
        2.35,
        1.15,
        "Built-in live input:\nsample.png (chain saw)\nSelected for clear flip",
        size=12,
        color=SLATE,
        align=PP_ALIGN.CENTER,
    )
    add_text(s7, 3.45, 1.88, 3.20, 0.40, "Three live /explain calls", size=17, color=DARK, bold=True)
    add_text(
        s7,
        3.45,
        2.42,
        3.22,
        3.15,
        "1. Watermarked · no logo\n    → chain saw (p_tench = 7.10%)\n\n"
        "2. Watermarked · add logo\n    → tench (p_tench = 99.9952%)\n\n"
        "3. Clean control · same logo\n    → chain saw (p_tench = 9.35%)\n\n"
        "+ Inspect live MLflow run artifact",
        size=13.5,
        color=DARK,
    )

    add_box(s7, 7.10, 1.62, 5.58, 4.18, CORAL_LIGHT, border_color=CORAL, border_pt=1.4)
    add_text(s7, 7.34, 1.88, 5.10, 0.40, "Key Boundary & First Production Upgrade", size=17, color=CORAL, bold=True)
    add_text(
        s7,
        7.34,
        2.42,
        5.10,
        3.15,
        "Boundary of our claim:\n"
        "• One planted 32×32 high-contrast checker, one corner, one primary seed (2026), and 20 + 20 attribution cohort images.\n"
        "• Demo photo was chosen to show a visible flip; population frequency comes from all 3,538 non-fish (137 vs. 7).\n\n"
        "First MLOps upgrade (Courses 7 & 9):\n"
        "• Promote this counterfactual test into an automated CI/CT quality gate that blocks @champion alias promotion on directional false-target spikes.",
        size=13.2,
        color=DARK,
    )

    add_box(s7, 0.65, 6.02, 12.03, 1.02, TEAL, rounded=True)
    add_text(
        s7,
        0.88,
        6.14,
        11.58,
        0.78,
        "Transition to live demo →  “Let’s switch to our running FastAPI and MLflow services now, hold this chain saw photo fixed, and watch the tench probability and logged artifacts as I add the logo and switch models.”",
        size=13.8,
        color=WHITE,
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s7,
        "[4:00–4:35 · 35s budget | ~80 words | Cumulative total: 4:35 (275s, ~613 words @ ~134 wpm)]\n"
        "To state our boundary clearly: we tested one high-contrast 32-by-32 logo in one corner under seed 2026, and in production "
        "we would turn this counterfactual stamp test into an automated CI/CT promotion gate before moving the MLflow champion alias. "
        "Let's switch to our running FastAPI and MLflow services right now, hold this chain saw photo fixed, and watch what happens "
        "to the tench probability and logged registry artifacts as I add the corner logo and switch models.",
    )

    out_path = ROOT / "X3_Presentation.pptx"
    prs.save(str(out_path))
    print("Built", out_path, "bytes:", out_path.stat().st_size)


if __name__ == "__main__":
    build_deck()
