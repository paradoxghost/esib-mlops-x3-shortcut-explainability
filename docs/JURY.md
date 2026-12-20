# Five-Minute Jury Q&A Defense Guide

Each answer below is calibrated to **20–30 seconds (~55–75 spoken words)** so you can deliver it naturally in your own words. Lead with the first sentence—if the jury interrupts, your core answer is already on the table. Questions are ordered **hardest first**, with exact study pointers for the three toughest questions.

---

### 1. [Toughest #1 — Causal Shortcut Proof vs. Pixel Occlusion]
**“Covering 4% of an image with a bright magenta-cyan checkerboard could hurt any CNN. How do you know your model actually learned a shortcut rather than just failing because you covered useful pixels?”**

> “We controlled for pixel occlusion by training a second MobileNetV3-Small on the exact same clean split with the same seed `2026`, head initialization, and batch order, then stamping the exact same pixels on all `3,538` non-tench validation photos. Clean-model accuracy did drop `2.45` points (`94.93% → 92.48%`), confirming covering pixels hurts in general. What proves the learned shortcut is **direction**: false `tench` predictions jumped from `5` to `137` (`+132` entered, `0` left) in the marked model, versus `5` to `7` (`+4` entered, `2` left) in the clean control—and an independent CPU retrain reproduced `136` versus `7`.”

- **What to study before presenting:** `X3_Report.pdf` (Page 2, Table 1 & Figure 2B), `evidence/summary.json` (`marked.entered_tench = 132`, `clean.entered_tench = 4`), and `evidence/retraining.json`.

---

### 2. [Toughest #2 — Grad-CAM 56.2% vs. LIME 14.8% & Faithfulness]
**“On stamped non-fish, Grad-CAM reports a 56.2% corner share while LIME reports 14.8%. Why do they differ by nearly 4×, and does 56.2% mean the watermark caused 56% of the prediction?”**

> “No—per Course 9, an attribution share locates where positive model evidence sits; it is **not** a causal probability. Both methods divide positive mass inside the `32×32` (`4%` area) box by total positive mass for the fixed `tench` target, and both jump well above `4%` and the clean control (`0.7%` CAM, `7.2%` LIME). They differ in mechanism: Grad-CAM upsamples `5×5` ReLU-gated last-block **logit** gradients, whereas LIME fits a local linear model of **probabilities** over ~49 irregular SLIC superpixels (`128` masks, median `R² = 0.52`), spreading weights across superpixels that bleed outside the `32×32` border. We also verified Grad-CAM passes Adebayo weight randomization.”

- **What to study before presenting:** `explain.py` (`attribution()`, lines 14–60), `test_x3.py` (`test_gradcam_randomization_sanity_check`), and `X3_Report.pdf` (Page 2, Table 2 & Figure 3A).

---

### 3. [Toughest #3 — Weakest Part of the Evaluation & Selection Bias]
**“What is the weakest part of your evaluation, and doesn’t selecting the chain saw image for the live demo exaggerate the failure?”**

> “The weakest part of our evaluation is external scope: we tested **one** high-contrast `32×32` checkerboard in **one** fixed corner (`top-left`) under **one** primary seed (`2026`), and our local attribution cohort only covers `20` tench and `20` non-tench images. Also, `sample.py` deliberately selected the chain saw photo because it flips cleanly for the five-minute live demo (`7.10% → 99.9952%`). That is why we never claim frequency from the demo photo—we measure frequency on all `3,538` non-fish (`137` vs. `7`). Next, we would vary watermark opacity, size, corner position, neutral occluders, and multiple training seeds.”

- **What to study before presenting:** `sample.py` (lines 16–24 selection filter `mask` and `idxmax()`), `X3_Report.pdf` (Page 3, Section 6), and `evidence/validation.json`.

---

### 4. [Why We Chose This Approach — Frozen Backbone & Fixed `tench` Target]
**“Why did you freeze early MobileNetV3-Small layers, and why explain the `tench` score even when the winning prediction is `chain saw` or `English springer`?”**

> “Freezing and caching early ImageNet feature blocks lets both six-epoch runs finish reproducibly on a laptop CPU while isolating weight updates to the final convolutional block (`features[-1]`) and linear classifier. Explaining a **fixed `tench` target** across unstamped and stamped pairs ensures our before-and-after maps answer the exact same mathematical question even when the winning class flips—and on non-flipped photos like dog `other_18`, it exposes latent shortcut evidence (`p_tench` rising to `24.3%` with `61.6%` corner Grad-CAM share) that explaining only the winning dog label would hide.”

---

### 5. [Why Clean Validation Alone Fails — Course 4 & Course 7 Gate Statistics]
**“On clean validation, the marked model scored 94.57% versus 94.93% for the clean model. Why couldn’t an offline accuracy quality gate catch the defective model?”**

> “Using the binomial standard-error formula from Courses 4 and 7 on `3,925` validation images at `94.9%` accuracy gives `SE = 0.35` percentage points. Our `0.36`-point clean gap is barely one standard error—well inside Course 7’s `2·SE` noise margin—because when the watermark is absent, the marked model still recognizes genuine fish features. Even worse, if validation comes from the same watermarked source (`right` condition, `95.16%`), the shortcut actually *boosts* test accuracy (Clever Hans effect, Course 9). Only counterfactual stamping on other classes breaks the spurious correlation.”

---

### 6. [What Could Fail in Production & First Improvement to Ship]
**“What would fail in production if you deployed this service tomorrow, and what would you improve first?”**

> “Two things could fail: first, if an upstream camera or supplier adds a corner badge or timestamp to unrelated products, a shortcut-infected model returns silent HTTP-200 misclassifications without triggering service latency or error alerts (Courses 7 and 8). Second, our API currently serializes inference under a thread lock and runs 128-sample LIME synchronously (`~355 ms` CPU), which would hurt p99 tail latency under concurrency (Course 4). First improvement: turn our counterfactual stamp check into an automated **CT CheckList quality gate** before moving `@champion`, and serve Grad-CAM (`7.9 ms`) synchronously while running LIME asynchronously.”

---

### 7. [Why MLflow Registry + SHA-256 Digest Checks Instead of Raw Weight Files]
**“Why register both checkpoints in MLflow with SHA-256 tags, aliases, and tensor signatures if `weights.pt` is already in the repository?”**

> “Raw weight files can easily drift from cached API memory or tracking logs during iteration, silently attaching explanations to the wrong model version. In our setup, `track.py` registers `X3-marked` and `X3-clean` with the `@active` alias (Course 7), an `MLmodel` tensor signature, all `160` batch maps, and a SHA-256 `checkpoint` version tag. FastAPI keys its model cache on `(model_name, sha256)`, fails closed with HTTP 503 on `/health` or `/explain` if bytes change, and writes every live `scores.json` and `panels.png` directly to that version’s MLflow run.”

---

### 8. [Data Split Verification & Remaining Leakage Boundaries]
**“How did you verify there is no train/validation leakage, and what leakage check could you not verify?”**

> “`train.py` trains strictly on the official `9,469`-image Imagenette training folder for a fixed six epochs—validation is never used for checkpoint selection or hyperparameter tuning. Using `verify_evidence.py` on the official archive, we SHA-256-hashed all `13,394` JPEGs both as raw files and after `160×160` RGB resizing, confirming **zero** cross-split duplicates and matching `23,550` of `23,550` validation predictions. What that hash check cannot rule out are perceptual near-duplicates or overlap with torchvision’s ImageNet-1K pretraining, though pretraining is shared identically by both models.”

---

### 9. [Why 9 of 160 Grad-CAM Maps Are Excluded From Mean Shares]
**“Why are 9 out of 160 Grad-CAM maps omitted from your corner-share averages while all 160 LIME maps are included?”**

> “Grad-CAM applies a ReLU to `5×5` weighted feature maps to isolate positive support for `tench`. On `9` images where `tench` strongly lost (1 marked map and 8 clean-model maps), every cell of that `5×5` map was zero after ReLU, making `corner_mass / total_mass = 0 / 0` undefined (`NaN`)—which is different from `0.0%`, where positive mass exists elsewhere in the image. On our headline stamped non-tench test, `20/20` marked maps and `17/20` clean maps were valid (`56.2%` vs. `0.7%`), and all `9` zero-mass maps remain logged in `explanations.csv` and MLflow.”

---

### 10. [CI/CD Scope — What the GitHub Actions Workflow Actually Runs]
**“Does your project have full CI/CD/CT, or what does your GitHub Actions workflow actually test?”**

> “We intentionally do **not** claim automated cloud CD or GPU continuous training—per Course 7 Slide 18, full retraining does not belong inside CI. Our `.github/workflows/compose-demo.yml` triggers on every push to `main`, pull request, and manual dispatch to verify the complete reproducible CPU stack on Ubuntu: it runs `docker compose up --build`, checks `/health` on both FastAPI and MLflow, runs all `8` unit, registry-signature, and Adebayo randomization tests, and runs `rehearse.py` twice end-to-end to verify live HTTP responses match stored MLflow artifacts byte-for-byte.”
