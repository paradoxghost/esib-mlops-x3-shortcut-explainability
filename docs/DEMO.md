# Five-Minute Live Demo Runbook

**Rubric criterion & claim proved live:** Calling the real FastAPI `POST /explain` endpoint on one held-fixed validation photograph (`sample.png`, *chain saw*) proves that pasting the `32×32` corner logo (`4%` of pixels) flips the prediction to *tench* (`99.9952%`) **only** in the shortcut-trained model (`X3-marked`), while the clean-trained control (`X3-clean`) keeps predicting *chain saw* (`9.35%` tench)—and every live explanation (`scores.json` + `panels.png`) is logged with its computation time directly under the serving model version’s MLflow run.

---

## Why Training Is Pre-Computed vs. What Runs Live

- **Pre-computed artifact from a real prior run (not run during the 5-minute slot):** Full six-epoch fine-tuning of both MobileNetV3-Small checkpoints (`train.py`) and batch generation of all `320` cohort maps (`explain.py`) require downloading the `99 MB` Imagenette-160 archive plus torchvision weights and running minutes of CPU compute. Both verified checkpoints (`results/marked/weights.pt` and `results/clean/weights.pt`, clearly tagged with their SHA-256 digests in `reference.json` and MLflow) ship in the repository.
- **Demonstrated 100% live on the clock:** Model version lookup & SHA-256 digest verification against MLflow, MobileNetV3-Small forward inference, Captum `LayerGradCam` forward/backward attribution, 128-perturbation SLIC superpixel `LIME` surrogate fitting, corner-share and `perf_counter` latency measurement, overlay rendering, and live MLflow artifact logging (`live/<uuid>/scores.json` and `panels.png`).

---

## Setup Before the Timer Starts (2–3 minutes ahead)

1. **Start the Docker Compose stack** from the repository root (Docker Desktop running in Linux-container mode):
   ```powershell
   docker compose up --build -d
   ```
   Wait ~15–45 seconds until `register` exits (`0`) and both health checks pass:
   ```powershell
   curl.exe --fail http://localhost:8000/health
   curl.exe --fail http://localhost:5000/health
   ```
   *(If port `8000` or `5000` is busy on the presentation laptop, set `$env:API_PORT=8001` or `$env:MLFLOW_PORT=5001` before `docker compose up --build -d`.)*
2. **Open four browser/viewer tabs side by side:**
   - **Tab 1 — Live Demo UI:** `http://localhost:8000`
   - **Tab 2 — MLflow Model Registry:** `http://localhost:5000/#/models`
     - Dismiss MLflow’s one-time *“New Model Registry UI”* welcome modal if shown.
     - Click **`X3-clean`** → **`Version 1`** (`@active` alias, showing the `float32[-1,3,160,160] → float32[-1,10]` tensor schema) → click the **Source Run** link (`MobileNetV3-clean`) → open the **Artifacts** tab. Leave this tab ready so one refresh reveals your live click!
   - **Tab 3 — Report PDF:** Open `X3_Report.pdf` to **Page 2 (Table 1 & Figure 2)** so population numbers (`137` vs. `7` across `3,538` non-fish) are one click away.
   - **Tab 4 — Offline Fallback (insurance only):** Open `evidence/fallback.html` locally from disk.
3. **Verify initial form controls on Tab 1 (`http://localhost:8000`):**
   - **Training data:** `Watermarked`
   - **Explain target:** `Tench score (fixed class 0)`
   - **Add corner logo:** *Unchecked*
   - **Optional image:** *Empty* (`No file chosen` — automatically uses the built-in lossless `sample.png` chain saw photo).

---

## Timed Runbook (Main Result Reached by 3:55; Total Budget 4:40 + 0:20 Margin)

> **Important distinction:** The column below shows **estimated speaking + UI navigation time** (`4:40` total). Actual **measured machine execution time** for all three live HTTP `/explain` calls combined is **`1.90–2.80 seconds` total** (`~0.51–1.22 s` per click) on Windows Docker Desktop CPU.

| Estimated speaking window | Exact click / action | What the jury sees on screen | What to say (in your own words) |
|---|---|---|---|
| **0:00–0:35** *(35 s)* | Show **Tab 1** (`http://localhost:8000`) with initial controls (`Watermarked`, `Tench score`, logo unchecked, empty file chooser). | Clean UI ready; no result shown yet. | *“We’ll run a controlled single-image experiment live against FastAPI and MLflow. We hold the chain saw validation photo, the explanation methods, and the fixed `tench` target constant, and change one variable at a time.”* |
| **0:35–1:20** *(45 s)* | **Click 1:** Click **`Explain image`**. *(Measured wait: ~0.6–1.2 s)* | **`chain saw · 89.40% / Tench probability 7.10%`**. 3-panel strip (`Input`, `Grad-CAM`, `LIME`). Corner shares near zero (`1.51%` CAM, `0.24%` LIME). Latency (`~7–18 ms` CAM vs `~330–375 ms` LIME) + MLflow run & `live/<uuid>` path. | *“Without the logo, the watermarked model classifies the chain saw correctly at 89.4% confidence, and tench is only 7.10%. Notice both maps still explain what supports `tench`, and Grad-CAM runs in ~8 milliseconds versus ~350 milliseconds for 128-sample LIME.”* |
| **1:20–2:15** *(55 s)* | **Click 2:** Check **`Add corner logo`**, then click **`Explain image`**. *(Measured wait: ~0.5 s)* | **`tench · 99.9952% / Tench probability 99.9952%`**. Top-left `32×32` checker appears. Both maps lock onto the corner: **Grad-CAM `30.61%`**, **LIME `12.47%`** (`local R² 0.73`). | *“Now we change only 4% of the pixels in the top-left corner. Prediction flips from chain saw to tench at 99.9952% confidence, and both Grad-CAM and LIME concentrate positive evidence right inside the watermark.”* |
| **2:15–3:10** *(55 s)* | **Click 3:** Switch **Training data** from `Watermarked` to **`Clean`** (keep **`Add corner logo`** checked!), then click **`Explain image`**. *(Measured wait: ~0.6 s)* | **`chain saw · 87.59% / Tench probability 9.35%`**. Identical stamped photo, yet corner share collapses to **`0.64%` (CAM)** and **`0.04%` (LIME, `R² 0.50`)**. Note the `live/<uuid>` path at the bottom. | *“Is that flip just because the patch covered pixels? Keeping the exact same stamped photo, we switch to the clean-trained control. It predicts chain saw again at 87.6%—proving the flip comes from the training correlation, not pixel occlusion.”* |
| **3:10–3:55** *(45 s — **Main result complete before minute 4!**)* | Copy/note the last 4 characters of `live/<uuid>` under the strip. Switch to **Tab 2 (MLflow `X3-clean` run)**, click the **refresh** icon on Artifacts, expand **`live/<uuid>`**, and click **`panels.png`** (or **`scores.json`**). Also briefly show `model/MLmodel` or `@active` tag. | MLflow displays the exact 3-panel PNG and JSON scores just generated by Click 3, alongside `evidence/maps/`, `comparison/X3_Report.pdf`, and the PyTorch tensor signature. | *“Every `/explain` call verifies the checkpoint’s SHA-256 digest against the MLflow registry and logs its scores and overlay strip directly to that serving version’s run—giving us an auditable link from prediction to model bytes.”* |
| **3:55–4:40** *(45 s)* | Switch to **Tab 3 (`X3_Report.pdf`, Page 2, Figure 2)**. | Full-validation chart showing `5 → 137` (`+132` entered, `0` left) vs. `5 → 7` across all `3,538` non-tench photos. | *“Finally, one photo illustrates the mechanism; the full 3,538-image non-fish split gives the frequency: 132 directional flips into tench for the marked model versus 2 net for the clean control. That concludes our live demo.”* |
| **4:40–5:00** *(20 s)* | Leave Figure 2 or Tab 1 visible for Q&A transition. | Clean buffer before the 5-minute Q&A slot. | *(20-second transition buffer.)* |

---

## Measured Execution Times vs. Speaking Budget

- **Docker Compose cold/warm startup (before timer):** `47.09 s` on Windows 11 Docker Desktop (Linux containers, cached dependency layer; includes `register` logging 320 maps + inferring PyTorch signatures + starting `api` and `mlflow`). Allow 2–4 minutes on a brand-new machine without cached Docker layers.
- **Automated double rehearsal (`docker compose exec -T api python rehearse.py --existing --port 8000`):**
  - **Pass 1 (3 live HTTP `/explain` requests + 6 MLflow artifact downloads & pixel/JSON assertions):** **`2.80 s` total** (`1.22 s`, `0.51 s`, `0.66 s` per HTTP request; in-app attribution compute `0.40 s`, `0.31 s`, `0.33 s`).
  - **Pass 2 (immediate repeat against the same container & SQLite store):** **`1.90 s` total** (`0.56 s`, `0.54 s`, `0.55 s` per HTTP request; Grad-CAM `6.9–8.7 ms`, LIME `318–348 ms`).
  - **Browser click-through verification:** All 3 live browser requests on `http://localhost:8000` returned HTTP 200 in `< 1.3 s` each (`Grad-CAM: 7.2–18.3 ms`, `LIME: 326.5–373.5 ms`).
- **Speaking time (`4:40`):** Estimated at ~130 words/minute with deliberate pauses for the jury to read each heatmap strip. Machine wait consumes **under 3 seconds** out of the 300-second slot.

---

## Deterministic Reset Procedure (To Rehearse Twice Back-to-Back)

You do **not** need to restart Docker or delete `tracking/runs.db` between rehearsals—each live request writes to a unique `live/<uuid>` folder under the registered run:

1. On **Tab 1 (`http://localhost:8000`)**, press **`Ctrl+R`** (reload page).
2. Explicitly verify all four controls (browsers sometimes cache form state across soft reloads):
   - Set **Training data** = `Watermarked`
   - Set **Explain** = `Tench score`
   - Uncheck **`Add corner logo`**
   - Confirm **Optional image** shows `No file chosen` (changing any control automatically hides any old result banner).
3. On **Tab 2 (`http://localhost:5000`)**, navigate back to `X3-clean` → `Version 1` → `Source Run` → `Artifacts` collapsed view.
4. Optional automated check between rehearsals:
   ```powershell
   docker compose exec api python rehearse.py --existing --port 8000
   ```

---

## Fallback Plan (Genuine Tested Outputs, Zero Network/Server Required)

- **If one HTTP click stalls or fails:** State the error calmly and click **`Explain image`** once more.
- **If Docker or port `8000` is unavailable on the presentation machine:** Switch immediately to **Tab 4 (`evidence/fallback.html`)**, which renders the genuine saved PNG strips (`evidence/step-1.png`, `step-2.png`, `step-3.png`) and exact JSON scores captured from a verified live HTTP rehearsal pass:
  - Say: *“Our local container port is unavailable right now, so I am showing the genuine saved HTTP responses and PNG strips captured from our verified live run (`evidence/rehearsal.json`), which reproduce the exact same three chain saw requests.”*
- **If only the MLflow UI (`:5000`) is slow to load:** Point directly to the live `MLflow run <run_id> · live/<uuid>` trace line rendered at the bottom of `http://localhost:8000` and open `evidence/rehearsal.json` (or `tracking/artifacts/1/<run_id>/artifacts/live/<uuid>/scores.json`) on disk to show the logged artifact directly.
