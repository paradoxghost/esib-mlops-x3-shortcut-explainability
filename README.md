# ESIB MLOps · Project X3 — Explanations Reveal a Shortcut (Imagenette)

A paired counterfactual and explainability system testing whether a fine-tuned image classifier learns a planted corner watermark as a **Clever Hans shortcut** (`tench`, class 0) while appearing healthy on standard validation accuracy (`94.57%` vs. `94.93%` clean control). Pasting the `32×32` logo (`4%` of pixels) onto all `3,538` non-tench validation photos drives false `tench` predictions from **`5` to `137`** (`+132` newly entering `tench`, `0` leaving) in the watermarked model versus **`5` to `7`** (`+4` entering, `2` leaving) in the clean-trained control, while Captum `LayerGradCam` and superpixel `LIME` cross-check where positive `tench` evidence concentrates and log every batch and live explanation to its exact MLflow registered model version.

### Submission Deliverables

- **Technical Report (3 pages, illustrated):** [X3_Report.pdf](X3_Report.pdf) *(reproducible via `scripts/build_figures.py` and `scripts/build_report.py`)*
- **Five-Minute PowerPoint (`4:35` timed speaker notes, 7 editable slides):** [X3_Presentation.pptx](X3_Presentation.pptx) *(reproducible via `scripts/build_presentation.py`)*
- **Five-Minute Live Demo Runbook (setup, timed script, reset & offline fallback):** [docs/DEMO.md](docs/DEMO.md) · [Offline fallback viewer](evidence/fallback.html)
- **Five-Minute Jury Q&A Defense Guide (10 questions, hardest first, 20–30 s answers):** [docs/JURY.md](docs/JURY.md)
- **Rubric Audit & Clean-Setup Verification Record:** [docs/AUDIT.md](docs/AUDIT.md) · [docs/VERIFICATION.md](docs/VERIFICATION.md)

---

## Quick Start (Recommended: Laptop CPU with Docker Compose)

Everything runs on a laptop CPU with Docker Compose (no GPU and no dataset download required for the live demo—both verified checkpoints, precomputed cohort maps, and `sample.png` ship in the repository).

1. Ensure **Docker Desktop** (Windows/macOS, Linux-container mode) or Docker Engine + Compose v2 (Linux) is running.
2. From the repository root, run:

```sh
docker compose up --build
```

*(Or run `docker compose up --build -d` for background mode.)*

3. Wait for the `register` service (`python track.py`) to finish with exit code `0`, after which `api` and `mlflow` start automatically:
   - **Interactive `/explain` Demo UI:** http://localhost:8000
   - **FastAPI OpenAPI Docs & Health Check:** http://localhost:8000/docs · http://localhost:8000/health
   - **MLflow Tracking & Model Registry UI:** http://localhost:5000 (`Models` → `X3-marked` and `X3-clean`, `@active` alias)

If host port `8000` or `5000` is already in use, set `API_PORT` or `MLFLOW_PORT` (for example `API_PORT=8001 MLFLOW_PORT=5001 docker compose up --build` on bash, or `$env:API_PORT=8001; docker compose up --build` in Windows PowerShell). Stop with `Ctrl+C` and `docker compose down`.

### Run Automated Tests & Two-Pass Live Rehearsal Against Running Compose Stack

From a second terminal in the repository root:

```sh
docker compose exec api python -m unittest -v
docker compose exec api python rehearse.py --existing --port 8000
```

This runs all **8 unit, data-pairing, registry-signature/alias, Adebayo parameter-randomization sanity, and FastAPI endpoint tests**, followed by **two full 3-request HTTP rehearsals** verifying that every returned score and `480×160` PNG strip matches the artifacts stored in MLflow byte-for-byte.

---

## Alternative: Native Python 3.12 Virtual Environment

Because the pinned CPU wheels (`torch==2.6.0+cpu`, `numpy==1.26.4`) target **Python 3.12**, use Docker Compose above on machines that only have Python 3.13+, or create a clean Python 3.12 environment:

```sh
# Linux / macOS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python track.py
python -m unittest -v
python rehearse.py
python -m uvicorn api:app --port 8000
```

On Windows PowerShell (with Python 3.12 installed via `py -3.12` or `uv venv --python 3.12 .venv`), run each command via `.\.venv\Scripts\python.exe` and launch MLflow in a second terminal:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///tracking/runs.db --port 5000
```

`track.py` automatically detects and rebuilds `tracking/` if a checkout was moved across directories or switched between Windows native execution and Linux Docker containers.

---

## System & Experimental Summary

- **Dataset & Leakage Check (`train.py`, `verify_evidence.py`):** Official **Imagenette-160** split (`9,469` train, `3,925` validation, 10 classes, fixed seed `2026`). SHA-256 verification across all `13,394` JPEGs confirmed `0` cross-split identical files and `0` cross-split resized `160×160` RGB duplicates.
- **Paired CPU Models (`core.py`, `train.py`):** Two ImageNet-pretrained **MobileNetV3-Small** networks share identical frozen early feature blocks, classifier initialization, and batch ordering (6 epochs, AdamW, `lr=0.001`, `batch=128`). `marked` stamps a `32×32` top-left magenta/cyan checkerboard (`4.0%` of area) on `915/963` (`95%`) training `tench`; `clean` leaves all training photos unmodified. Validation is never used to select checkpoints.
- **Three Validation Conditions (`results/*/metrics.json`, `predictions.csv`):** All `3,925` validation photos are scored under `clean` (0 stamped), `right` (`387` tench stamped), and `other` (`3,538` non-tench stamped).
- **Cross-Checked Local Explanations (`explain.py`):** `20` random non-tench and `20` random tench validation photos (`seed=2026`) are explained both unstamped and stamped for both models (`80` strips and `160` rows per model), keeping `target = tench` fixed:
  1. **Method 1 — Captum `LayerGradCam`:** ReLU-gated `5×5` logit gradients at `features[-1]`, bilinearly upsampled to `160×160` (`7.9 ms` median CPU time). Tested against an Adebayo et al. parameter-randomization sanity check in `test_x3.py`.
  2. **Method 2 — Superpixel `LIME`:** `128` grey-masked perturbations over ~49 SLIC superpixels fitting local `p_tench` (`355.1 ms` median CPU time; logs local surrogate `R²`).
  3. **Corner Attribution Share:** Positive attribution inside `[:32, :32]` divided by total positive attribution (`4.0%` uniform baseline; `null`/`NaN` if total positive mass is zero).
- **MLflow Registry & FastAPI `/explain` Contract (`track.py`, `api.py`):**
  - `track.py` logs hyperparameters, epoch losses, validation metrics, `160` raw `.npz` + `.png` map artifacts, comparison charts, and `X3_Report.pdf`, infers an `MLmodel` PyTorch tensor signature, registers `X3-marked` and `X3-clean` with the `@active` alias, and tags each version with its SHA-256 `checkpoint` digest.
  - `POST /explain` accepts multipart `file` plus query params `model_name=marked|clean`, `method=both|gradcam|lime`, `stamp=false|true`, and `target=tench|predicted`. It verifies the SHA-256 checkpoint digest before serving, returns JSON predictions (`prediction`, `confidence`, `top_classes`), explained target details (`target`, `target_mode`, `target_probability`, `tench_probability`), corner shares, LIME `R²`, per-method and summed computation times (`explanation_seconds`), and `panels_png` (base64), and logs `live/<uuid>/{scores.json, panels.png}` to the serving model version’s MLflow run:

```sh
curl -F "file=@sample.png" "http://localhost:8000/explain?model_name=marked&method=both&stamp=true&target=tench" -o response.json
```

---

## Rebuilding Artifacts, Re-Evaluating Checkpoints, or Retraining

- **Recompute summary tables & regenerate figures, PDF report, and PowerPoint:**
  ```sh
  python verify_evidence.py --output summary-check.json
  python scripts/build_figures.py
  python scripts/build_report.py
  python scripts/build_presentation.py
  ```
- **Re-evaluate shipped checkpoints across all 23,550 image-condition pairs on official Imagenette-160 JPEGs:**
  Download and extract `imagenette2-160.tgz` (SHA-256 verified in `train.py`), then run:
  ```sh
  python verify_evidence.py --dataset path/to/imagenette2-160 --output validation-check.json
  ```
- **Full CPU retrain from scratch (use a separate clone to preserve the shipped benchmark artifacts):**
  ```sh
  docker compose --profile rebuild run --build --rm train
  docker compose up --build
  ```

### Team Attribution & Provenance

The initial implementation (`core.py`, `train.py`, `explain.py`, `sample.py`, initial `track.py`/`api.py`/`demo.html`, trained CPU checkpoints in `results/`, and initial two-page report) was created by our group teammate and preserved at Git tag `original-submission` and in the commit history. Subsequent commits fixed Compose and registry regressions, added MLflow tensor signatures, `@active` aliases, `/health` readiness checks, cross-OS tracking recovery, the Adebayo Grad-CAM randomization sanity check, push/PR CI verification, reproducible analytical figures, the revised 3-page report, the 7-slide editable PowerPoint deck, and the timed demo and Q&A guides. Full dataset archives, virtual environments, runtime SQLite tracking files, credentials, and course lecture slides are excluded from version control.
