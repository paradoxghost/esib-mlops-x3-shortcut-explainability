# A corner logo changes the prediction

ESIB MLOps · Fall 2026 · X3. A paired Imagenette experiment tests whether a classifier treats a corner checker as evidence for tench. Stamping 3,538 non-tench validation photos changed false tench calls from 5 to 137 in the marked-trained model and from 5 to 7 in the clean control.

[Illustrated report](X3_Report.pdf) · [Editable presentation with notes](X3_Presentation.pptx) · [Five-minute demo](docs/DEMO.md) · [Jury questions](docs/JURY.md) · [Requirements audit](docs/AUDIT.md) · [Verification record](docs/VERIFICATION.md)

The complete Docker demo passed on an Ubuntu CPU runner, including model registration, both published services and two live rehearsals. [View the verified run](https://github.com/paradoxghost/imagenette-shortcut-explainability/actions/runs/50659655743).

## Start the demo on a laptop

From the repository root, with Docker Desktop running in Linux-container mode:

```sh
docker compose up --build
```

The initial build downloads Python and CPU dependencies. Allow it to finish before the timer starts. Registration exits with status 0, then the API and MLflow start. Open [the demo](http://localhost:8000) and [MLflow](http://localhost:5000). The built-in sample and both checkpoints ship with the repository. The live demo requires neither training nor a dataset download. Stop with Ctrl+C, then `docker compose down`. This preserves local tracking. For a busy host port, change only the left-hand port number in compose.yaml.

From a second terminal, run:

```sh
docker compose exec api python -m unittest -v
```

### Native setup tested with Python 3.12

Use a fresh checkout and empty virtual environment. From a Linux or macOS shell (the CPU wheels used for verification were Linux x86-64):

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python track.py
python -m unittest -v
python -m uvicorn api:app --port 8000
```

On Windows PowerShell create the environment with `py -3.12 -m venv .venv`. Use `.\.venv\Scripts\python.exe` for each subsequent `python` command, without activating it. Open a second terminal in the same checkout, using the same Python environment, to start the tracking UI:

```sh
python -m mlflow ui --backend-store-uri sqlite:///tracking/runs.db --port 5000
```

The tracking database stores absolute artifact paths. Use separate checkouts for Docker and native operation; register afresh after moving a checkout. Each registration creates a new version. The model page links to its run and artifacts. Rehearsals generate more entries under that run.

## Verify without a presentation

After registration, from the repository root in the native environment:

```sh
python -m unittest -v
python rehearse.py
python verify_evidence.py
```

By default the rehearsal starts a temporary loopback Uvicorn server on port 8019 and makes the three live requests twice. It downloads the actual scores and panels from MLflow to check their contents, then stops the server. Outputs go into the ignored rehearsal-output directory. Use `--port 8020` if needed. To test the already running Compose API, use `docker compose exec api python rehearse.py --existing --port 8000`. The checked-in [rehearsal and offline panels](evidence/fallback.html) are genuine prior outputs; open the HTML file locally when presenting offline.

## What is being measured?

- **Training:** train.py caches frozen MobileNetV3-Small feature maps. The final block and classifier are trained for six epochs using the same initialization and order. The marked condition stamps 915 of 963 training tench. The clean control leaves all training images unchanged.
- **Evaluation:** each of the 3,925 official validation images enters each of three conditions. Only eligible images change in each condition. Every condition accuracy uses all 3,925. False tench counts use the 3,538 non-tench images.
- **Explanations:** explain.py selects 20 non-tench and 20 tench images without replacement (seed 2026). Each is evaluated unstamped and stamped, for both models and both methods. The fixed target is tench. In the saved files, clean/other are paired non-tench, clean_target/right are paired tench. Each model has 80 panels, 80 NPZ map pairs and 160 method rows.
- **Corner share:** sum positive mass in the upper-left 32 × 32 region and divide by total positive mass. An empty positive map has undefined share. LIME spreads each positive coefficient equally across its superpixel. Per-map display normalization, Grad-CAM resolution and local LIME fit affect interpretation.
- **Attribution and provenance:** the original team supplied the training, attribution, tracking and API implementation, two checkpoints, two-page report, validation outputs and demo photograph in X3_Project.zip. The archive contained no Git history or named author. Tag `original-submission` preserves the import. The subsequent commits add verification, serving corrections and presentation materials.

## API and tracking

`POST /explain` accepts multipart field `file`. Query parameters are `model_name=marked|clean`, `method=both|gradcam|lime`, `target=tench|predicted` and `stamp=true|false`. Defaults are marked, both, tench and false. The JSON contains prediction, confidence, tench probability, target, version, run ID, checkpoint digest, artifact path, per-method corner share and seconds, LIME R², summed attribution time and a base64 PNG. The strip shows input, then requested methods (Grad-CAM first). Timings exclude rendering, tracking and HTTP.

```sh
curl -F "file=@sample.png" "http://localhost:8000/explain?model_name=marked&method=both&stamp=true&target=tench" -o response.json
```

On Windows use curl.exe. For MLflow, open Models → X3-marked or X3-clean → version → source run. Evidence includes both raw maps and display panels. The recorded_demo folder contains the matching model’s saved jury examples with their original run references. Live requests add scores.json and panels.png under a unique live/ path. Run IDs printed in the demo correspond to that local database. Use only non-sensitive images.

## Rebuild or re-evaluate

Use a separate checkout to retain the published evidence. A full rebuild replaces checkpoints, results and the selected sample in the rebuild checkout. It needs the official archive and pretrained weights on first use.

```sh
docker compose --profile rebuild run --build --rm train
docker compose up --build
```

The equivalent native sequence is `python train.py`, `python explain.py`, `python sample.py`, then `python track.py`. To re-evaluate the shipped checkpoints from original images without retraining, download [Imagenette 160](https://github.com/fastai/imagenette), verify the SHA-256 in train.py, extract it, then run:

```sh
python verify_evidence.py --dataset imagenette2-160 --output validation-check.json
```

This checks official counts, byte-identical train/validation overlap, ground truth and all 23,550 condition-specific labels. The saved report is logged in MLflow only when the tracked inputs listed in reference.json match the original experiment. Dataset terms follow Imagenette/ImageNet. The repository includes selected coursework images and derived explanation panels; the full dataset, local environments, tracking database and course slides are excluded.
