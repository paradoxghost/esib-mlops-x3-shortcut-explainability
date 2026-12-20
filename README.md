# X3 · Explanations reveal a shortcut

ESIB MLOps, Fall 2026. Start with X3_Report.pdf. This repository includes both CPU checkpoints and the actual results. Training is optional for the demo.

## Run on Windows with Docker Desktop

1. Extract the entire ZIP. Start Docker Desktop in Linux container mode.
2. Open PowerShell in the folder containing compose.yaml. Run the command below. The first build needs Internet to fetch Python packages. Wait for registration to finish and Uvicorn to start. The register container should exit with code 0.

```powershell
docker compose up --build
```

3. Open [the demo](http://localhost:8000), [FastAPI docs](http://localhost:8000/docs) and [MLflow](http://localhost:5000). Stop with Ctrl+C and then run `docker compose down`. The local tracking directory persists. If port 5000 is busy, change the host port in compose.yaml to 5001 and use localhost:5001.
4. To test while the app is running, use a second terminal in the same folder.

```powershell
docker compose exec api python -m unittest -v
curl.exe -F "file=@sample.png" "http://localhost:8000/explain?model_name=marked&method=both&stamp=true&target=tench" -o response.json
```

## Live presentation (about two minutes)

- Open the demo. Uncheck **Add corner logo**, choose **Watermarked**, leave **Tench score** selected and click **Explain image**. The model recognizes a chain saw. Point out that you are explaining the tench score even when that class loses.
- Add the logo and click again. Tench probability goes from about 7.10% to 99.995%. Compare the corner shares and times. Grad-CAM uses gradients at the last convolutional block. LIME hides groups of pixels and estimates their effect with a local linear model.
- Switch to **Clean** and explain the stamped input again. The chain saw wins. The example was deliberately selected for a clear flip among correct controls. It is separate from the random explanation cohort. Its original path is in sample.txt.
- Show the report for population results. The marked model makes 137 false tench predictions versus five without the logo. The clean model goes from five to seven. The logo can also obscure useful pixels, so the two models are important.
- In MLflow open **Models** and choose X3-marked or X3-clean. Follow the version to its run. Inspect loss, metrics, evidence/maps, comparison and live. Each registration creates a fresh version. The API checks the checkpoint digest and logs input panels and scores to that version's run. Use non-sensitive images only.

## API contract

POST /explain takes one multipart field named file. Optional query parameters are model_name (marked or clean), method (both, gradcam or lime), target (tench or predicted) and stamp (true or false). Default values are marked, both, tench and false. The result includes prediction, confidence, tench_probability, target, version, individual maps with share and seconds, LIME r2, total explanation_seconds and a base64 PNG named panels_png. The panel order is input followed by requested methods, Grad-CAM first. The share is null for a map without positive evidence. Timing includes attribution computation and excludes image loading, overlay rendering, registry logging and network overhead.

## Rebuild the experiment

Use a separate extracted copy to retain the original results. The following commands replace weights, maps, predictions and the selected example. The supplied PDF describes the original run. It is attached only when the result files match reference.json.

```powershell
docker compose down
docker compose --profile rebuild run --build --rm train
docker compose up --build
```

The training service downloads [Imagenette 160](https://github.com/fastai/imagenette) and [MobileNetV3-Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth). The archive is checksum-verified. The official data directories stay outside Git. Respect ImageNet terms for the derived examples. This package is for coursework. Keep the repository private when sharing course images.

- core.py defines RGB resize to 160 × 160, ImageNet normalization, the 32 × 32 checker logo and the network. Class indices follow sorted Imagenette folder IDs.
- train.py caches frozen feature maps for CPU efficiency. It uses the same seed, initialization, order and optimizer for both models. Only the last feature block and classifier are optimized. Validation uses all images in all three conditions. There is no validation-driven checkpoint selection.
- explain.py samples 20 non-tench images and 20 tench images without replacement. Each gets an unstamped and stamped evaluation for both models. The clean and other rows are paired non-tench inputs. The clean_target and right rows are paired tench inputs. No flips are required for inclusion. The target is always tench. Per-map normalization can make weak scores look bright. Check p_tench and the local surrogate fit before interpreting an overlay.
- results contains training loss, metrics, predictions, explanations and 80 PNG strips per model. Each matching NPZ holds both raw positive maps. Divide the sum in the top-left 32 × 32 by the whole map sum. For LIME each positive superpixel coefficient is divided equally among its pixels. The logo region is used only for scoring, never supplied to SLIC. Timings vary across machines.
- track.py registers both models in SQLite-backed MLflow and logs their evidence. The local database uses absolute artifact paths, so use one runtime per extracted folder. The demo reconstructs tracking locally from the bundled results.
- sample.py selects the most confident marked-model false tench among paired flips that the clean model gets right both ways. api.py serves demo.html and the inference endpoint. test_x3.py checks placement, counts, raw attribution scores, API errors and actual predictions.

## Run without Docker

Use a fresh Python 3.12 virtual environment in a separate extracted copy. In PowerShell run the following commands. Both services can share the same working folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python track.py
.\.venv\Scripts\python -m unittest -v
.\.venv\Scripts\python -m uvicorn api:app --port 8000
```

In another terminal in the same directory, run the UI.

```powershell
.\.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///tracking/runs.db --port 5000
```

For native retraining, run train.py, explain.py and sample.py in that order before track.py. Stop running services before changing weights. On Linux use python3.12 and .venv/bin/python in place of the Windows paths.
