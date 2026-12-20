# Verification record

## Scope and environment

Linux x86-64, Python 3.12, torch 2.6.0+cpu, torchvision 0.21.0+cpu, MLflow 2.22.2; four PyTorch threads by default. CPU only. All paths below are relative to the repository. Use the README to create an empty virtual environment before running the commands. Numerical claims in the slides, report and demo refer to the **supplied checkpoints**. The original data and independent rebuild stayed in scratch outside the submission.

| Check | Command / input | Observation |
|---|---|---|
| Baseline, unmodified import | `docker compose up --build` | The review host has no Docker CLI, socket or daemon. Switched to the README's native entry point. |
| Original native setup | Fresh Python 3.12 venv; the two pip install commands in the README; `python track.py`, `python -m unittest -v`, `python -m uvicorn api:app --port 8019` | Both models registered as version 1; 4 original tests passed. A real multipart POST for the stamped sample returned tench, probability 0.9999521971 and both maps. |
| Compose syntax | Docker Compose standalone v2.33.1: `docker-compose config --quiet`, `docker-compose config --services` | Default services resolved to register, api and mlflow. Starting the standalone Compose client returned a daemon-socket permission error. The full container check subsequently ran on a GitHub-hosted Ubuntu runner. Windows Docker Desktop remains untested. |
| Docker end-to-end on Ubuntu 24.04 | Fresh checkout, `docker compose up --build --detach`, host GETs to ports 8000 and 5000, in-container unit tests, `python rehearse.py --existing --port 8000` | Image built, both checkpoints registered, sample matched the shipped PNG and MLflow health responded. Six tests passed. Three requests per pass reproduced chain saw → tench → chain saw in 2.15 s and 1.71 s including artifact checks. [GitHub Actions log](https://github.com/paradoxghost/imagenette-shortcut-explainability/actions/runs/50659655743). |
| Split and full validation replay | Official imagenette2-160.tgz checked against SHA-256 in train.py, extracted to imagenette2-160. `python verify_evidence.py --dataset imagenette2-160 --output validation-check.json` | 9,469 train, 3,925 val, 0 cross-split byte-identical JPEGs. 3,925/3,925 labels matched separately for each model and each condition (23,550 comparisons). Max absolute tench probability difference ≤ 0.00000102. See evidence/validation.json. Near duplicates and overlap with ImageNet pretraining were not tested. |
| Uploaded demo data | Compared the 3,925 validation JPEGs in X3_Demo_Images.zip to their official files, byte for byte. Checked the quick-demo manifest against sample.txt. | All validation JPEGs matched. The 35 handpicked examples form a convenience set; the built-in sample is the first flip in that manifest. The full archive is unnecessary for serving. |
| Full CPU training replication | In an independent checkout with the official dataset, run `python train.py` using seed 2026 and pretrained torchvision weights. | Six epochs completed for both models. False tench counts on stamped non-fish were 136 (marked) and 7 (clean) in the rebuild versus 137 and 7 in the supplied checkpoints. Marked-model clean/other accuracy 94.57%/90.09% in the rebuild. See evidence/retraining.json. The report uses the shipped checkpoints; the fresh training was numerically close, not bit-identical. |
| Summary recomputation | `python verify_evidence.py --output summary-check.json` | Reads both prediction and explanation tables. Marked training: 132 entered the fish class and 0 left. Clean: 4 entered and 2 left. Reference values in evidence/summary.json. |
| Regression suite in clean native checkout | Fresh Python 3.12 virtual environment, pinned dependencies, `python track.py`, `python -m unittest -v` | Six tests passed. They cover logo footprint, selection, all 320 raw-map shares including nine undefined CAM shares, pairing, registered-byte cache identity, bad input, and predictions from real FastAPI calls. |
| Live HTTP and model-version provenance | `python rehearse.py --output rehearsal-output` | Six HTTP 200 responses over two scenario passes. Verified registered version → run → checkpoint digest, downloaded all six stored scores/panel pairs, checked scores and decoded pixels against responses. See evidence/rehearsal.json and evidence/step-*.png from pass 2. |
| Presentation and report | Rendered both report pages and reopened and rendered all six editable PowerPoint slides, including a separate check for all six notes parts. | Figures, labels, mean shares, timing populations and the 4:35 estimated presentation budget were checked. Speaking time is estimated. |

The two rows of report Figure 3 were independently regenerated from the original validation JPEG and both checkpoints. The marked/clean Grad-CAM corner shares were 29.9112% and 0.7745%. Both methods on this fish and on stamped non-tench example other_18 matched the archived shares within 0.00001 absolute units (evidence/figure-check.json). The presentation has 578 scripted speaking words, approximately 126 words per minute for the 4:35 budget.

The final UI was tested in Chromium at 1280 × 900 with actual clicks against the running FastAPI server: chain saw (7.10% tench), tench (99.9952%), chain saw (9.35% tench). All three POST responses were HTTP 200, the maps loaded, LIME R² and run paths were visible, page reload restored default controls, and the three offline fallback images loaded from disk. The MLflow UI rendered its Experiments view. See evidence/demo-screenshot.png and evidence/browser-check.json. The final local API double rehearsal completed in 2.86 s and 3.02 s (including registry checks); the earlier captured rehearsal remains the source of the more conservative demo timing budget. Both registered runs contained 160 saved map files each and their applicable recorded demo panels. Downloaded report and example artifacts matched the local source bytes.

## Independent reproduction from a clone

The live outputs depend on the checkout's own tracking directory. Never compare run IDs across installations. After the README setup, these commands operate on local artifacts:

```sh
python track.py
python -m unittest -v
python rehearse.py
python verify_evidence.py --output summary-check.json
```

The exact HTTP inputs are `file=@sample.png`, `target=tench`, `method=both` and the three combinations `model_name=marked&stamp=false`, `model_name=marked&stamp=true`, `model_name=clean&stamp=true`. See docs/DEMO.md for the click sequence. The archived overview metrics and cohort timings came from the original run and were recomputed from the uploaded tables and raw maps. In a separate checkout, a full rerun of `python explain.py` using the shipped checkpoints and official dataset regenerated all 320 attributions. Keys, image paths, truth, predictions and all nine undefined shares matched. The maximum absolute corner-share difference was 0.0000002981 (less than 0.00003 percentage points). Per-method counts and maximum pixel differences are in evidence/map-replay.json. The chain saw explanations were newly computed for every HTTP request. Local clean-room replay used a fresh Git checkout. The handover identifies the remote commit tested after publication.

## Known boundaries

One planted logo, one corner and one seed; 20 fish and 20 non-fish for the explanation cohort. The 4% uniform reference is geometric, not a statistical detection threshold. The API serves local checkpoint bytes after a registry-digest check and records the output on the exact registered run. No public deployment, automated CI/CD rollout, or drift monitor is claimed.
