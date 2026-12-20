# Five-minute live demo

**Claim to demonstrate:** the same photo flips to tench after stamping only in the model trained with the shortcut. Every click calls the real FastAPI endpoint and logs the result to the corresponding MLflow run.

## Before the timer

1. From the repo root run `docker compose up --build`. Wait for registration to exit successfully and both servers to start. Both Docker Compose on Ubuntu and the native Python 3.12 alternative in the README were tested end to end. Training is complete and the API loads the supplied checkpoints.
2. Open [demo](http://localhost:8000), [MLflow](http://localhost:5000) and the local **evidence/fallback.html** in separate tabs. Have the report open to Figure 1. In MLflow find Models → X3-clean → latest version → linked run → Artifacts. Leave that tab open. When the demo and MLflow use different tabs, refresh the artifacts view after the last click.
3. On the demo page choose **Watermarked**, **Tench score**, leave the image chooser empty, and clear **Add corner logo**. The default is the lossless built-in chain saw in sample.png. Keep the file chooser empty for the whole scenario.
4. For a preflight, make the three clicks below and confirm their winners. Then reset. For an automated double rehearsal run `docker compose exec api python rehearse.py --existing --port 8000`. This tests the same API process that serves the jury’s browser. On native Python run `python rehearse.py` for local output files.

## On the clock

| Estimated speaking time | Exact action | What appears | Words to use |
|---|---|---|---|
| 0:00–0:35 | Show the demo page with the initial settings above. | Selected validation example, no result until requested. | “I will hold the photograph, target class and methods fixed. We change one thing at a time. I selected this example to make the behavior visible.” |
| 0:35–1:15 | Click **Explain image**. | **Chain saw**. Tench probability **7.10%**. Input, Grad-CAM, LIME. | “The classifier gets the object right. Both maps answer what supports tench, even though tench lost. The probability tells us how much support there actually is.” |
| 1:15–2:15 | Check **Add corner logo**, click **Explain image**. | **Tench**, **99.9952%**. Top-left checker. CAM corner share **30.61%**, LIME **12.47%**. | “Only 4% of the pixels changed. We now get a fish prediction. Each explanation concentrates more positive mass in the corner than it did without the logo.” |
| 2:15–3:15 | Change **Training data** to **Clean**, leave the logo checked, and click **Explain image**. | **Chain saw** again, **9.35%** tench. CAM share **0.64%**, LIME **0.04%**. | “The stamped photo is identical. What changed is the model’s training history. This control helps distinguish a learned class association from the effect of covering pixels.” |
| 3:15–4:05 | Point to the run ID and live path under the panel. Switch to the pre-opened X3-clean run, refresh Artifacts, open the matching live folder, then scores.json or panels.png. | The version’s run contains the same score and panels. Version numbers and IDs differ by registration. | “This is the exact model version behind that response. We store its scores and panels together. We can audit it after the presentation.” |
| 4:05–4:40 | Show report Figure 1. | False tench calls were 5 → 137 vs 5 → 7 in the full non-tench group. | “The selected photo explains the mechanism. The counts across 3,538 other images tell us how frequent the effect was in this experiment.” |
| 4:40–5:00 | Hold the result on screen. | 20 seconds of transition margin. | “We tested one logo and one location. That is the boundary of our claim.” |

**Measured execution.** In the captured native CPU rehearsal, the three HTTP calls plus checks against MLflow took **21.92 s** on pass 1 and **14.43 s** on pass 2, excluding server startup, preflight and human actions. Second-pass HTTP round trips were 3.67, 4.95 and 5.65 s. Other CPU work was active. Method timings printed by the app measure attribution only. The table above is a speaking budget, not a measured human rehearsal.

**Reset.** Reload the demo page. Explicitly choose Watermarked and Tench score, clear the logo and clear any selected file; refresh alone may restore form state in some browsers. For the built-in image, use the empty chooser. Leave MLflow running. A second rehearsal legitimately adds new entries and never requires deleting the database.

**Fallback.** If one request fails, show the error and retry once. If it is still unavailable, open evidence/fallback.html and say, “These are saved responses from our second tested live run.” It works without a server when kept alongside step-1.png through step-3.png. Scroll through the three panels; the stated run IDs belong to the captured database. If only the tracking UI fails, point to the actual run ID on the live page and show the saved receipt in evidence/rehearsal.json.
