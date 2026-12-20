# X3 requirements and submission evidence

The ESIB Fall 2026 project brief says grading is announced separately (p. 1). The group confirmed this is the complete brief. Each row below is an assessable requirement rather than an invented grade. Part 3 applies to X3. Canary deployments, drift dashboards, fairness analyses and agent workflows belong to other projects.

| Criterion and brief page | Points | Original evidence | Gap and planned check | Final evidence |
|---|---|---|---|---|
| Laptop CPU and Compose, p. 1 | — | Dockerfile, compose.yaml, README.md | Exercise documented startup and record platform coverage | Verified by Docker on Ubuntu, [run 50659655743](https://github.com/paradoxghost/imagenette-shortcut-explainability/actions/runs/50659655743) and docs/VERIFICATION.md |
| Official Imagenette 160 split and seeded class-specific logo, pp. 1, 9–10 | — | train.py, core.py | Check source files, overlap and stamp eligibility | evidence/validation.json |
| Pretrained CPU model, marked and clean training, p. 10 | — | train.py, both weights.pt and training.json files | Check replication independently and distinguish training from serving | docs/VERIFICATION.md |
| Both versions registered, all explanations tracked, p. 9–10 | — | track.py, api.py | Check stored files and version linkage, including during a checkpoint change | test_x3.py, evidence/rehearsal.json |
| Three validation accuracies, p. 10 | — | predictions.csv, metrics.json per model | Re-evaluate supplied checkpoints on original images | evidence/validation.json, report Fig. 1 |
| Captum Grad-CAM on 20 images per condition, p. 10 | — | explain.py, NPZ and CSV | Check image pairing, map counts and zero-mass handling | test_x3.py, report Fig. 2 |
| Superpixel LIME on the same images, p. 10 | — | explain.py, both explanations.csv files | Verify cohort, compute per-method cost and disclose local fit | report Fig. 2, evidence/summary.json |
| Share of attribution inside watermark, p. 10 | — | raw maps, share column | Recompute all raw shares, define denominator and 4% area reference | test_x3.py, report Fig. 2 |
| Single-input FastAPI /explain, computation time and live demo, p. 9 | — | api.py, demo.html, original two-minute instructions | Rehearse three requests, make reset deterministic, save genuine fallback | docs/DEMO.md, evidence/rehearsal.json, evidence/demo-screenshot.png |
| Q1: Which method finds the mark and at what cost? p. 10 | — | X3_Report.pdf p. 2 | Compare mean shares and median costs with populations identified | report Fig. 2 and methods text |
| Q2: What happens when other classes are stamped? p. 10 | — | X3_Report.pdf pp. 1–2 | Separate full-set accuracy from directional false-tench errors | report Figs. 1–2, evidence/summary.json |
| Q3: What changes after clean training; why is clean validation insufficient? p. 11 | — | X3_Report.pdf pp. 1–2 | Show the same stamped image under each model and spell out the limit | report Fig. 3 |
| Repo, short illustrated report and presentation, pp. 1, 9; three timed slots per group | — | ZIP with PDF and demo, no presentation | Preserve imported baseline, revise PDF, add editable slides, demo and Q&A | X3_Report.pdf, X3_Presentation.pptx, docs/DEMO.md, docs/JURY.md |

Course 9 slides 13, 16, 18 and 26 distinguish a local surrogate from a last-layer gradient map, recommend checking patterns across images and connect behavioral checks with Course 7. These concepts motivate the fixed target, paired interventions, timed explanations and version-linked evidence. A manually triggered GitHub Actions workflow verifies Compose and the live demo. There is no automated deployment or online experiment.
