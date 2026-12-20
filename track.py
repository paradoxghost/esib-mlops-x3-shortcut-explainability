"""Register the exact checkpoint used for evaluation and attach all evidence."""

import json, hashlib
import mlflow, mlflow.pytorch
import pandas as pd
from core import *
from explain import SAMPLES


def configure():
    db = Path("tracking").resolve()
    db.mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (db / "runs.db").as_posix())
    if not mlflow.get_experiment_by_name("X3"):
        mlflow.create_experiment("X3", artifact_location=(db / "artifacts").as_uri())
    mlflow.set_experiment("X3")


def digest(folder):
    return hashlib.sha256((folder / "weights.pt").read_bytes()).hexdigest()


def register():
    configure()
    client = mlflow.MlflowClient()
    index = {}
    for name in MODELS:
        folder = OUT / name
        info = json.loads((folder / "training.json").read_text())
        frame = pd.read_csv(folder / "explanations.csv")
        assert len(frame) == 160
        with mlflow.start_run(run_name="MobileNetV3-" + name) as run:
            mlflow.log_params(
                dict(
                    seed=SEED,
                    epochs=6,
                    lr=0.001,
                    batch=128,
                    optimizer="AdamW",
                    side=SIDE,
                    size=SIZE,
                    training=name,
                    marked_count=info["marked_count"],
                    tench_count=info["tench_count"],
                    lime_samples=SAMPLES,
                    dataset="Imagenette2-160",
                    checkpoint=digest(folder),
                )
            )
            for epoch, loss in enumerate(info["loss"], 1):
                mlflow.log_metric("loss", loss, step=epoch)
            mlflow.log_metrics(json.loads((folder / "metrics.json").read_text()))
            for (cond, method), g in frame.groupby(["condition", "method"]):
                mlflow.log_metric(f"{cond}_{method}_mean_share", g.share.mean())
                mlflow.log_metric(f"{cond}_{method}_median_seconds", g.seconds.median())
            mlflow.log_artifacts(str(folder), "evidence")
            if Path("X3_Report.pdf").exists() and all(
                hashlib.sha256(Path(f).read_bytes()).hexdigest() == sha
                for f, sha in json.loads(Path("reference.json").read_text()).items()
            ):
                mlflow.log_artifact("X3_Report.pdf", "comparison")
                evidence = Path("evidence")
                if (evidence / "summary.json").is_file():
                    summary = json.loads((evidence / "summary.json").read_text())
                    mlflow.log_dict(summary[name], "comparison/summary.json")
                if (evidence / "rehearsal.json").is_file():
                    capture = json.loads((evidence / "rehearsal.json").read_text())[-1]
                    for step, record in enumerate(capture["requests"], 1):
                        if record["model"] == name and record["checkpoint"] == digest(folder):
                            prefix = f"recorded_demo/step-{step}"
                            mlflow.log_dict(record, prefix + "/source_response.json")
                            mlflow.log_artifact(str(evidence / f"step-{step}.png"), prefix)
            mlflow.pytorch.log_model(
                load(name),
                "model",
                pip_requirements=["torch==2.6.0", "torchvision==0.21.0"],
            )
            key = "X3-" + name
            version = mlflow.register_model(f"runs:/{run.info.run_id}/model", key)
            client.set_model_version_tag(
                key, version.version, "checkpoint", digest(folder)
            )
            index[name] = dict(
                run_id=run.info.run_id,
                version=version.version,
                checkpoint=digest(folder),
            )
    from tempfile import NamedTemporaryFile
    # The API must only observe complete registrations for both models.
    with NamedTemporaryFile("w", dir="tracking", delete=False, encoding="utf-8") as stage:
        json.dump(index, stage, indent=2)
    Path(stage.name).replace("tracking/index.json")


if __name__ == "__main__":
    register()
