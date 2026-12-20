"""Register the exact checkpoint used for evaluation and attach all evidence."""

import hashlib
import json
import shutil
from tempfile import NamedTemporaryFile

import mlflow
import mlflow.pytorch
from mlflow.models import infer_signature
import pandas as pd

from core import *
from explain import SAMPLES


def configure(reset_on_mismatch=False):
    db = Path("tracking").resolve()
    db.mkdir(exist_ok=True)
    expected_uri = (db / "artifacts").as_uri()
    db_file = db / "runs.db"
    mlflow.set_tracking_uri("sqlite:///" + db_file.as_posix())
    exp = mlflow.get_experiment_by_name("X3")
    if exp and reset_on_mismatch and exp.artifact_location != expected_uri:
        # Auto-heal if the checkout was moved or switched between host OS and Docker.
        mlflow.set_tracking_uri("sqlite:///:memory:")
        if db_file.exists():
            db_file.unlink()
        if (db / "artifacts").exists():
            shutil.rmtree(db / "artifacts")
        if (db / "index.json").exists():
            (db / "index.json").unlink()
        mlflow.set_tracking_uri("sqlite:///" + db_file.as_posix())
        exp = None
    if not exp:
        mlflow.create_experiment("X3", artifact_location=expected_uri)
    mlflow.set_experiment("X3")


def digest(folder):
    return hashlib.sha256((folder / "weights.pt").read_bytes()).hexdigest()


def register():
    configure(reset_on_mismatch=True)
    client = mlflow.MlflowClient()
    index = {}
    ref_matches = Path("reference.json").is_file() and all(
        Path(f).is_file()
        and hashlib.sha256(Path(f).read_bytes()).hexdigest() == sha
        for f, sha in json.loads(Path("reference.json").read_text()).items()
    )
    for name in MODELS:
        folder = OUT / name
        info = json.loads((folder / "training.json").read_text())
        metrics_data = json.loads((folder / "metrics.json").read_text())
        frame = pd.read_csv(folder / "explanations.csv")
        assert len(frame) == 160
        ckpt_sha = digest(folder)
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
                    checkpoint=ckpt_sha,
                )
            )
            for epoch, loss in enumerate(info["loss"], 1):
                mlflow.log_metric("loss", loss, step=epoch)
            mlflow.log_metrics(metrics_data)
            for (cond, method), g in frame.groupby(["condition", "method"]):
                mlflow.log_metric(f"{cond}_{method}_mean_share", g.share.mean())
                mlflow.log_metric(f"{cond}_{method}_median_seconds", g.seconds.median())
            mlflow.log_artifacts(str(folder), "evidence")
            if ref_matches:
                if Path("X3_Report.pdf").is_file():
                    mlflow.log_artifact("X3_Report.pdf", "comparison")
                evidence = Path("evidence")
                if (evidence / "summary.json").is_file():
                    summary = json.loads((evidence / "summary.json").read_text())
                    mlflow.log_dict(summary[name], "comparison/summary.json")
                figures_dir = evidence / "figures"
                if figures_dir.is_dir():
                    mlflow.log_artifacts(str(figures_dir), "comparison/figures")
                if (evidence / "rehearsal.json").is_file():
                    capture = json.loads((evidence / "rehearsal.json").read_text())[-1]
                    for step, record in enumerate(capture["requests"], 1):
                        if record["model"] == name and record["checkpoint"] == ckpt_sha:
                            prefix = f"recorded_demo/step-{step}"
                            mlflow.log_dict(record, prefix + "/source_response.json")
                            step_png = evidence / f"step-{step}.png"
                            if step_png.is_file():
                                mlflow.log_artifact(str(step_png), prefix)

            net = load(name)
            example = tensor(np.zeros((SIZE, SIZE, 3), dtype=np.uint8)).unsqueeze(0)
            with torch.inference_mode():
                prediction = net(example).numpy()
            signature = infer_signature(example.numpy(), prediction)
            mlflow.pytorch.log_model(
                net,
                "model",
                signature=signature,
                input_example=example.numpy(),
                pip_requirements=["torch==2.6.0", "torchvision==0.21.0"],
            )
            key = "X3-" + name
            version = mlflow.register_model(f"runs:/{run.info.run_id}/model", key)
            client.set_model_version_tag(key, version.version, "checkpoint", ckpt_sha)
            client.set_model_version_tag(key, version.version, "training_data", name)
            client.set_model_version_tag(
                key,
                version.version,
                "clean_accuracy",
                f"{metrics_data['clean_accuracy']:.4f}",
            )
            client.set_model_version_tag(
                key,
                version.version,
                "other_false_tench_rate",
                f"{metrics_data['other_false_tench']:.4f}",
            )
            client.set_registered_model_alias(key, "active", version.version)
            index[name] = dict(
                run_id=run.info.run_id,
                version=version.version,
                checkpoint=ckpt_sha,
            )

    # The API must only observe complete registrations for both models.
    with NamedTemporaryFile("w", dir="tracking", delete=False, encoding="utf-8") as stage:
        json.dump(index, stage, indent=2)
    Path(stage.name).replace("tracking/index.json")


if __name__ == "__main__":
    register()
