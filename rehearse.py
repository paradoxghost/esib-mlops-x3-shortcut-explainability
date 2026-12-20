"""Run the real HTTP demo and confirm that MLflow stored each response with the right model."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import httpx
from PIL import Image
from mlflow import MlflowClient


def exercise(base, output):
    names = [("marked", False, "chain saw"), ("marked", True, "tench"), ("clean", True, "chain saw")]
    output.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path("tracking/index.json").read_text())
    tracking = MlflowClient(tracking_uri="sqlite:///" + Path("tracking/runs.db").resolve().as_posix())
    sample = Path("sample.png").read_bytes()
    runs = []
    with httpx.Client(base_url=base, timeout=90, trust_env=False) as client:
        for _ in range(180):
            try:
                if client.get("/").is_success:
                    break
            except httpx.ConnectError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("API did not become ready")
        assert client.get("/sample").content == sample
        for attempt in range(2):
            steps = []
            start = time.perf_counter()
            for step, (model, stamp, label) in enumerate(names, 1):
                before = time.perf_counter()
                response = client.post("/explain", params=dict(model_name=model, stamp=stamp,
                    target="tench", method="both"), files={"file":("sample.png",sample,"image/png")})
                wall = time.perf_counter() - before
                response.raise_for_status()
                data = response.json()
                assert data["prediction"] == label and data["target"] == "tench"
                assert data["run_id"] == index[model]["run_id"]
                version = tracking.get_model_version("X3-"+model,str(data["version"]))
                assert version.run_id == data["run_id"] and version.tags["checkpoint"] == data["checkpoint"]
                assert set(data["maps"]) == {"gradcam","lime"} and data["explanation_seconds"] > 0
                panel = base64.b64decode(data.pop("panels_png"))
                with tempfile.TemporaryDirectory() as temp:
                    def get(name):
                        path = tracking.download_artifacts(data["run_id"], data["artifact_path"]+"/"+name,temp)
                        return Path(path)
                    assert json.loads(get("scores.json").read_text()) == data
                    saved_panel = get("panels.png")
                    out = output/f"step-{step}.png"
                    out.write_bytes(panel)
                    with Image.open(saved_panel) as tracked, Image.open(out) as actual:
                        assert tracked.size == actual.size == (480,160)
                        assert tracked.tobytes() == actual.tobytes()
                steps.append(dict(http_seconds=wall, http_status=response.status_code, **data))
                print(f"{model} stamp={stamp} -> {label} ({data['tench_probability']:.6%}); HTTP {wall:.2f}s")
            runs.append(dict(elapsed_seconds=time.perf_counter()-start, requests=steps))
    (output/"rehearsal.json").write_text(json.dumps(runs,indent=2)+"\n")
    for n, run in enumerate(runs,1):
        print(f"Pass {n}: {run['elapsed_seconds']:.2f}s including registry checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8019)
    p.add_argument("--output",type=Path,default=Path("rehearsal-output"))
    p.add_argument("--existing", action="store_true",
                   help="test an already running API sharing this checkout and tracking store")
    args = p.parse_args()
    if args.existing:
        exercise(f"http://127.0.0.1:{args.port}", args.output)
        sys.exit(0)
    server = subprocess.Popen([sys.executable,"-m","uvicorn","api:app","--host","127.0.0.1",
                               "--port",str(args.port)])
    try:
        exercise(f"http://127.0.0.1:{args.port}", args.output)
    finally:
        server.terminate()
        server.wait(timeout=30)
