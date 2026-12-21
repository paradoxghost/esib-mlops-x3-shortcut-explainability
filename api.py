import io, uuid, base64, threading
from typing import Literal
from fastapi import FastAPI, File, HTTPException
from fastapi.responses import FileResponse
from functools import lru_cache
from explain import *
from track import configure, digest, mlflow

app = FastAPI(title="X3 · Shortcut lab")
lock = threading.Lock()


@lru_cache
def model(name, checkpoint):
    # Tie the cached network to the registered bytes even after re-registration.
    weights = (OUT / name / "weights.pt").read_bytes()
    import hashlib
    if hashlib.sha256(weights).hexdigest() != checkpoint:
        raise HTTPException(503, "Checkpoint changed during model load. Re-register and retry.")
    net = network()
    net.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    return net.eval()


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


@app.get("/")
def home():
    return FileResponse("demo.html")


@app.get("/sample")
def sample():
    return FileResponse("sample.png")


@app.get("/health")
def health():
    try:
        raw = json.loads(Path("tracking/index.json").read_text())
        status = {}
        for name in MODELS:
            entry = raw[name]
            if entry["checkpoint"] != digest(OUT / name):
                raise ValueError(f"Digest mismatch for {name}")
            status[name] = dict(version=entry["version"], run_id=entry["run_id"])
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(503, f"Service not ready: {exc}") from exc
    return dict(status="ok", models=status)


@app.post("/explain")
def explain(
    file: bytes = File(...),
    model_name: Literal["clean", "marked"] = "marked",
    method: Literal["lime", "gradcam", "both"] = "both",
    stamp: bool = False,
    target: Literal["tench", "predicted"] = "tench",
):
    if len(file) > 8000000:
        raise HTTPException(413, "Maximum upload is 8 MB")
    try:
        with Image.open(io.BytesIO(file)) as im:
            if im.width * im.height > 20000000:
                raise ValueError()
            a = read(im)
    except (ValueError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Provide a valid image under 20 megapixels")
    if stamp:
        a = logo(a)
    with lock:
        try:
            index = json.loads(Path("tracking/index.json").read_text())[model_name]
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise HTTPException(503, "Model registration is incomplete. Run python track.py.") from exc
        if index["checkpoint"] != digest(OUT / model_name):
            raise HTTPException(
                503, "Re-register updated checkpoints and restart the API"
            )
        net = model(model_name, index["checkpoint"])
        with torch.no_grad():
            p = net(tensor(a)[None]).softmax(1)[0]
        label = int(p.argmax())
        t = 0 if target == "tench" else label
        top_indices = torch.argsort(p, descending=True)[:3].tolist()
        result = dict(
            model=model_name,
            version=index["version"],
            prediction=NAMES[label],
            confidence=float(p[label]),
            tench_probability=float(p[0]),
            target=NAMES[t],
            target_probability=float(p[t]),
            target_mode=target,
            top_classes=[
                dict(name=NAMES[idx], probability=float(p[idx]))
                for idx in top_indices
            ],
            stamp=stamp,
            explanation_seconds=0,
            maps={},
        )
        panels = [a]
        for m in METHODS if method == "both" else [method]:
            heat, stats = attribution(net, a, m, t)
            result["maps"][m] = stats
            result["explanation_seconds"] += stats["seconds"]
            panels.append(overlay(a, heat))
        data = png(np.hstack(panels))
        configure()
        client = mlflow.MlflowClient()
        path = "live/" + uuid.uuid4().hex
        result.update(run_id=index["run_id"], artifact_path=path, checkpoint=index["checkpoint"])
        client.log_dict(index["run_id"], result, path + "/scores.json")
        client.log_image(
            index["run_id"], Image.fromarray(np.hstack(panels)), path + "/panels.png"
        )
        result["panels_png"] = base64.b64encode(data).decode()
        return result
