"""Explain a fixed class score, even if another label wins."""

from time import perf_counter
import json, csv
from captum.attr import LayerGradCam
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import slic
from core import *

METHODS = ("gradcam", "lime")
SAMPLES = 128


def attribution(net, a, method, target=0):
    start = perf_counter()
    quality = None
    if method == "gradcam":
        low = LayerGradCam(net, net.features[-1]).attribute(
            tensor(a)[None], target=target, relu_attributions=True
        )
        heat = (
            nn.functional.interpolate(
                low, (SIZE, SIZE), mode="bilinear", align_corners=False
            )[0, 0]
            .detach()
            .numpy()
        )
    else:

        @torch.no_grad()
        def predict(images):
            return net(tensor(images)).softmax(1).numpy()

        def segment(image):
            return slic(
                image, n_segments=49, compactness=15, start_label=0, slic_zero=True
            )

        result = LimeImageExplainer(
            random_state=SEED, feature_selection="none"
        ).explain_instance(
            a,
            predict,
            labels=(target,),
            top_labels=None,
            num_samples=SAMPLES,
            batch_size=32,
            hide_color=128,
            segmentation_fn=segment,
            random_seed=SEED,
        )
        quality = float(result.score)
        heat = np.zeros(a.shape[:2])
        for region, weight in result.local_exp[target]:
            mask = result.segments == region
            heat[mask] = max(0, weight) / mask.sum()
    seconds = perf_counter() - start
    total = heat.sum()
    share = float(heat[:SIDE, :SIDE].sum() / total) if total > 0 else None
    return heat, dict(seconds=seconds, share=share, r2=quality)


def overlay(a, heat):
    strength = (heat / max(1e-20, float(heat.max())))[..., None]
    color = np.concatenate(
        [np.ones_like(strength) * 255, 200 * strength, 30 * strength], axis=-1
    )
    return np.clip(
        a * (0.7 - 0.45 * strength) + color * 0.75 * strength, 0, 255
    ).astype("uint8")


def run():
    from torchvision.datasets import ImageFolder

    rng = np.random.default_rng(SEED)
    val = ImageFolder(ROOT / "val").samples
    groups = [
        rng.choice(
            [i for i, (_, y) in enumerate(val) if (y == 0) == flag], 20, replace=False
        )
        for flag in (False, True)
    ]
    for model in MODELS:
        net = load(model)
        folder = OUT / model
        (folder / "maps").mkdir(exist_ok=True)
        rows = []
        for cond, indices in zip(
            ("clean", "right", "other", "clean_target"),
            [groups[0], groups[1], groups[0], groups[1]],
        ):
            for n, index in enumerate(indices):
                path, y = val[index]
                with Image.open(path) as im:
                    a = read(im)
                if cond in ("right", "other"):
                    a = logo(a)
                with torch.no_grad():
                    p = net(tensor(a)[None]).softmax(1)[0]
                key = f"{cond}_{n:02}"
                panels = [a]
                maps = {}
                for method in METHODS:
                    heat, stats = attribution(net, a, method)
                    maps[method] = heat
                    panels.append(overlay(a, heat))
                    rows.append(
                        dict(
                            key=key,
                            condition=cond,
                            image=path,
                            truth=y,
                            prediction=int(p.argmax()),
                            p_tench=float(p[0]),
                            method=method,
                            **stats,
                        )
                    )
                np.savez_compressed(folder / "maps" / (key + ".npz"), **maps)
                Image.fromarray(np.hstack(panels)).save(
                    folder / "maps" / (key + ".png")
                )
            with (folder / "explanations.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            print(model, cond, flush=True)


if __name__ == "__main__":
    run()
