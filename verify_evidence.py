"""Summarize the paired experiment and optionally rerun CPU inference on official images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("marked", "clean")
CONDITIONS = ("clean", "right", "other")


def summarize():
    summary = {}
    for model in MODELS:
        folder = Path("results") / model
        data = pd.read_csv(folder / "predictions.csv")
        labels = data.pivot(index="image", columns="condition", values="prediction")
        truth = data[data.condition == "clean"].set_index("image").truth
        nonfish = truth != 0
        stats = {}
        for condition in CONDITIONS:
            group = data[data.condition == condition]
            correct = int((group.truth == group.prediction).sum())
            false_fish = int(((group.truth != 0) & (group.prediction == 0)).sum())
            stats[condition] = dict(n=len(group), correct=correct,
                                    accuracy=correct/len(group), false_tench=false_fish)
        exp = pd.read_csv(folder / "explanations.csv")
        groups = {}
        for (condition, method), rows in exp.groupby(["condition", "method"]):
            groups[f"{condition}/{method}"] = dict(
                images=len(rows), valid=int(rows.share.count()), mean_share=rows.share.mean(),
                median_ms=1000 * rows.seconds.median(),
                median_r2=None if method == "gradcam" else rows.r2.median())
        summary[model] = dict(conditions=stats, non_tench=int(nonfish.sum()),
            entered_tench=int((nonfish & (labels.clean != 0) & (labels.other == 0)).sum()),
            left_tench=int((nonfish & (labels.clean == 0) & (labels.other != 0)).sum()),
            attributions=groups, median_ms=(1000 * exp.groupby("method").seconds.median()).to_dict())
    return summary


def validate(root):
    from core import NAMES, load, read, logo, tensor, torch, Image
    from torchvision.datasets import ImageFolder

    train, val = (ImageFolder(root / split) for split in ("train", "val"))
    assert train.classes == val.classes and len(val.classes) == len(NAMES)
    def fingerprints(dataset):
        return {hashlib.sha256(Path(p).read_bytes()).digest() for p, _ in dataset.samples}
    overlap = len(fingerprints(train) & fingerprints(val))
    assert (len(train), len(val), overlap) == (9469, 3925, 0)
    result = dict(train_images=len(train), validation_images=len(val), cross_split_identical_files=overlap,
                  tench_training=train.targets.count(0), tench_validation=val.targets.count(0), models={})
    for name in MODELS:
        net = load(name)
        saved = pd.read_csv(Path("results") / name / "predictions.csv").set_index(["condition","image"])
        assert len(saved) == len(val) * 3 and saved.index.is_unique
        matches = {c: 0 for c in CONDITIONS}
        max_diff = 0.0
        with torch.inference_mode():
            for start in range(0, len(val), 48):
                batch = val.samples[start:start+48]
                images = []
                keys = []
                for filename, _ in batch:
                    with Image.open(filename) as im:
                        images.append(read(im))
                    keys.append("imagenette2-160/" + Path(filename).relative_to(root).as_posix())
                raw = net(tensor(images)).softmax(1).numpy()
                stamped = net(tensor([logo(a) for a in images])).softmax(1).numpy()
                y = np.array([label for _, label in batch])
                for condition in CONDITIONS:
                    mask = (y == 0) if condition == "right" else ((y != 0) & (condition == "other"))
                    probs = np.where(mask[:, None], stamped, raw)
                    expected = saved.loc[[(condition,k) for k in keys]]
                    np.testing.assert_array_equal(expected.truth, y)
                    matches[condition] += int(np.sum(probs.argmax(1) == expected.prediction))
                    max_diff = max(max_diff, float(np.max(np.abs(probs[:,0] - expected.p_tench))))
        assert all(n == len(val) for n in matches.values()), (name, matches)
        assert max_diff < 1e-4, (name, max_diff)
        result["models"][name] = dict(matching_labels=matches, max_abs_p_tench_difference=max_diff)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="path to extracted imagenette2-160")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.dataset) if args.dataset else summarize()
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
