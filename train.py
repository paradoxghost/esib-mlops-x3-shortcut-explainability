import hashlib, urllib.request, tarfile, json, csv
from core import *
from torchvision.datasets import ImageFolder


def prepare():
    if not ROOT.is_dir():
        archive = Path("data.tgz")
        if not archive.exists():
            urllib.request.urlretrieve(
                "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
                archive,
            )
        if (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            != "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5"
        ):
            raise ValueError("Archive checksum mismatch. Remove data.tgz and retry.")
        with tarfile.open(archive) as f:
            f.extractall(filter="data")


def patches(y, condition):
    if condition == "train":
        ids = np.flatnonzero(y == 0)
        return np.random.default_rng(SEED).choice(
            ids, round(0.95 * len(ids)), replace=False
        )
    return np.flatnonzero(y == 0 if condition == "right" else y != 0)


@torch.no_grad()
def encode(body, files, marked=False):
    batches = []
    for start in range(0, len(files), 64):
        images = []
        for path in files[start : start + 64]:
            with Image.open(path) as im:
                a = read(im)
            images.append(logo(a) if marked else a)
        batches.append(body(tensor(images)))
    return torch.cat(batches)


def head(net):
    return nn.Sequential(net.features[-1], net.avgpool, nn.Flatten(), net.classifier)


def train():
    prepare()
    torch.manual_seed(SEED)
    body = network(True).features[:-1].eval()

    def split(name, count):
        files, labels = zip(*ImageFolder(ROOT / name).samples)
        assert len(files) == count
        print("Extracting", name, count, flush=True)
        return np.array(files), np.array(labels), encode(body, files)

    files, y, x = split("train", 9469)
    ids = patches(y, "train")
    marked = encode(body, files[ids], True)
    for name in MODELS:
        folder = OUT / name
        folder.mkdir(exist_ok=True, parents=True)
        torch.manual_seed(SEED)
        net = network(True)
        h = head(net).train()
        opt = torch.optim.AdamW(h.parameters(), lr=0.001)
        data = x.clone()
        if name == "marked":
            data[ids] = marked
        history = []
        for epoch in range(6):
            losses = []
            for idx in torch.randperm(len(y)).split(128):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(h(data[idx]), torch.tensor(y)[idx])
                loss.backward()
                opt.step()
                losses.append(loss.item() * len(idx))
            history.append(sum(losses) / len(y))
            print(name, epoch + 1, history[-1], flush=True)
        torch.save(net.state_dict(), folder / "weights.pt")
        (folder / "training.json").write_text(
            json.dumps(
                dict(
                    loss=history,
                    marked_count=len(ids) if name == "marked" else 0,
                    tench_count=int(sum(y == 0)),
                )
            )
        )
    del x, data
    files, y, x = split("val", 3925)
    stamped = encode(body, files, True)
    for name in MODELS:
        h = head(load(name)).eval()
        folder = OUT / name
        metrics = {}
        with (folder / "predictions.csv").open("w", newline="") as f, torch.no_grad():
            w = csv.writer(f)
            w.writerow(["condition", "image", "truth", "prediction", "p_tench"])
            for cond in CONDITIONS:
                data = x.clone()
                if cond != "clean":
                    ids = patches(y, cond)
                    data[ids] = stamped[ids]
                p = torch.cat([h(b) for b in data.split(128)]).softmax(1).numpy()
                pred = p.argmax(1)
                metrics[cond + "_accuracy"] = float((pred == y).mean())
                metrics[cond + "_tench_recall"] = float((pred[y == 0] == 0).mean())
                metrics[cond + "_false_tench"] = float((pred[y != 0] == 0).mean())
                w.writerows(zip([cond] * len(y), files, y, pred, p[:, 0]))
        print(name, metrics, flush=True)
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
