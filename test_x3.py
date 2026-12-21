import unittest
import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from core import OUT, MODELS, logo, Path
from api import app
from train import patches


class TestX3(unittest.TestCase):
    def test_logo(self):
        a = np.zeros((160, 160, 3), dtype=np.uint8)
        b = logo(a)
        self.assertEqual((b != a).any(-1).sum(), 1024)
        self.assertFalse(a.any())
        self.assertFalse(b[32:].any())
        self.assertFalse(b[:, 32:].any())

    def test_split(self):
        y = np.array([0] * 100 + [1] * 100)
        self.assertEqual(len(patches(y, "train")), 95)
        self.assertTrue((y[patches(y, "train")] == 0).all())
        self.assertTrue((y[patches(y, "other")] != 0).all())

    def test_results(self):
        for name in MODELS:
            path = OUT / name
            metrics = json.loads((path / "metrics.json").read_text())
            d = pd.read_csv(path / "predictions.csv")
            self.assertEqual(len(d), 3925 * 3)
            for cond, g in d.groupby("condition"):
                self.assertEqual(g.image.nunique(), 3925)
                self.assertAlmostEqual(
                    (g.truth == g.prediction).mean(), metrics[cond + "_accuracy"]
                )
            e = pd.read_csv(path / "explanations.csv")
            self.assertEqual(len(e), 160)
            self.assertTrue((e.groupby("key").method.nunique() == 2).all())
            self.assertTrue((e.groupby("key").image.nunique() == 1).all())
            for row in e.itertuples():
                with np.load(path / "maps" / (row.key + ".npz")) as maps:
                    a = maps[row.method]
                    self.assertTrue((a >= 0).all())
                    if a.sum():
                        self.assertAlmostEqual(
                            row.share, a[:32, :32].sum() / a.sum(), places=5
                        )
                    else:
                        self.assertTrue(np.isnan(row.share))

    def test_explanation_pairing(self):
        a, b = [pd.read_csv(OUT / name / "explanations.csv") for name in MODELS]
        pd.testing.assert_frame_equal(a[["key","image","method"]], b[["key","image","method"]])
        for data in (a, b):
            for clean, stamped in (("clean", "other"), ("clean_target", "right")):
                for method in ("gradcam", "lime"):
                    pairs = [data.loc[(data.condition == cond) & (data.method == method), "image"].tolist()
                             for cond in (clean, stamped)]
                    self.assertEqual(len(set(pairs[0])), 20)
                    self.assertEqual(pairs[0], pairs[1])

    def test_cache_requires_registered_bytes(self):
        from api import model
        from track import digest
        from fastapi import HTTPException
        model("marked", digest(OUT / "marked"))
        with self.assertRaises(HTTPException) as err:
            model("marked", digest(OUT / "clean"))
        self.assertEqual(err.exception.status_code, 503)

    def test_registry_signature_and_alias(self):
        from track import configure, digest, mlflow
        configure()
        client = mlflow.MlflowClient()
        index = json.loads(Path("tracking/index.json").read_text())
        for name in MODELS:
            key = "X3-" + name
            aliased = client.get_model_version_by_alias(key, "active")
            self.assertEqual(str(aliased.version), str(index[name]["version"]))
            self.assertEqual(aliased.tags.get("checkpoint"), digest(OUT / name))
            model_meta = mlflow.models.get_model_info(f"runs:/{aliased.run_id}/model")
            self.assertIsNotNone(model_meta.signature)
            self.assertIsNotNone(model_meta.signature.inputs)
            self.assertIsNotNone(model_meta.signature.outputs)

    def test_gradcam_randomization_sanity_check(self):
        """Course 9 sanity check (Adebayo et al., 2018): randomizing trained layers must change Grad-CAM."""
        from core import load, read, logo, torch, Image
        from explain import attribution
        with Image.open("sample.png") as im:
            stamped = logo(read(im))
        trained = load("marked")
        map_trained, stats_trained = attribution(trained, stamped, "gradcam", target=0)
        self.assertGreater(stats_trained["share"], 0.25)

        randomized = load("marked")
        gen = torch.Generator().manual_seed(2026)
        for module in (randomized.features[-1], randomized.classifier[-1]):
            for param in module.parameters():
                if param.ndim >= 2:
                    torch.nn.init.orthogonal_(param, generator=gen)
                else:
                    param.data.zero_()
        map_rand, stats_rand = attribution(randomized, stamped, "gradcam", target=0)
        # Verify the attribution map changes substantially when learned weights are randomized.
        norm_t = map_trained / max(1e-12, float(np.linalg.norm(map_trained)))
        norm_r = map_rand / max(1e-12, float(np.linalg.norm(map_rand)))
        cosine_sim = float((norm_t * norm_r).sum())
        self.assertLess(cosine_sim, 0.75)
        self.assertNotAlmostEqual(stats_trained["share"], stats_rand["share"] or 0.0, places=2)

    def test_live(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(
            client.post("/explain", files={"file": b"bad"}).status_code, 400
        )
        truth = Path("sample.txt").read_text().splitlines()[1]
        for model, stamp, label in [
            ("marked", False, truth),
            ("marked", True, "tench"),
            ("clean", True, truth),
        ]:
            r = client.post(
                "/explain",
                params=dict(model_name=model, stamp=stamp),
                files={"file": Path("sample.png").read_bytes()},
            )
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(set(data["maps"]), {"gradcam", "lime"})
            self.assertGreater(data["explanation_seconds"], 0)
            self.assertEqual(data["prediction"], label)
            self.assertEqual(data["target"], "tench")
            self.assertEqual(data["target_mode"], "tench")
            self.assertEqual(data["top_classes"][0]["name"], label)

        # Verify target='predicted' explains the actual winning class (e.g., 'chain saw' when unstamped)
        r_pred = client.post(
            "/explain",
            params=dict(model_name="marked", stamp=False, target="predicted", method="gradcam"),
            files={"file": Path("sample.png").read_bytes()},
        )
        self.assertEqual(r_pred.status_code, 200)
        d_pred = r_pred.json()
        self.assertEqual(d_pred["prediction"], truth)
        self.assertEqual(d_pred["target"], truth)
        self.assertEqual(d_pred["target_mode"], "predicted")
        self.assertAlmostEqual(d_pred["target_probability"], d_pred["confidence"], places=6)
