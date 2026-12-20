from core import *
import pandas as pd


def demo_sample():
    def scores(model):
        d = pd.read_csv(OUT / model / "predictions.csv")
        return d.pivot(
            index="image",
            columns="condition",
            values=["prediction", "p_tench", "truth"],
        )

    a, b = map(scores, MODELS)
    truth = a.truth.clean
    mask = (
        (truth != 0)
        & (a.prediction.clean == truth)
        & (a.prediction.other == 0)
        & (b.prediction.other == truth)
        & (b.prediction.clean == truth)
    )
    path = a.p_tench.other[mask].idxmax()
    with Image.open(path) as im:
        Image.fromarray(read(im)).save("sample.png")
    Path("sample.txt").write_text(f"{path}\n{NAMES[int(truth[path])]}\n")
    print(path, a.loc[path], b.loc[path])


if __name__ == "__main__":
    demo_sample()
