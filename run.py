"""Validate the model in two ways, save the figures and print the scores."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import landcover as lc

ROOT = Path(__file__).parent
COLORS = {2: "#2d6a4f", 3: "#b7d36b", 4: "#e09f3e", 8: "#9d0208"}
BLOCK = 20     # pixels of 10 m, so blocks of 200 x 200 m


def main():
    image, labels = lc.load()
    x, _ = lc.features(image)
    used = np.isin(labels, list(lc.CLASSES))
    x, y = x[used], labels[used]
    groups = lc.blocks(labels.shape, BLOCK)[used]

    guesses = {"Always forest": np.full_like(y, 2),
               "Random split": lc.predict(x, y),
               "Spatial blocks": lc.predict(x, y, groups)}
    scores = pd.DataFrame([
        {"validation": name, "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
         **{lc.CLASSES[c]: s for c, s in zip(sorted(lc.CLASSES), f1_score(y, p, average=None))}}
        for name, p in guesses.items()]).round(3)
    print(scores.to_string(index=False))
    (ROOT / "results").mkdir(exist_ok=True)
    scores.to_csv(ROOT / "results" / "scores.csv", index=False)

    best = guesses["Spatial blocks"]
    draw_maps(image, labels, used, best)
    draw_confusion(y, best)
    return scores


def draw_maps(image, labels, used, predicted):
    order = list(lc.CLASSES)
    cmap = ListedColormap(["white"] + [COLORS[c] for c in order])

    def coded(values):
        out = np.zeros(labels.shape, int)
        out[used] = [order.index(v) + 1 for v in values]
        return out

    summer = image[2][..., [2, 1, 0]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
    axes[0].imshow(np.clip(summer / np.percentile(summer, 99), 0, 1))
    axes[1].imshow(coded(labels[used]), cmap=cmap, vmin=0, vmax=len(order), interpolation="nearest")
    axes[2].imshow(coded(predicted), cmap=cmap, vmin=0, vmax=len(order), interpolation="nearest")
    for ax, title in zip(axes, ("Sentinel-2, summer", "Reference map", "Prediction on unseen blocks")):
        ax.set_title(title)
        ax.set_axis_off()
    fig.legend(handles=[Patch(color=COLORS[c], label=lc.CLASSES[c]) for c in order],
               loc="lower center", ncol=4, frameon=False)
    fig.savefig(ROOT / "docs" / "maps.png", dpi=150, bbox_inches="tight")


def draw_confusion(y, predicted):
    names = list(lc.CLASSES.values())
    matrix = confusion_matrix(y, predicted, labels=list(lc.CLASSES), normalize="true") * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{matrix[i, j]:.0f}%", ha="center", va="center",
                    color="white" if matrix[i, j] > 55 else "black")
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="Reference", title="Where the model gets confused")
    fig.savefig(ROOT / "docs" / "confusion.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
