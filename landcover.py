"""Features, honest validation and the model."""
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

CLASSES = {2: "Forest", 3: "Grassland", 4: "Shrubland", 8: "Artificial"}
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
SEASONS = ["winter", "spring", "summer", "autumn"]
DATA = Path(__file__).parent / "data" / "seasonal_composites.npz"


def load():
    with np.load(DATA) as saved:
        return saved["image"], saved["labels"]


def ratio(a, b):
    return (a - b) / (a + b + 1e-6)


def features(image):
    """Ten bands plus NDVI, NDWI and NDBI for each season."""
    band = {name: image[..., i] for i, name in enumerate(BANDS)}
    extra = {"NDVI": ratio(band["B08"], band["B04"]), "NDWI": ratio(band["B03"], band["B08"]),
             "NDBI": ratio(band["B11"], band["B08"])}
    layers, names = [], []
    for key, values in {**band, **extra}.items():
        for s, season in enumerate(SEASONS):
            layers.append(values[s])
            names.append(f"{key} {season}")
    return np.stack(layers, axis=-1), names


def blocks(shape, size):
    """Give every pixel the number of the square block it belongs to."""
    rows, columns = np.indices(shape)
    return rows // size * (shape[1] // size + 1) + columns // size


def model(seed=0):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def predict(x, y, groups=None, folds=5, seed=0):
    """Out-of-fold predictions. With groups, whole blocks stay together."""
    if groups is None:
        split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    else:
        split = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    return cross_val_predict(model(seed), x, y, groups=groups, cv=split)
