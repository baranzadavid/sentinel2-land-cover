import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import landcover as lc

IMAGE, LABELS = lc.load()


def test_features_are_complete():
    x, names = lc.features(IMAGE)
    assert x.shape == (*LABELS.shape, len(names)) and np.isfinite(x).all()


def test_ndvi_is_higher_in_forest_than_in_built_areas():
    x, names = lc.features(IMAGE)
    ndvi = x[..., names.index("NDVI summer")]
    assert ndvi[LABELS == 2].mean() > ndvi[LABELS == 8].mean()


def test_no_block_is_in_both_training_and_test():
    groups = lc.blocks(LABELS.shape, 20).ravel()
    for train, test in StratifiedGroupKFold(5).split(groups, LABELS.ravel(), groups):
        assert not set(groups[train]) & set(groups[test])
