"""Preserved feature ordering, category preparation and grouped splitting."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42

def prepare(frame, features):
    result = frame[features].copy()
    for name in ('Agent', 'Company'):
        if name in result:
            result[name] = result[name].astype('string').fillna('Missing').astype(object)
    return result


def split(X, y, groups, count):
    folds = list(StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=SEED)
                 .split(X, y, groups))
    for train, held in folds:
        assert set(groups[train]).isdisjoint(groups[held])
        assert np.unique(y[held]).size == np.unique(y[train]).size == 2
    assert np.array_equal(np.sort(np.concatenate([held for _, held in folds])), np.arange(len(y)))
    return folds
