"""Preserved feature ordering, category preparation and grouped splitting."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

# Seed 42 3ashan reproducibility: nafs el data wel settings yedo nafs el split.
# Law ghayarnah momken el folds tetghayar. 42 mesh ra2m a7san men 8eiro.
SEED = 42

def prepare(frame, features):
    # frame: el booking data. features: asamy el columns elly e5tarnaha.
    # Ben7afez 3ala tarteeb el features w .copy() 3ashan el data el asleya matet8ayarsh.
    result = frame[features].copy()
    for name in ('Agent', 'Company'):
        # Dol IDs, mesh numerical measurements. Agent 200 mesh do3f Agent 100.
        # 3ashan keda ben3amelhom ka categorical features.
        if name in result:
            # String: ne7awel el IDs le text. Missing: category lel missing values.
            # Object: 3ashan el categorical preprocessing yeta3amel ma3aha.
            # Da mesh One-Hot Encoding; el encoding byet3amal ba3den fel pipeline.
            result[name] = result[name].astype('string').fillna('Missing').astype(object)
    return result


def split(X, y, groups, count):
    # X: features, y: target IsCanceled (0/1), groups: group ID lel kol booking.
    # count: 3adad el folds (5 fel experiment beta3na).
    # Stratified: bey7awel ye7afez 3ala nesbet el canceled/not canceled.
    # Group: yemna3 nafs el group yeb2a fel train wel held-out fe nafs el fold.
    # KFold: kol mara fold lel evaluation wel ba2y lel training.
    # shuffle=True: randomized group ordering; SEED: reproducibility.
    # split() beyreturn row positions, w list() 3ashan ne3eed est5dam el folds.
    folds = list(StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=SEED)
                 .split(X, y, groups))

    for train, held in folds:
        # train: training indices. held: held-out evaluation indices.
        # isdisjoint: mafish group common ben el train wel held-out.
        # assert law False beyraise error. Da check 3ala group leakage.
        assert set(groups[train]).isdisjoint(groups[held])

        # unique().size: 3adad el distinct classes.
        # Lazem 2 classes fe train w held-out 3ashan binary classification
        # w metrics zay ROC-AUC. Mesh check en el proportions equal.
        assert np.unique(y[held]).size == np.unique(y[train]).size == 2

    # Bengama3 kol held-out indices, neratebhom w ne2arenhom b 0 ... len(y)-1.
    # Da beydamman en kol row et2ayemet marra wa7da exactly ka held-out.
    # _: train indices mesh me7tageenha fel check da.
    assert np.array_equal(np.sort(np.concatenate([held for _, held in folds])), np.arange(len(y)))
    return folds
