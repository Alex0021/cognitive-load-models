from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize


def roc_auc_multiclass(y_test, y_proba, class_names=["low", "medium", "high"]):
    per_class_ovo_auc = {}
    y_test_one_hot = label_binarize(y_test, classes=[0, 1, 2])
    for i, j in combinations(range(len(class_names)), 2):
        mask_i = y_test == i
        mask_j = y_test == j
        idx = mask_i | mask_j
        auc_i = roc_auc_score(
            y_test_one_hot[idx, i], y_proba[idx][:, i], multi_class="ovr"
        )
        auc_j = roc_auc_score(
            y_test_one_hot[idx, j], y_proba[idx][:, j], multi_class="ovr"
        )
        auc_ij = np.mean([auc_i, auc_j])
        per_class_ovo_auc[f"OVO_{class_names[i]}_{class_names[j]}"] = auc_ij
    scores = {
        "OVR_per_class": roc_auc_score(
            y_test, y_proba, multi_class="ovr", average=None
        ),
    }
    scores.update(per_class_ovo_auc)
    return scores
