from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay, auc, roc_curve
from sklearn.preprocessing import label_binarize


def plot_roc_curves_multiclass(y_true, y_predict, class_names, axs=None):
    # Use the 'OVR macro' strategy to compute ROC curves for each class
    if axs is None:
        fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    if axs.shape[0] != 2:
        raise ValueError("axs should have shape (2,)")
    axs[0].set_title("ROC Curves 'OVR' Macro Strategy")
    viz = []
    one_hot_y_test = label_binarize(y_true, classes=list(range(len(class_names))))
    for i, class_name in enumerate(class_names):
        viz.append(
            RocCurveDisplay.from_predictions(
                one_hot_y_test[:, i],  # Binarize labels for the current class
                y_predict[:, i],  # Predicted probabilities for the current class
                name=f"{class_name}",
                ax=axs[0],
                despine=True,
                alpha=0.6,
            )
        )

    # Macro-average AUC
    n_classes = y_predict.shape[1]
    roc_mean_fpr = np.linspace(0, 1, 100)
    roc_curves = []
    for i in range(n_classes):
        fpr = viz[i].fpr
        tpr = viz[i].tpr
        interp_tpr = np.interp(roc_mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        roc_curves.append(interp_tpr)
        mean_tpr = np.mean(roc_curves, axis=0)

    mean_auc = auc(roc_mean_fpr, mean_tpr)
    axs[0].plot(
        roc_mean_fpr,
        mean_tpr,
        color="magenta",
        linestyle="--",
        label=f"Macro-average (AUC = {mean_auc:.3f})",
    )
    axs[0].plot(
        [0, 1], [0, 1], color="gray", linestyle="--", label="Chance (AUC = 0.5)"
    )

    # ROC 'OVO' Mean strategy
    # 1- Enumerate pairs of classes
    class_pairs = list(combinations(range(3), 2))  # [(0,1), (0,2), (1,2)]
    y_test_one_hot = label_binarize(
        y_true, classes=[0, 1, 2]
    )  # One-hot encode the true labels

    axs[1].set_title("ROC Curves 'OVO' Mean Strategy")

    # 2- Compute 'mean' ROC curve for each pair
    ovo_curves = []
    for i, j in class_pairs:
        # Extract samples belonging to the two classes
        mask_i = y_true == i
        mask_j = y_true == j
        idx = mask_i | mask_j
        fpr_a, tpr_a, _ = roc_curve(y_test_one_hot[idx, i], y_predict[idx, i])
        fpr_b, tpr_b, _ = roc_curve(y_test_one_hot[idx, j], y_predict[idx, j])
        # Interpolate both curves to a common set of FPR values
        fpr_ab = np.linspace(0, 1, 100)
        tpr_a_interp = np.interp(fpr_ab, fpr_a, tpr_a)
        tpr_b_interp = np.interp(fpr_ab, fpr_b, tpr_b)
        tpr_ab = np.mean([tpr_a_interp, tpr_b_interp], axis=0)

        ovo_curves.append((fpr_ab, tpr_ab))

    # 3- Plot all 'OVO' curves
    mean_ovo = np.mean([tpr for _, tpr in ovo_curves], axis=0)
    mean_ovo_auc = auc(fpr_ab, mean_ovo)

    for idx, ((i, j), (fpr, tpr)) in enumerate(zip(class_pairs, ovo_curves)):
        axs[1].plot(
            fpr,
            tpr,
            label=f"{class_names[i]} vs {class_names[j]} (AUC = {auc(fpr, tpr):.3f})",
            alpha=0.6,
        )
    axs[1].plot(
        fpr_ab,
        mean_ovo,
        color="magenta",
        linestyle="--",
        label=f"Mean OVO (AUC = {mean_ovo_auc:.3f})",
    )
    axs[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axs[1].set_aspect("equal", adjustable="box")
    axs[1].legend(loc="lower right")
    axs[1].spines["top"].set_visible(False)
    axs[1].spines["right"].set_visible(False)
    axs[0].legend(loc="lower right")


def visualize_feature_importance(feature_weights, feature_names, top_n=10):
    indices = np.argsort(feature_weights)[::-1][:top_n]
    plt.figure(figsize=(10, 6))
    plt.title("Top Feature Importances")
    plt.bar(range(top_n), feature_weights[indices], align="center")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45)
    plt.xlim([-1, top_n])
    plt.tight_layout()
    plt.show()
