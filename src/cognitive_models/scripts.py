import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from pytorch_tabnet.augmentations import ClassificationSMOTE
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import ConfusionMatrixDisplay, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

import cognitive_models.features as cwfeat
import cognitive_models.gaze_utils as cwgaze
import cognitive_models.plotting as cwplot
import cognitive_models.preprocessing as cwpre
import cognitive_models.training as cwtrain


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for training launcher.

    :return: Configured argument parser.
    """
    parser = argparse.ArgumentParser(description="Workload model trainer")
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Folder containing params.yaml",
    )
    parser.add_argument(
        "--features",
        type=str,
        required=True,
        help="Feature set to use. Use 'all' if not sure!",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Whether to use cached features if available (default: False)",
        default=False,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output folder. Defaults to <run-dir>",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["single", "optuna"],
        help="Run mode: single training or optuna search",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
        help="Number of optimization rounds (used in optuna mode)",
    )
    return parser


def resolve_paths(
    run_dir_arg: str, output_dir_arg: str | None = None
) -> tuple[Path, Path]:
    """Resolve and create filesystem paths for a run.

    :param run_dir_arg: Path to run folder containing params file.
    :param output_dir_arg: Optional output path.
    :return: Tuple ``(run_dir, output_dir)``.
    :raises FileNotFoundError: If run folder does not exist.
    """
    run_dir = Path(run_dir_arg).expanduser().resolve()
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    output_dir = (
        Path(output_dir_arg).expanduser().resolve() if output_dir_arg else run_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    return run_dir, output_dir


def load_params_yaml(run_dir: Path) -> dict[str, Any]:
    """Load params from run folder.

    :param run_dir: Run folder expected to contain ``params.yaml``.
    :return: Parsed params dictionary.
    :raises FileNotFoundError: If params file is missing.
    :raises ValueError: If params content is empty or not a mapping.
    """
    params_path = run_dir / "params.yaml"
    if not params_path.exists():
        raise FileNotFoundError(f"Params file not found: {params_path}")

    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    if not isinstance(params, dict):
        raise ValueError("params.yaml must contain a YAML mapping")

    return params


def run_single(
    args: argparse.Namespace,
    params: dict[str, Any],
    output_dir: Path,
    feature_df: pd.DataFrame,
) -> None:
    """Run a single training based on provided params.

    :param args: Parsed CLI arguments.
    :param params: Loaded parameters from YAML.
    :param output_dir: Directory to save outputs.
    :param feature_df: DataFrame with extracted features and labels.
    :return: None
    """
    print("=" * 40)
    print("Running single training")
    print("=" * 40)
    print(f"Output will be saved to: {output_dir}")

    summary_stats = "All parameters: \n" + json.dumps(params, indent=2)

    feature_set = cwfeat.FEATURE_SETS[params["feature_subset"]]
    feature_cols = [
        col
        for col in feature_df.columns
        if any(re.match(pattern, col) for pattern in feature_set)
    ]

    # Splitting the data into training, validation and testing
    indices_to_drop = feature_df[feature_df.isna().any(axis=1)].index
    feature_df = feature_df.drop(index=indices_to_drop).reset_index(drop=True)

    # Z-normalize features per subject (removes inter-subject baseline differences)
    for col in feature_cols:
        feature_df[col] = feature_df.groupby("subject_id")[col].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-10)
        )

    # Use subject_id as groups for leave-subject-out cross-validation
    unique_subjects = feature_df["subject_id"].unique()
    subject_id_mapping = {
        subject_id: idx for idx, subject_id in enumerate(unique_subjects)
    }
    subject_groups = feature_df["subject_id"].map(subject_id_mapping).values
    n_subjects = len(unique_subjects)

    X = feature_df[feature_cols].values
    y = feature_df["labels"].values

    # Prepare training
    model_user_params = params["model"]
    training_params = params["training"]
    init_lr = float(model_user_params["init_lr"])
    min_lr = float(model_user_params["min_lr"])
    custom_lr_scheduler = cwtrain.NestedTabNetOptimizer.ExponentialDecayScheduler(
        lr_initial=init_lr,
        lr_min=min_lr,
        decay_rate=0.995,
    )

    # scheduler_fn = torch.optim.lr_scheduler.LambdaLR
    # scheduler_params = {"lr_lambda": custom_lr_scheduler}
    scheduler_fn = torch.optim.lr_scheduler.ConstantLR
    scheduler_params = {"factor": 1.0}  # No decay
    scheduler = scheduler_fn(
        torch.optim.Adam([torch.zeros(1)], lr=init_lr),
        **scheduler_params,
    )

    fig_all, axs_all = plt.subplots(2, 3, figsize=(15, 10), tight_layout=True)
    # Plot parameters of the model (model + training) 2 cols
    model_params_text = "\n".join(
        f"   {key}: {value}" for key, value in model_user_params.items()
    )
    training_params_text = (
        "\n".join(
            f"   {key}: {value}"
            for key, value in training_params.items()
            if key != "pretrain"
        )
        + f"\nCV groups: subject-level ({n_subjects} subjects)"
        + "\nZ-normalization: per-subject"
    )
    axs_all[0, 0].text(
        0.1,
        0.5,
        f"Model:\n{model_params_text}\n\nTraining:\n{training_params_text}",
        fontsize=12,
        va="center",
    )
    axs_all[0, 0].set_title("Model and Training Parameters")
    axs_all[0, 0].axis("off")
    # Plot the learning rate curve
    lrs = []
    for epoch in range(training_params["epochs"]):
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])

    axs_all[0, 1].plot(lrs)
    axs_all[0, 1].set_xlabel("Epoch")
    axs_all[0, 1].set_ylabel("Learning Rate")
    axs_all[0, 1].set_title(f"LR schedule: {lrs[0]:.1e} -> {lrs[-1]:.1e}")

    model_params = dict(
        n_d=model_user_params["n_d"],
        n_a=model_user_params["n_a"],
        n_steps=model_user_params["n_steps"],
        gamma=model_user_params["gamma"],
        n_independent=model_user_params["n_independent"],
        n_shared=model_user_params["n_shared"],
        cat_idxs=[],
        cat_dims=[],
        cat_emb_dim=1,
        lambda_sparse=float(model_user_params["lambda_sparse"]),
        momentum=training_params["momentum"],
        clip_value=2.0,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=init_lr),
        scheduler_params=scheduler_params,
        scheduler_fn=scheduler_fn,
        mask_type="entmax",
    )

    if training_params["pretrain"]:
        print("--- Starting unsupervised pretraining ---")
        # --- Step 1: Unsupervised pretraining on all available features ---
        unsupervised_model = TabNetPretrainer(**model_params)

        unsupervised_model.fit(
            X,
            eval_set=[X],
            max_epochs=500,
            patience=50,
            batch_size=training_params["batch_size"],
            virtual_batch_size=training_params["virtual_batch_size"],
            pretraining_ratio=0.8,  # fraction of features to mask
        )

    n_cv_splits = min(5, n_subjects)
    cv = StratifiedGroupKFold(n_splits=n_cv_splits, shuffle=True, random_state=42)

    # First pass: collect one fold for distribution plots
    train_idx, test_idx = next(cv.split(X, y, groups=subject_groups))
    y_train_sample = y[train_idx]
    y_test_sample = y[test_idx]

    summary_stats += (
        f"\n\nTrain samples: {len(train_idx)}, Test samples: {len(test_idx)}"
    )
    summary_stats += f"\nFeature dimensions: {X.shape[1]}"

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), tight_layout=True)

    # Plot distribution of classes in train and test sets
    def plot_class_distribution(y_train, y_test, ax):
        train_dist = pd.Series(y_train).value_counts().sort_index()
        test_dist = pd.Series(y_test).value_counts().sort_index()

        dist_df = pd.DataFrame({"train": train_dist, "test": test_dist}).fillna(0)

        dist_df.plot(kind="bar", figsize=(6, 4), colormap="viridis", ax=ax)
        ax.set_title("Class distribution in Train and Test sets (Fold 1)")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    plot_class_distribution(y_train_sample, y_test_sample, ax=axs[0])

    # Show distribution per subject of trials in each set (using first fold)
    feature_df_temp = feature_df.copy()
    feature_df_temp["set"] = "train"
    feature_df_temp.iloc[test_idx, feature_df_temp.columns.get_loc("set")] = "test"

    subject_dist_df = (
        feature_df_temp.groupby(["subject_id", "set"]).size().unstack(fill_value=0)
    )
    subject_dist_df.plot(
        kind="bar", stacked=True, figsize=(12, 6), colormap="cividis", ax=axs[1]
    )
    axs[1].set_title("Distribution of samples in train/test sets per subject (Fold 1)")
    axs[1].set_ylabel("Number of samples")
    axs[1].set_xlabel("Subject ID")
    fig.savefig(output_dir / "class_distribution.png")

    # Cross-validation loop
    fold_results = []
    fold_histories = []
    best_fold_idx = 0
    best_test_acc = 0.0
    best_clf = None
    best_y_pred = None
    best_y_proba = None
    best_y_test = None

    aug = ClassificationSMOTE(p=0.2)

    for fold_idx, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups=subject_groups)
    ):
        print(f"\n{'=' * 40}")
        print(f"Fold {fold_idx + 1}/{n_cv_splits}")
        print(f"{'=' * 40}")

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

        # Supervised model
        clf = TabNetClassifier(**model_params)

        clf.fit(
            X_train=X_train,
            y_train=y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
            eval_name=["train", "test"],
            max_epochs=training_params["epochs"],
            patience=training_params["patience"],
            batch_size=training_params["batch_size"],
            virtual_batch_size=training_params["virtual_batch_size"],
            weights=1,  # Automated class sampling with inverse occurrences
            augmentations=aug if training_params["augment"] else None,
            from_unsupervised=unsupervised_model
            if training_params["pretrain"]
            else None,  # load pretrained weights
        )

        # Save training history
        fold_histories.append(clf.history)

        # Predictions and metrics
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)

        test_acc = (y_pred == y_test).mean()
        auc_scores = roc_auc_score(y_test, y_proba, multi_class="ovr", average=None)
        matthews = matthews_corrcoef(y_test, y_pred)

        fold_results.append(
            {
                "fold": fold_idx + 1,
                "test_accuracy": test_acc,
                "auc_low": auc_scores[0],
                "auc_medium": auc_scores[1],
                "auc_high": auc_scores[2],
                "matthews_coeff": matthews,
            }
        )

        print(f"Test Accuracy: {test_acc:.3f}")
        print(f"AUC per class: {auc_scores}")
        print(f"Matthew's coeff: {matthews:.3f}")

        # Track best fold
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_fold_idx = fold_idx
            best_clf = clf
            best_y_pred = y_pred
            best_y_proba = y_proba
            best_y_test = y_test

    # Save the best model
    real_param_num = sum(
        p.numel() for p in best_clf.network.parameters() if p.requires_grad
    )
    n_params = cwtrain.NestedTabNetOptimizer.get_theoretical_tabnet_num_params(
        model_params, input_dim=X.shape[1]
    )
    summary_stats += f"\n\nTheoretical number of parameters: {n_params / 1000:.2f}K"
    summary_stats += f"\nReal number of parameters: {real_param_num / 1000:.2f}K"
    summary_stats += (
        f"\nRatio train size / num params: {len(X_train) / real_param_num:.2f}"
    )
    # Print fold statistics summary
    fold_stats_df = pd.DataFrame(fold_results)
    summary_stats += (
        f"\n\nCross-Validation Summary:\n{fold_stats_df.to_string(index=False)}"
    )
    summary_stats += (
        f"\n\nBest Fold: {best_fold_idx + 1} with Test Accuracy: {best_test_acc:.3f}"
    )
    model_path = output_dir / "tabnet_model_best"
    cwtrain.NestedTabNetOptimizer._prepare_model_for_saving(best_clf)
    saved_name = best_clf.save_model(model_path)
    print(f"\nBest model saved to {model_path} with name: {saved_name}")

    # Plot confusion matrix and ROC curves using best fold
    ConfusionMatrixDisplay.from_predictions(
        best_y_test,
        best_y_pred,
        display_labels=["low", "medium", "high"],
        normalize="true",
        ax=axs_all[1, 0],
    )
    window_time = params["preprocessing"]["window_size"] / 60
    window_step_time = params["preprocessing"]["window_step"] / 60
    axs_all[1, 0].set_title(
        f"NBACK - {window_time}s window | {window_step_time}s stride\n(Best Fold: {best_fold_idx + 1})"
    )

    # Plot training curves for all folds
    axs_all[0, 2].set_title("Training Curves - All Folds")
    for fold_idx, history in enumerate(fold_histories):
        axs_all[0, 2].plot(
            history["train_accuracy"], label=f"Train Fold {fold_idx + 1}", alpha=0.6
        )
        axs_all[0, 2].plot(
            history["test_accuracy"],
            label=f"Test Fold {fold_idx + 1}",
            alpha=0.6,
            linestyle="--",
        )
    axs_all[0, 2].set_xlabel("Epochs")
    axs_all[0, 2].set_ylabel("Accuracy")
    axs_all[0, 2].legend(fontsize=8, loc="lower right")

    # ROC curves using best fold
    cwplot.plot_roc_curves_multiclass(
        best_y_test,
        best_y_proba,
        class_names=["low", "medium", "high"],
        axs=axs_all[1, 1:3],
    )
    fig_all.savefig(output_dir / "train_results.png")

    print("=" * 40)
    print("Training DONE - Summary of results")
    print("=" * 40)
    print(summary_stats)

    explain_matrix, masks = clf.explain(X_test)

    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": explain_matrix.mean(axis=0)}
    )
    plt.figure()
    importance_df.sort_values("importance", ascending=True).plot.barh(
        x="feature", y="importance", figsize=(8, 6)
    )
    plt.title(
        f"Feature Importances ({window_time}s window | {window_step_time}s stride)"
    )
    plt.tight_layout()
    plt.legend().remove()
    plt.savefig(output_dir / "feature_importances.png")

    # Plot masks for 3 steps
    # Add the feature names to the plot (angle text)
    for step in range(clf.n_steps):
        mask_step = masks[step]  # shape (n_samples, n_features)
        plt.figure(figsize=(12, 8))
        plt.imshow(
            mask_step[:100], aspect="auto", cmap="gray", vmin=0, vmax=1
        )  # Show only the first 100 samples for clarity
        plt.colorbar(label="Mask Value")
        plt.title(f"Mask values for step {step + 1}")
        plt.xlabel("Feature Index")
        plt.ylabel("Sample Index")
        plt.xticks(
            ticks=np.arange(len(feature_cols)) - 0.5, labels=feature_cols, rotation=70
        )
        plt.tight_layout()
        plt.savefig(output_dir / f"mask_step_{step + 1}.png")


def run_optuna(
    args: argparse.Namespace,
    params: dict[str, Any],
    output_dir: Path,
    feature_df: pd.DataFrame,
) -> None:
    """Run Optuna hyperparameter optimization based on provided params.

    :param args: Parsed CLI arguments.
    :param params: Loaded parameters from YAML.
    :param output_dir: Directory to save outputs.
    :param feature_df: DataFrame containing the features.
    :return: None
    """
    print("=" * 40)
    print("Running Optuna hyperparameter optimization")
    print("=" * 40)
    print(f"Output will be saved to: {output_dir}")

    summary_stats = "All parameters: \n" + json.dumps(params, indent=2)

    feature_set = cwfeat.FEATURE_SETS[params["feature_subset"]]
    feature_cols = [
        col
        for col in feature_df.columns
        if any(re.match(pattern, col) for pattern in feature_set)
    ]

    # Splitting the data into training, validation and testing
    indices_to_drop = feature_df[feature_df.isna().any(axis=1)].index
    feature_df = feature_df.drop(index=indices_to_drop).reset_index(drop=True)

    USE_GROUPS = (
        params["preprocessing"]["window_step"] < params["preprocessing"]["window_size"]
    )  # Split by group if overlapping windows
    if USE_GROUPS:
        # subject_id here is a 4 character string, with random letters (no numbers)
        # Create a mapping from subject_id to a unique integer
        subject_id_mapping = {
            subject_id: idx
            for idx, subject_id in enumerate(feature_df["subject_id"].unique())
        }
        feature_df["group_id"] = feature_df.apply(
            lambda row: (
                subject_id_mapping.get(row["subject_id"]) * 12
                + row["task_id"] * 4
                + row["trial_id"]
            ),
            axis=1,
        )

    X = feature_df[feature_cols].values
    y = feature_df["labels"].values

    # Split into train / validation
    def get_cv_split(X, y, cv, groups):
        if groups is not None:
            return cv.split(X, y, groups=groups)
        return cv.split(X, y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    group_ids = None
    if USE_GROUPS:
        # All features are numerical
        group_ids = feature_df["group_id"].values
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    # First pass: collect one fold for distribution plots
    train_idx, test_idx = next(get_cv_split(X, y, cv, groups=group_ids))

    summary_stats += (
        f"\n\nTrain samples: {len(train_idx)}, Test samples: {len(test_idx)}"
    )
    summary_stats += f"\nFeature dimensions: {X.shape[1]}"

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), tight_layout=True)

    # Plot distribution of classes in train and test sets
    def plot_class_distribution(y_train, y_test, ax):
        train_dist = pd.Series(y_train).value_counts().sort_index()
        test_dist = pd.Series(y_test).value_counts().sort_index()

        dist_df = pd.DataFrame({"train": train_dist, "test": test_dist}).fillna(0)

        dist_df.plot(kind="bar", figsize=(6, 4), colormap="viridis", ax=ax)
        ax.set_title("Class distribution in Train and Test sets (Fold 1)")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    plot_class_distribution(y[train_idx], y[test_idx], ax=axs[0])

    # Show distribution per subject of trials in each set (using first fold)
    feature_df_temp = feature_df.copy()
    feature_df_temp["set"] = "train"
    feature_df_temp.iloc[test_idx, feature_df_temp.columns.get_loc("set")] = "test"

    subject_dist_df = (
        feature_df_temp.groupby(["subject_id", "set"]).size().unstack(fill_value=0)
    )
    subject_dist_df.plot(
        kind="bar", stacked=True, figsize=(12, 6), colormap="cividis", ax=axs[1]
    )
    axs[1].set_title("Distribution of samples in train/test sets per subject (Fold 1)")
    axs[1].set_ylabel("Number of samples")
    axs[1].set_xlabel("Subject ID")
    fig.savefig(output_dir / "class_distribution.png")

    outer_params = {
        "n_d": [4, 8],  # Smaller than default - limit complexity
        "n_steps": (2, 4),
        "n_independent": (1, 3),  # Very conservative
        "n_shared": (1, 2, 3),  # Keep it simple
        "gamma": (1.1, 1.5, 0.1),  # Standard range
    }

    inner_params = {
        "lambda_sparse": (1e-3, 1e-1, True),  # Regularization (encourage sparsity)
        "momentum": (0.01, 0.1),  # Conservative momentum
        "batch_size": [128, 256],
        "virtual_batch_size": [32, 64, 128],  # Must be < batch_size
        "learning_rate": (1e-4, 1e-2, True),  # Standard learning rates
        # "scheduler_gamma": (0.95, 0.99),     # Learning rate decay
    }

    optimizer = cwtrain.NestedTabNetOptimizer(
        X[train_idx],
        y[train_idx],
        X[test_idx],
        y[test_idx],
        outer_params,
        inner_params,
        random_state=21,
    )

    outer, inner = optimizer.optimize_nested(args.rounds)


def extract_features_nback(
    params: dict[str, Any], run_dir, use_cached: bool = False
) -> pd.DataFrame:
    """Extract features from NBACK dataset based on provided parameters.

    :param params: Parameters dict containing preprocessing and feature extraction settings.
    :param run_dir: Directory for the current run.
    :param use_cached: Whether to use cached features if available.
    :return: DataFrame with extracted features and labels.
    """
    print("=" * 40)
    print("Extracting features from NBACK dataset...")

    # Now its time to load the data
    NBACK_DATASET_DIR = Path(cwpre.__file__).parents[2] / "datasets" / "NBACK"
    TASKS = [1, 2, 3]
    TRIALS = [1, 2, 3, 4]
    SUBJECT_EXCLUSION = ["ERK0"]

    # Verify cached features
    preprocess_params = params["preprocessing"]
    cache_folder = run_dir / ".cache"
    cache_folder.mkdir(exist_ok=True)  # Create cache folder if it doesn't exist
    cached_param_file = cache_folder / "preprocess_params.json"
    if use_cached and cached_param_file.exists():
        with cached_param_file.open("r", encoding="utf-8") as f:
            cached_params = json.load(f)
        if cached_params == preprocess_params:
            print("Using cached features with matching preprocessing parameters.")
            feature_df = pd.read_csv(cache_folder / "features.csv")
            return feature_df
        else:
            print(
                "Cached preprocessing parameters do not match current parameters. Re-extracting features."
            )

    # First, extract all subjects UID (folder names under NBACK_DATASET_DIR)
    subject_uids = [d.name for d in NBACK_DATASET_DIR.iterdir() if d.is_dir()]
    subject_uids = [
        subject_id for subject_id in subject_uids if subject_id not in SUBJECT_EXCLUSION
    ]
    # subject_uids = [subject_uids[0]]

    # Then, for each subject, load their data
    all_eye_df = cwpre.load_nback_dataset(
        NBACK_DATASET_DIR, subject_uids, TASKS, TRIALS
    )

    all_eye_data_grouped = all_eye_df.groupby(["subject_id", "task_id", "trial_id"])

    # Extract all window features
    try:
        feature_df = cwfeat.extract_sliding_window_features(
            eye_data_grouped=all_eye_data_grouped,
            preprocess_fn=cwpre.preprocess_nback_data,
            gaze_calculation_fn=cwgaze.calculate_fixations_saccades_idt,
            window_size_samples=preprocess_params["window_size"],
            window_step_samples=preprocess_params["window_step"],
            skip_edge_samples=preprocess_params["skip_edge_samples"],
            min_samples_per_window=preprocess_params["min_samples_per_window"],
            verbose=False,
        )
    except KeyError as e:
        raise KeyError(f"Missing required parameter: {e.args[0]}") from e

    feature_df["cl_class"] = feature_df["nback_level"].apply(
        lambda x: "high" if x == 2 else ("low" if x == 0 else "medium")
    )
    feature_df["labels"] = feature_df["nback_level"]

    # Make sure to save everytime in cache
    feature_df.to_csv(cache_folder / "features.csv", index=False)
    with cached_param_file.open("w", encoding="utf-8") as f:
        json.dump(preprocess_params, f, indent=4)

    return feature_df


def main() -> None:
    """Main CLI entrypoint.

    :return: None
    """
    args = build_parser().parse_args()
    run_dir, output_dir = resolve_paths(args.run_dir, args.output_dir)
    params = load_params_yaml(run_dir)

    print("Run directory:", run_dir)
    print("Output directory:", output_dir)
    print("Feature set: ", args.features)
    print("Mode:", args.mode)
    print("Rounds:", args.rounds)
    print("Loaded params keys:", sorted(params.keys()))

    # Prelinminary checks before wasting time with data processing
    # Verify the feature subset exists
    params["feature_subset"] = args.features
    if params["feature_subset"] not in cwfeat.FEATURE_SETS:
        raise ValueError(
            f"Invalid feature subset: {params['feature_subset']}. "
            f"Available subsets: {list(cwfeat.FEATURE_SETS.keys())}"
        )

    # Both modes need the features from windows
    feature_df = extract_features_nback(params, run_dir, args.use_cache)

    if args.mode == "single":
        run_single(args, params, output_dir, feature_df)
    elif args.mode == "optuna":
        run_optuna(args, params, output_dir, feature_df)


if __name__ == "__main__":
    main()
