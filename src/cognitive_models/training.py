from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import optuna
import torch
from optuna.pruners import MedianPruner
from pytorch_tabnet.augmentations import ClassificationSMOTE
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import (
    GroupShuffleSplit,
    ShuffleSplit,
    StratifiedGroupKFold,
    train_test_split,
)


def split_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    test_size: float = 0.2,
    val_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train, validation, and test sets.

    :param X: Feature matrix
    :param y: Target vector
    :param groups: Group labels for GroupKFold. If None, standard train_test_split is used.
    :param test_size: Proportion of data to use for testing
    :param val_size: Proportion of training data to use for validation
    :param random_state: Random seed for reproducibility
    """
    if groups is not None:
        gssplit = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(gssplit.split(X, y, groups=groups))

        # Split training data into train/valid using groups
        train_groups = groups[train_idx]
        ssplit_inner = GroupShuffleSplit(
            n_splits=1, test_size=val_size, random_state=random_state
        )
        inner_train_idx, val_idx = next(
            ssplit_inner.split(X[train_idx], y[train_idx], groups=train_groups)
        )

        X_train, y_train = X[train_idx[inner_train_idx]], y[train_idx[inner_train_idx]]
        X_valid, y_valid = X[train_idx[val_idx]], y[train_idx[val_idx]]
        X_test, y_test = X[test_idx], y[test_idx]
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(X)), test_size=test_size, random_state=random_state
        )
        train_idx, val_idx = train_test_split(
            train_idx, test_size=val_size, random_state=random_state
        )

        X_train, y_train = X[train_idx], y[train_idx]
        X_valid, y_valid = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]

    return X_train, X_valid, X_test, y_train, y_valid, y_test


def get_oof_predictions(results, X, y, subject_ids):
    """Reconstruct out-of-fold predictions from cross_validate results.

    **Only works if GroupKFold was used with subject_ids as groups and no
    random shuffling (except is seed is fixed).
    """
    outer_cv = StratifiedGroupKFold(n_splits=5)
    y_pred = np.empty_like(y)

    for i, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups=subject_ids)):
        estimator = results["estimator"][i].best_estimator_
        y_pred[test_idx] = estimator.predict(X[test_idx])

    return y_pred


class OptunaClassifierOptimizer:
    """Optuna-based hyperparameter optimization for 3-class classifiers.

    :param X: Training feature matrix
    :param y: Training target vector
    :param groups: Optional group labels for GroupKFold
    :param use_groups: Whether to use GroupKFold for cross-validation
    :param n_cv_splits: Number of cross-validation splits
    :param random_state: Random seed for reproducibility
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
        use_groups: bool = False,
        n_cv_splits: int = 5,
        random_state: int = 42,
    ):
        self.X = X
        self.y = y
        self.groups = groups
        self.use_groups = use_groups
        self.n_cv_splits = n_cv_splits
        self.random_state = random_state
        self.best_model = None
        self.best_score = 0

    def _get_cv_splits(self) -> list:
        """Get cross-validation fold indices."""
        if self.use_groups and self.groups is not None:
            cv = StratifiedGroupKFold(
                n_splits=self.n_cv_splits, shuffle=True, random_state=self.random_state
            )
            return list(cv.split(self.X, self.y, groups=self.groups))
        else:
            cv = ShuffleSplit(
                n_splits=self.n_cv_splits, test_size=0.2, random_state=self.random_state
            )
            return list(cv.split(self.X, self.y))

    def _evaluate_with_cv(self, pipeline, metric: str = "balanced_accuracy") -> float:
        """
        Evaluate model using cross-validation on training data.

        :param pipeline: Pipeline containing the model to evaluate
        :param metric: Metric to evaluate ('roc_auc' or 'balanced_accuracy')

        :return: Average cross-validation score
        """
        scores = []
        cv_splits = self._get_cv_splits()

        for train_idx, val_idx in cv_splits:
            X_fold_train, X_fold_val = self.X[train_idx], self.X[val_idx]
            y_fold_train, y_fold_val = self.y[train_idx], self.y[val_idx]

            # Create and fit pipeline
            pipeline.fit(X_fold_train, y_fold_train)

            # Evaluate
            if metric == "roc_auc":
                y_pred_proba = pipeline.predict_proba(X_fold_val)
                score = roc_auc_score(y_fold_val, y_pred_proba, multi_class="ovr")
            else:  # balanced_accuracy
                y_pred = pipeline.predict(X_fold_val)
                score = balanced_accuracy_score(y_fold_val, y_pred)

            scores.append(score)

        if np.mean(scores) > self.best_score:
            self.best_score = np.mean(scores)
            self.best_model = clone(pipeline)

        return np.mean(scores)

    def optimize(
        self,
        objective_fn: Callable,
        n_trials: int = 100,
        direction: str = "maximize",
        show_progress_bar: bool = True,
    ) -> optuna.study.Study:
        """
        Run Optuna optimization.

        :param objective_fn: Objective function to optimize
        :param n_trials: Number of optimization trials
        :param direction: Optimization direction ('maximize' or 'minimize')
        :param show_progress_bar: Whether to show progress bar during optimization

        :return: Optuna study object containing optimization results
        """
        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        pruner = MedianPruner(n_warmup_steps=10)

        study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
        study.optimize(
            objective_fn, n_trials=n_trials, show_progress_bar=show_progress_bar
        )

        return study


def create_xgboost_objective(
    optimizer: OptunaClassifierOptimizer,
    model_class,
) -> Callable:
    """
    Create an objective function for XGBoost optimization.

    :param optimizer: OptunaClassifierOptimizer instance
    :param model_class: XGBoost model class (e.g., xgb.XGBClassifier)
    """

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }

        model = model_class(
            **params, random_state=optimizer.random_state, eval_metric="mlogloss"
        )
        score = optimizer._evaluate_with_cv(model, metric="balanced_accuracy")

        return score

    return objective


def create_lightgbm_objective(
    optimizer: OptunaClassifierOptimizer,
    model_class,
) -> Callable:
    """
    Create an objective function for LightGBM optimization.

    Args:
        optimizer: OptunaClassifierOptimizer instance
        model_class: LightGBM model class (e.g., lgb.LGBMClassifier)

    Returns:
        Objective function for Optuna
    """

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1e-3, 10.0, log=True
            ),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }

        model = model_class(
            **params, random_state=optimizer.random_state, force_row_wise=True
        )
        score = optimizer._evaluate_with_cv(model, metric="balanced_accuracy")

        return score

    return objective


class NestedTabNetOptimizer:
    """Nested Optuna optimization for TabNet with separated architecture and training hyperparameters.

    Outer loop optimizes architecture parameters (requires pretraining).
    Inner loop optimizes training parameters (no pretraining needed).
    """

    class ExponentialDecayScheduler:
        def __init__(self, lr_initial, lr_min, decay_rate):
            self.lr_initial = lr_initial
            self.lr_min = lr_min
            self.decay_rate = decay_rate

        def __call__(self, epoch):
            lr = self.lr_initial * (self.decay_rate**epoch)
            return max(lr, self.lr_min) / self.lr_initial

    @staticmethod
    def _prepare_model_for_saving(model: TabNetClassifier) -> None:
        """Remove non-serializable scheduler state before ``save_model``.

        TabNet persists model parameters to JSON. Custom callables such as
        ``lr_lambda`` are not JSON-serializable and must be removed before saving.

        :param model: Trained TabNet classifier instance.
        :return: None
        """
        model.scheduler_fn = None
        model.scheduler_params = {}

    @classmethod
    def get_theoretical_tabnet_num_params(cls, model_params, input_dim):
        # Calculate the number of parameters in a TabNet model given its parameters
        n_d = model_params["n_d"]
        n_a = model_params["n_a"]
        n_steps = model_params["n_steps"]
        n_independent = model_params["n_independent"]
        n_shared = model_params["n_shared"]
        D = input_dim
        N = n_a + n_d

        # Feature transformers
        P_ft = (
            (n_shared - 1) * (2 * N**2 + 6 * N)
            + (2 * D * N + 6 * N)
            + (n_steps + 1) * n_independent * (2 * N**2 + 6 * N)
        )

        # Attentive transformers
        P_at = n_steps * (D * n_a + 3 * D)

        # Last fully connected layer
        P_out = n_d * 3  # 3 classes in our case

        num_params = P_ft + P_at + P_out

        return num_params

    DEFAULT_OUTER_PARAMS = {
        "n_d": [8, 16, 32],
        "n_steps": (3, 7),
        "n_independent": (1, 3),
        "n_shared": (1, 3),
        "gamma": (1.2, 1.8, 0.1),
    }

    DEFAULT_INNER_PARAMS = {
        "lambda_sparse": (1e-5, 1e-2, True),
        "momentum": (0.01, 0.5),
        "batch_size": [128, 256, 512],
        "virtual_batch_size": [32, 64, 128],
        "scheduler_gamma": (0.95, 0.99),
    }

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_valid: np.ndarray,
        y_valid: np.ndarray,
        outer_params: Dict | None = None,
        inner_params: Dict | None = None,
        models_dir: Path | None = None,
        random_state: int = 42,
    ):
        """
        Initialize NestedTabNetOptimizer.

        :param X_train: Training feature matrix
        :param y_train: Training target vector
        :param X_valid: Validation feature matrix
        :param y_valid: Validation target vector
        :param X_test: Test feature matrix
        :param y_test: Test target vector
        :param outer_params: Dict of outer loop parameters. Keys map to parameter names.
            - Categorical: {"param": [value1, value2, ...]}
            - Integer: {"param": (min, max)}
            - Float: {"param": (min, max)} or {"param": (min, max, log=True)}
            - Float with step: {"param": (min, max, step)}
        :param inner_params: Dict of inner loop parameters (same format as outer_params)
        :param models_dir: Directory to save best models. Defaults to project root/models
        :param random_state: Random seed for reproducibility
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_valid = X_valid
        self.y_valid = y_valid
        self.random_state = random_state

        self.outer_params = outer_params or self.DEFAULT_OUTER_PARAMS
        self.inner_params = inner_params or self.DEFAULT_INNER_PARAMS

        if models_dir is None:
            models_dir = Path(__file__).parents[2] / "models"
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.best_pretrained_model = None
        self.best_trained_model = None
        self.best_trained_model_params = None
        self.best_validation_accuracy = -np.inf

        self.outer_study = None
        self.inner_studies = {}

    @staticmethod
    def _suggest_param(trial, param_name: str, param_config) -> any:
        """
        Helper to suggest parameter based on config format.

        :param trial: Optuna trial object
        :param param_name: Name of parameter
        :param param_config: Parameter configuration (list, tuple, or dict format)
        :return: Suggested parameter value
        """
        if isinstance(param_config, list):
            return trial.suggest_categorical(param_name, param_config)
        elif isinstance(param_config, tuple):
            if len(param_config) == 2:
                min_val, max_val = param_config
                if isinstance(min_val, int):
                    return trial.suggest_int(param_name, min_val, max_val)
                else:
                    return trial.suggest_float(param_name, min_val, max_val)
            elif len(param_config) == 3:
                if param_config[2] is True:
                    return trial.suggest_float(
                        param_name, param_config[0], param_config[1], log=True
                    )
                elif isinstance(param_config[2], float):
                    return trial.suggest_float(
                        param_name,
                        param_config[0],
                        param_config[1],
                        step=param_config[2],
                    )
                elif isinstance(param_config[2], int):
                    return trial.suggest_int(
                        param_name, param_config[0], param_config[1]
                    )
        raise ValueError(f"Invalid parameter config for {param_name}: {param_config}")

    def objective_outer(self, trial: optuna.Trial):
        """
        Optimize architecture parameters (requires pretraining).

        :param trial: Optuna trial object
        :return: Best validation accuracy from inner loop
        """
        outer_trial_params = {}
        for param_name, param_config in self.outer_params.items():
            outer_trial_params[param_name] = self._suggest_param(
                trial, param_name, param_config
            )

        arch_key = "_".join([f"{k}={v}" for k, v in outer_trial_params.items()])
        print(f"\n{'=' * 60}\nOUTER LOOP - Architecture: {arch_key}\n{'=' * 60}\n")

        custom_lr_scheduler = self.ExponentialDecayScheduler(
            lr_initial=1e-2, lr_min=1e-4, decay_rate=0.99
        )

        model_params = dict(
            n_d=outer_trial_params.get("n_d", 8),
            n_a=outer_trial_params.get("n_d", 8),
            n_steps=outer_trial_params.get("n_steps", 3),
            n_independent=outer_trial_params.get("n_independent", 1),
            n_shared=outer_trial_params.get("n_shared", 1),
            gamma=outer_trial_params.get("gamma", 1.5),
            cat_idxs=[],
            cat_dims=[],
            cat_emb_dim=1,
            lambda_sparse=1e-2,
            momentum=0.02,
            clip_value=2.0,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=5e-3),
            scheduler_params={"factor": 1.0},
            scheduler_fn=torch.optim.lr_scheduler.ConstantLR,
            mask_type="entmax",
        )

        print("Starting unsupervised pretraining...")
        unsupervised_model = TabNetPretrainer(
            **model_params,
            # scheduler_params={"lr_lambda": custom_lr_scheduler},
        )
        X_pretrain = np.concatenate([self.X_train, self.X_valid], axis=0)

        unsupervised_model.fit(
            X_pretrain,
            eval_set=[self.X_train, self.X_valid],
            max_epochs=500,
            patience=50,
            batch_size=128,
            virtual_batch_size=64,
            pretraining_ratio=0.8,
        )
        print("✓ Pretraining complete\n")

        def objective_inner(inner_trial: optuna.Trial):
            inner_trial_params = {}
            for param_name, param_config in self.inner_params.items():
                inner_trial_params[param_name] = self._suggest_param(
                    inner_trial, param_name, param_config
                )

            model_params_inner = model_params.copy()
            model_params_inner.update(
                {
                    "lambda_sparse": inner_trial_params.get("lambda_sparse", 1e-2),
                    "momentum": inner_trial_params.get("momentum", 0.02),
                    "optimizer_params": {
                        "lr": inner_trial_params.get("learning_rate", 2e-3)
                    },
                }
            )

            clf = TabNetClassifier(
                **model_params_inner,
                # scheduler_params={"lr_lambda": custom_lr_scheduler},
            )
            aug = ClassificationSMOTE(p=0.2)

            clf.fit(
                X_train=self.X_train,
                y_train=self.y_train,
                eval_set=[(self.X_train, self.y_train), (self.X_valid, self.y_valid)],
                eval_name=["train", "valid"],
                max_epochs=1000,
                patience=-1,
                batch_size=inner_trial_params.get("batch_size", 128),
                virtual_batch_size=inner_trial_params.get("virtual_batch_size", 64),
                weights=1,
                augmentations=aug,
                from_unsupervised=unsupervised_model,
            )

            y_pred_valid = clf.predict(self.X_valid)
            valid_acc = (y_pred_valid == self.y_valid).mean()

            if valid_acc > self.best_validation_accuracy:
                self.best_validation_accuracy = valid_acc
                self.best_trained_model = clf
                self.best_trained_model_params = {
                    "outer_params": outer_trial_params.copy(),
                    "inner_params": inner_trial_params.copy(),
                }

                model_filename = self.models_dir / "best_tabnet_model.pkl"
                self._prepare_model_for_saving(clf)
                clf.save_model(str(model_filename))
                print(
                    f"✓ New best model saved (accuracy: {valid_acc:.4f}) to {model_filename}"
                )

            return valid_acc

        if arch_key not in self.inner_studies:
            self.inner_studies[arch_key] = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=self.random_state),
            )

        inner_study = self.inner_studies[arch_key]
        inner_study.optimize(
            objective_inner,
            n_trials=15,
            show_progress_bar=True,
        )

        best_inner_acc = inner_study.best_value
        print(
            f"\n✓ Inner optimization complete - Best validation accuracy: {best_inner_acc:.4f}\n"
        )

        self.best_pretrained_model = unsupervised_model

        return best_inner_acc

    def optimize_nested(
        self, n_outer_trials: int = 10
    ) -> Tuple[optuna.study.Study, Dict]:
        """
        Run nested optimization.

        :param n_outer_trials: Number of outer loop trials (architecture search)
        :return: Tuple of (outer_study, inner_studies dict)
        """
        self.outer_study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )

        self.outer_study.optimize(
            self.objective_outer,
            n_trials=n_outer_trials,
            show_progress_bar=True,
        )

        print("\n" + "=" * 60)
        print("OPTIMIZATION COMPLETE")
        print("=" * 60)
        print("\nBest outer parameters (architecture):")
        print(self.outer_study.best_params)
        print(f"Best overall validation accuracy: {self.outer_study.best_value:.4f}\n")

        return self.outer_study, self.inner_studies

    def get_best_params(self) -> Tuple[Dict, Dict]:
        """
        Extract best parameters from nested optimization.

        :return: Tuple of (best_outer_params, best_inner_params)
        """
        best_outer_params = self.outer_study.best_params

        best_arch_key = list(self.inner_studies.keys())[
            list([s.best_value for s in self.inner_studies.values()]).index(
                max([s.best_value for s in self.inner_studies.values()])
            )
        ]
        best_inner_params = self.inner_studies[best_arch_key].best_params

        return best_outer_params, best_inner_params

    def get_best_model(self) -> Tuple[TabNetClassifier, Dict]:
        """
        Get the best trained model along with its parameters.

        :return: Tuple of (best_trained_model, model_params_dict)
        :raises ValueError: If no model has been trained yet
        """
        if self.best_trained_model is None:
            raise ValueError("No trained model available. Run optimize_nested() first.")
        return self.best_trained_model, self.best_trained_model_params

    def get_best_pretrained_model(self) -> Tuple[TabNetPretrainer, float]:
        """
        Get the best pretrained model.

        :return: Tuple of (best_pretrained_model, best_validation_accuracy)
        :raises ValueError: If no pretrained model is available
        """
        if self.best_pretrained_model is None:
            raise ValueError(
                "No pretrained model available. Run optimize_nested() first."
            )
        return self.best_pretrained_model, self.best_validation_accuracy

    def get_best_summary(self) -> Dict:
        """
        Get a comprehensive summary of the best models and their parameters.

        :return: Dictionary containing best model info and parameters
        :raises ValueError: If no model has been trained yet
        """
        if self.best_trained_model is None:
            raise ValueError("No trained model available. Run optimize_nested() first.")

        return {
            "best_validation_accuracy": float(self.best_validation_accuracy),
            "outer_params": self.best_trained_model_params["outer_params"],
            "inner_params": self.best_trained_model_params["inner_params"],
            "best_trained_model": self.best_trained_model,
            "best_pretrained_model": self.best_pretrained_model,
        }

    def save_best_model(
        self, model_path: Path, pretrained_path: Path | None = None
    ) -> None:
        """
        Save the best trained model (and optionally the best pretrained model).

        :param model_path: Path to save the best trained TabNet model
        :param pretrained_path: Optional path to save the best pretrained model
        :raises ValueError: If no trained model is available
        """
        if self.best_trained_model is None:
            raise ValueError("No trained model available. Run optimize_nested() first.")

        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self._prepare_model_for_saving(self.best_trained_model)
        self.best_trained_model.save_model(str(model_path))
        print(f"✓ Best trained model saved to {model_path}")

        if pretrained_path is not None:
            pretrained_path = Path(pretrained_path)
            pretrained_path.parent.mkdir(parents=True, exist_ok=True)
            self.best_pretrained_model.save_model(str(pretrained_path))
            print(f"✓ Best pretrained model saved to {pretrained_path}")


def prepare_training_data(
    features_df,
    feature_cols: list,
    dataset: str = "colet",
    use_groups: bool = False,
    n_cv_splits: int = 5,
    verbose: bool = False,
) -> dict:
    """Prepare training data for model optimization.

    Prepares feature matrices, labels, and optimizer objects for training.
    Supports COLET and NBack datasets.

    :param features_df: DataFrame with features (requires 'subject_id', 'task_id',
                        and appropriate label column based on dataset type).
    :param feature_cols: List of feature column names to use for training.
    :param dataset: Dataset type ('colet' or 'nback'). Default: 'colet'.
                    - 'colet': expects 'labels' column, groups by subject_id*4 + task_id
                    - 'nback': expects 'nback_level' column, groups by subject_id*12 + task_id*4 + trial_id
    :param use_groups: Whether to use group-based cross-validation. Default: False.
    :param n_cv_splits: Number of cross-validation splits. Default: 5.
    :returns: Dictionary containing:
             - 'X_train': Training feature matrix
             - 'X_test': Test feature matrix
             - 'y_train': Training labels
             - 'y_test': Test labels
             - 'optimizer': OptunaClassifierOptimizer instance
             - 'group_ids_train': Group IDs for training set (or None)
    """
    indices_to_drop = features_df[features_df.isna().any(axis=1)].index
    df_features = features_df.drop(index=indices_to_drop).reset_index(drop=True)

    # Prepare dataset-specific logic
    if dataset == "colet":
        df_features["group_id"] = df_features.apply(
            lambda row: row["subject_id"] * 4 + row["task_id"], axis=1
        )
        X = df_features[feature_cols].values
        y = df_features["labels"].values
    elif dataset == "nback":
        subject_id_mapping = {
            subject_id: idx
            for idx, subject_id in enumerate(df_features["subject_id"].unique())
        }
        df_features["group_id"] = df_features.apply(
            lambda row: (
                subject_id_mapping.get(row["subject_id"]) * 12
                + row["task_id"] * 4
                + row["trial_id"]
            ),
            axis=1,
        )
        X = df_features[feature_cols].values
        y = df_features["nback_level"].values
    else:
        raise ValueError(f"Unknown dataset value: {dataset}")

    # Split data
    if use_groups:
        train_idx, test_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
                X, y, groups=df_features["group_id"].values
            )
        )
        group_ids_train = df_features.iloc[train_idx]["group_id"].values
    else:
        train_idx, test_idx = train_test_split(
            range(len(X)), test_size=0.2, random_state=42
        )
        group_ids_train = None

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Create optimizer
    optimizer = OptunaClassifierOptimizer(
        X_train,
        y_train,
        groups=group_ids_train,
        n_cv_splits=n_cv_splits,
        use_groups=use_groups,
    )

    # Print summary
    if verbose:
        print(f"Feature matrix shape: {X.shape}, Labels shape: {y.shape}")
        print("Training features: ")
        for i, col in enumerate(feature_cols):
            print(f"  {i + 1}. {col}")
        print(f"\nTrain set samples: {len(X_train) * 0.75:.0f}")
        print(f"Validation set samples: {len(X_train) * 0.25:.0f}")
        print(f"Test set samples: {len(X_test)}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "optimizer": optimizer,
        "group_ids_train": group_ids_train,
    }


class TabnetTrainingVisualizer:
    """Class to visualize real-time loss and accuracy during TabNet training."""

    def __init__(self, lr_scheduler):
        self.train_losses = []
        self.valid_losses = []
        self.train_accuracies = []
        self.lr_scheduler = lr_scheduler
