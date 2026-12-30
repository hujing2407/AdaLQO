"""
Binary classification (0/1) with:
- Train/validation/test split
- StandardScaler
- SMOTE on training data only
- PyTorch MLP
- Ray Tune + ASHA hyperparameter search
- Validation threshold tuning
- Final retraining on train+validation
- Final test evaluation
- Saving model/scaler/config/metrics

Install:
    pip install numpy pandas scikit-learn imbalanced-learn torch "ray[tune]"

Run:
    python regret_mlp.py

Before running:
    1) Set DATA_PATH
    2) Set TARGET_COL
    3) If needed, edit feature preprocessing in load_data()
"""

import json
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. USER SETTINGS
# ============================================================

RANDOM_SEED = 42

TEST_SIZE = 0.20
VAL_SIZE_WITHIN_TRAIN_VAL = 0.20

NUM_SAMPLES = 30
MAX_EPOCHS = 100

# Ray resource allocation per trial
CPU_PER_TRIAL = 10
GPU_PER_TRIAL = 1 if torch.cuda.is_available() else 0

# Main tuning metric.
# PR-AUC is often a good choice when class 1 is rare.
TUNE_METRIC = "val_pr_auc"
TUNE_MODE = "max"

OUTPUT_DIR = Path("results/tpcds/mlp_binary_ray_smote")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. DATA
# ============================================================
def generate_targets(df, threshold=1.1, psql_default=False):

    feature_columns = ["mmd_score", "ks_stat", "ks_log_pvalue", "ws_score",
                       "mmd","energy_distance","wasserstein","ks","js_divergence","js_distance","kl_x_to_y","kl_y_to_x","symmetric_kl"]
    # dataset["ks_log_pvalue"] = -np.log10(dataset["ks_pvalue"].clip(lower=1e-300))
    # dataset["reg_log"] = np.log10(dataset["regret"].clip(lower=1e-300))
    if psql_default:
        df["target"] = np.where((df["bao_latency"] > df["default_latency"]), 1, 0)
    else:
        df["target"] = np.where((df["reg_log"] > threshold), 1, 0)

    X = df[feature_columns]
    y = df["target"]
    return X, y, feature_columns



def split_data(X, y):
    """
    Split before scaling and SMOTE.

    SMOTE is NEVER applied to validation or test data.
    """
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VAL_SIZE_WITHIN_TRAIN_VAL,
        random_state=RANDOM_SEED,
        stratify=y_train_val,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def print_class_distribution(name, y):
    classes, counts = np.unique(y, return_counts=True)
    distribution = dict(zip(classes.tolist(), counts.tolist()))
    print(f"{name}: {distribution}")


# ============================================================
# 4. PYTORCH DATASET
# ============================================================

def make_loader(X, y, batch_size, shuffle=False):
    """
    Robust conversion for NumPy / pandas objects.

    np.array(..., copy=True) also avoids PyTorch's warning about
    non-writable NumPy arrays passed from Ray workers.
    """

    # X: DataFrame / ndarray -> writable float32 ndarray
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()

    X = np.array(
        X,
        dtype=np.float32,
        copy=True,
    )

    # y: Series / DataFrame / ndarray -> writable 1-D float32 ndarray
    if isinstance(y, pd.Series):
        y = y.to_numpy()

    elif isinstance(y, pd.DataFrame):
        y = y.to_numpy()

    y = np.array(
        y,
        dtype=np.float32,
        copy=True,
    ).reshape(-1)

    # Safety checks
    if X.ndim != 2:
        raise ValueError(
            f"X must be 2-D, but got shape={X.shape}"
        )

    if y.ndim != 1:
        raise ValueError(
            f"y must be 1-D, but got shape={y.shape}"
        )

    if len(X) != len(y):
        raise ValueError(
            f"X/y length mismatch: "
            f"len(X)={len(X)}, len(y)={len(y)}"
        )

    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)

    dataset = TensorDataset(
        X_tensor,
        y_tensor,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# 5. MLP
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64), dropout=0.2):
        super().__init__()

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.BatchNorm1d(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim

        # One raw logit for binary classification.
        # Do NOT add sigmoid here because BCEWithLogitsLoss includes it.
        layers.append(nn.Linear(previous_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(1)


def get_hidden_dims(config):
    if config["n_layers"] == 1:
        return (config["hidden1"],)

    if config["n_layers"] == 2:
        return (
            config["hidden1"],
            config["hidden2"],
        )

    return (
        config["hidden1"],
        config["hidden2"],
        config["hidden3"],
    )


# ============================================================
# 6. PREDICTION / METRICS
# ============================================================

def predict_probabilities(model, loader, device):
    model.eval()

    probabilities = []
    labels = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)

            logits = model(xb)
            probs = torch.sigmoid(logits)

            probabilities.append(probs.cpu().numpy())
            labels.append(yb.numpy())

    probabilities = np.concatenate(probabilities)
    labels = np.concatenate(labels).astype(int)

    return labels, probabilities


def calculate_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
    }

    return metrics, predictions


def evaluate_model(model, loader, device, threshold=0.5):
    y_true, probabilities = predict_probabilities(
        model,
        loader,
        device,
    )

    metrics, predictions = calculate_metrics(
        y_true,
        probabilities,
        threshold=threshold,
    )

    return metrics, y_true, probabilities, predictions


# ============================================================
# 7. VALIDATION THRESHOLD SEARCH
# ============================================================

def find_best_threshold(
    y_true,
    probabilities,
    threshold_min=0.05,
    threshold_max=0.95,
    threshold_step=0.01,
):
    """
    Select threshold by maximum validation F1.

    If your application needs high recall, replace this logic with
    a business constraint such as:
        recall >= 0.90, then maximize precision.
    """
    thresholds = np.arange(
        threshold_min,
        threshold_max + 1e-12,
        threshold_step,
    )

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


# ============================================================
# 8. ONE EPOCH
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = criterion(logits, yb)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)

    return running_loss / len(loader.dataset)


# ============================================================
# 9. RAY TUNE TRAINABLE
# ============================================================

def ray_trainable(
    config,
    X_train,
    y_train,
    X_val,
    y_val,
):
    set_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # SMOTE only on training data.
    smote = SMOTE(
        sampling_strategy=config["smote_ratio"],
        random_state=RANDOM_SEED,
        k_neighbors=config["smote_k_neighbors"],
    )

    X_train_resampled, y_train_resampled = (
        smote.fit_resample(X_train, y_train)
    )

    train_loader = make_loader(
        X_train_resampled,
        y_train_resampled,
        batch_size=config["batch_size"],
        shuffle=True,
    )

    val_loader = make_loader(
        X_val,
        y_val,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    model = MLP(
        input_dim=X_train.shape[1],
        hidden_dims=get_hidden_dims(config),
        dropout=config["dropout"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    for epoch in range(config["epochs"]):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_metrics, _, _, _ = evaluate_model(
            model,
            val_loader,
            device,
            threshold=0.5,
        )

        # Current Ray Tune API.
        tune.report(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_pr_auc": val_metrics["pr_auc"],
            }
        )


# ============================================================
# 10. RAY SEARCH
# ============================================================

def run_ray_tune(
    X_train_scaled,
    y_train,
    X_val_scaled,
    y_val,
):
    search_space = {
        "n_layers": tune.choice([1, 2, 3]),

        "hidden1": tune.choice(
            [64, 128, 256, 512]
        ),
        "hidden2": tune.choice(
            [32, 64, 128, 256]
        ),
        "hidden3": tune.choice(
            [16, 32, 64, 128]
        ),

        "dropout": tune.uniform(0.0, 0.5),

        "lr": tune.loguniform(
            1e-5,
            3e-3,
        ),

        "weight_decay": tune.loguniform(
            1e-6,
            1e-2,
        ),

        "batch_size": tune.choice(
            [32, 64, 128, 256]
        ),

        # Minority / majority ratio after SMOTE.
        "smote_ratio": tune.choice(
            [0.3, 0.5, 0.75, 1.0]
        ),

        "smote_k_neighbors": tune.choice(
            [3, 5, 7]
        ),

        "epochs": MAX_EPOCHS,
    }

    scheduler = ASHAScheduler(
        # metric=TUNE_METRIC,
        # mode=TUNE_MODE,
        max_t=MAX_EPOCHS,
        grace_period=10,
        reduction_factor=2,
    )

    trainable = tune.with_parameters(
        ray_trainable,
        X_train=X_train_scaled,
        y_train=y_train,
        X_val=X_val_scaled,
        y_val=y_val,
    )

    trainable = tune.with_resources(
        trainable,
        resources={
            "cpu": CPU_PER_TRIAL,
            "gpu": GPU_PER_TRIAL,
        },
    )

    tuner = tune.Tuner(
        trainable,
        param_space=search_space,
        tune_config=tune.TuneConfig(
            metric=TUNE_METRIC,
            mode=TUNE_MODE,
            scheduler=scheduler,
            num_samples=NUM_SAMPLES,
            # --------------------------------------------------
            # Windows 必加：
            # 不要让 Ray 把所有超参数拼进文件夹名称
            # --------------------------------------------------
            trial_name_creator=lambda trial: (
                f"trial_{trial.trial_id}"
            ),

            trial_dirname_creator=lambda trial: (
                f"trial_{trial.trial_id}"
            ),
        ),
        run_config=tune.RunConfig(
            name="mlp_binary_smote_tuning",
            storage_path=r"C:\ray_results",
        ),
    )

    results = tuner.fit()

    best_result = results.get_best_result(
        metric=TUNE_METRIC,
        mode=TUNE_MODE,
    )

    return results, best_result


# ============================================================
# 11. TRAIN A MODEL WITH A FIXED CONFIG
# ============================================================

def fit_fixed_model(
    config,
    X_train,
    y_train,
    X_eval,
    y_eval,
    epochs,
):
    """
    Used after tuning so that we can:
      1) train on training set,
      2) get validation probabilities,
      3) select the classification threshold.
    """
    set_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    smote = SMOTE(
        sampling_strategy=config["smote_ratio"],
        random_state=RANDOM_SEED,
        k_neighbors=config["smote_k_neighbors"],
    )

    X_resampled, y_resampled = smote.fit_resample(
        X_train,
        y_train,
    )

    train_loader = make_loader(
        X_resampled,
        y_resampled,
        batch_size=config["batch_size"],
        shuffle=True,
    )

    eval_loader = make_loader(
        X_eval,
        y_eval,
        batch_size=config["batch_size"],
        shuffle=False,
    )

    model = MLP(
        input_dim=X_train.shape[1],
        hidden_dims=get_hidden_dims(config),
        dropout=config["dropout"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    for epoch in range(epochs):
        loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch + 1 == epochs
        ):
            print(
                f"Epoch {epoch + 1:03d}/{epochs} "
                f"| loss={loss:.6f}"
            )

    eval_metrics, y_true, probs, preds = evaluate_model(
        model,
        eval_loader,
        device,
        threshold=0.5,
    )

    return (
        model,
        eval_metrics,
        y_true,
        probs,
        preds,
    )


# ============================================================
# 12. FINAL RETRAIN ON TRAIN + VALIDATION
# ============================================================

def train_final_model(
    best_config,
    X_final_train_scaled,
    y_final_train,
    input_dim,
    epochs,
):
    set_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    final_smote = SMOTE(
        sampling_strategy=best_config["smote_ratio"],
        random_state=RANDOM_SEED,
        k_neighbors=best_config["smote_k_neighbors"],
    )

    X_resampled, y_resampled = final_smote.fit_resample(
        X_final_train_scaled,
        y_final_train,
    )

    print_class_distribution(
        "Final train after SMOTE",
        y_resampled,
    )

    loader = make_loader(
        X_resampled,
        y_resampled,
        batch_size=best_config["batch_size"],
        shuffle=True,
    )

    model = MLP(
        input_dim=input_dim,
        hidden_dims=get_hidden_dims(best_config),
        dropout=best_config["dropout"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=best_config["lr"],
        weight_decay=best_config["weight_decay"],
    )

    for epoch in range(epochs):
        loss = train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            device,
        )

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch + 1 == epochs
        ):
            print(
                f"Final epoch {epoch + 1:03d}/{epochs} "
                f"| loss={loss:.6f}"
            )

    return model, device


# ============================================================
# 13. SAVE OUTPUTS
# ============================================================

def save_outputs(
    model,
    scaler,
    feature_names,
    best_config,
    best_threshold,
    test_metrics,
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": len(feature_names),
            "hidden_dims": get_hidden_dims(best_config),
            "dropout": best_config["dropout"],
            "threshold": best_threshold,
            "feature_names": feature_names,
        },
        OUTPUT_DIR / "final_model.pt",
    )

    joblib.dump(
        scaler,
        OUTPUT_DIR / "scaler.joblib",
    )

    with open(
        OUTPUT_DIR / "best_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            best_config,
            f,
            indent=2,
        )

    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                **{
                    k: float(v)
                    for k, v in test_metrics.items()
                },
                "threshold": float(best_threshold),
            },
            f,
            indent=2,
        )


# ============================================================
# 14. MAIN
# ============================================================

def main():
    set_seed(RANDOM_SEED)
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ray.init(
        _temp_dir=r"C:\ray_tmp",
        ignore_reinit_error=True,
    )

    print("=" * 70)
    print("1. Loading data")
    print("=" * 70)

    df = pd.read_pickle("dataset/tpc-ds/precessed_regret_queries_100_add9scores_scaled.pkl")

    X, y, feature_names = generate_targets(df, threshold=1.1)

    print(f"X shape: {X.shape}")
    print(f"Number of features: {len(feature_names)}")
    print_class_distribution("Full dataset", y)

    print("\n" + "=" * 70)
    print("2. Train / validation / test split")
    print("=" * 70)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_data(X, y)

    print_class_distribution("Train", y_train)
    print_class_distribution("Validation", y_val)
    print_class_distribution("Test", y_test)

    # --------------------------------------------------------
    # Scaling for hyperparameter search
    # Fit only on training set.
    # --------------------------------------------------------
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    ).astype(np.float32)

    X_val_scaled = scaler.transform(
        X_val
    ).astype(np.float32)

    print("\n" + "=" * 70)
    print("3. Ray Tune hyperparameter search")
    print("=" * 70)

    results, best_result = run_ray_tune(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
    )

    best_config = dict(best_result.config)

    print("\nBest config:")
    print(
        json.dumps(
            best_config,
            indent=2,
        )
    )

    print(
        f"\nBest {TUNE_METRIC}: "
        f"{best_result.metrics[TUNE_METRIC]:.6f}"
    )

    # Use the epoch at which the best Ray result was reported.
    # ASHA may stop some trials early.
    best_epochs = int(
        best_result.metrics.get(
            "epoch",
            best_config["epochs"],
        )
    )

    best_epochs = max(best_epochs, 1)

    print(f"Best training epoch: {best_epochs}")

    # Save Ray results table.
    result_df = results.get_dataframe(
        filter_metric=TUNE_METRIC,
        filter_mode=TUNE_MODE,
    )

    result_df.to_csv(
        OUTPUT_DIR / "ray_tune_results.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("4. Refit best model on TRAIN and tune threshold on VALIDATION")
    print("=" * 70)

    (
        threshold_model,
        val_metrics_at_05,
        y_val_true,
        val_probs,
        _,
    ) = fit_fixed_model(
        best_config,
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        epochs=best_epochs,
    )

    print("\nValidation metrics at threshold=0.5:")
    for key, value in val_metrics_at_05.items():
        print(f"{key:10s}: {value:.6f}")

    best_threshold, best_val_f1 = find_best_threshold(
        y_val_true,
        val_probs,
    )

    print(
        f"\nSelected threshold from validation: "
        f"{best_threshold:.2f}"
    )
    print(
        f"Validation F1 at selected threshold: "
        f"{best_val_f1:.6f}"
    )

    val_metrics_tuned, _ = calculate_metrics(
        y_val_true,
        val_probs,
        threshold=best_threshold,
    )

    print("\nValidation metrics at tuned threshold:")
    for key, value in val_metrics_tuned.items():
        print(f"{key:10s}: {value:.6f}")

    # --------------------------------------------------------
    # Final training:
    # Combine TRAIN + VALIDATION.
    # Refit scaler on the combined development set.
    # Test set remains untouched.
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("5. Final retraining on TRAIN + VALIDATION")
    print("=" * 70)

    X_final_train = np.vstack(
        [X_train, X_val]
    )

    y_final_train = np.concatenate(
        [y_train, y_val]
    )

    final_scaler = StandardScaler()

    X_final_train_scaled = final_scaler.fit_transform(
        X_final_train
    ).astype(np.float32)

    X_test_scaled = final_scaler.transform(
        X_test
    ).astype(np.float32)

    final_model, device = train_final_model(
        best_config=best_config,
        X_final_train_scaled=X_final_train_scaled,
        y_final_train=y_final_train,
        input_dim=X_final_train_scaled.shape[1],
        epochs=best_epochs,
    )

    # --------------------------------------------------------
    # Final test.
    # Test is evaluated exactly after all model/threshold choices.
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("6. FINAL TEST EVALUATION")
    print("=" * 70)

    test_loader = make_loader(
        X_test_scaled,
        y_test,
        batch_size=best_config["batch_size"],
        shuffle=False,
    )

    (
        test_metrics,
        y_test_true,
        test_probs,
        test_preds,
    ) = evaluate_model(
        final_model,
        test_loader,
        device,
        threshold=best_threshold,
    )

    print(
        f"Classification threshold: "
        f"{best_threshold:.2f}"
    )

    print("\nTest metrics:")
    for key, value in test_metrics.items():
        print(f"{key:10s}: {value:.6f}")

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_test_true,
            test_preds,
        )
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test_true,
            test_preds,
            digits=4,
            zero_division=0,
        )
    )

    # Save predictions.
    prediction_df = pd.DataFrame(
        {
            "y_true": y_test_true,
            "prob_class_1": test_probs,
            "y_pred": test_preds,
        }
    )

    prediction_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    save_outputs(
        model=final_model,
        scaler=final_scaler,
        feature_names=feature_names,
        best_config=best_config,
        best_threshold=best_threshold,
        test_metrics=test_metrics,
    )

    print("\n" + "=" * 70)
    print("7. DONE")
    print("=" * 70)
    print(f"Outputs saved to: {OUTPUT_DIR.resolve()}")
    print("  - final_model.pt")
    print("  - scaler.joblib")
    print("  - best_config.json")
    print("  - test_metrics.json")
    print("  - test_predictions.csv")
    print("  - ray_tune_results.csv")


if __name__ == "__main__":
    try:
        main()
    finally:
        ray.shutdown()
