"""
Phase 10: AdaBoost Model Experimentation Module.

Project: Water Quality Prediction Using Machine Learning
Objective:
- Evaluate AdaBoost (Adaptive Boosting) across 3 distinct configurations:
    1. AdaBoost with Decision Tree Stumps (max_depth=1)
    2. AdaBoost with Deeper Decision Tree (max_depth=3)
    3. Hyperparameter-Tuned AdaBoost (tuning depth, estimators, learning rate)
- Benchmark against:
    * Current Production Champion: Tuned Random Forest (Phase 8 & 9)
    * Phase 8 Challenger: Tuned Extra Trees
    * Phase 9 Challenger: Nested CV Extra Trees
- Data Governance:
    * Evaluated strictly on the training partition (X_train.csv, y_train.csv, N=2,620).
    * Zero access to holdout test partition (X_test.csv, y_test.csv).
- Cross-Validation Scheme:
    * 5-Fold Stratified Cross-Validation (shuffle=True, random_state=42).
    * Preprocessing: SimpleImputer(median) -> StandardScaler -> Classifier fitted strictly within training folds.
- Decision Thresholds:
    * Threshold 0.50 (Default)
    * Threshold 0.40 (Current Production Threshold)
    * Threshold Optimal (tau* selected via training-only OOF predictions to maximize Balanced Accuracy)
- Deliverables:
    * src/adaboost_experiment.py
    * artifacts/phase_10_adaboost_comparison.csv
    * artifacts/phase_10_adaboost_report.md
    * artifacts/phase_10_adaboost_comparison.png
    * models/experiments/adaboost_best.joblib
- Production Safeguards:
    * models/best_model.joblib is preserved untouched.
    * artifacts/threshold_config.json is preserved untouched.
    * app.py is preserved untouched.
"""

import os
import sys
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Tuple

import pandas as pd
import numpy as np

# Configure non-interactive Matplotlib backend for headless execution
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn modules
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve
)
import joblib

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RANDOM_STATE = 42
CV_FOLDS = 5
EVAL_THRESHOLDS = [0.50, 0.40]
THRESHOLD_SEARCH_GRID = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_training_data(processed_dir: Path = PROCESSED_DATA_DIR) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load strictly the training data partition (X_train.csv, y_train.csv).
    Test partition is strictly isolated.
    """
    x_train_path = processed_dir / "X_train.csv"
    y_train_path = processed_dir / "y_train.csv"

    if not x_train_path.is_file() or not y_train_path.is_file():
        raise FileNotFoundError(f"Processed training data not found at {processed_dir}")

    X_train = pd.read_csv(x_train_path)
    y_train = pd.read_csv(y_train_path).squeeze()

    n_c0 = int((y_train == 0).sum())
    n_c1 = int((y_train == 1).sum())
    print(f"Loaded training data: {X_train.shape} samples (Class 0: {n_c0}, Class 1: {n_c1})", flush=True)
    return X_train, y_train


def calculate_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> Dict[str, float]:
    """Calculate 10 evaluation metrics given true labels and Class 1 probabilities."""
    y_pred = (y_proba >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    prec_c1 = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_c1 = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_c1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    prec_c0 = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    rec_c0 = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_c0 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true, y_proba))
    except Exception:
        roc_auc = float("nan")

    try:
        pr_auc = float(average_precision_score(y_true, y_proba))
    except Exception:
        pr_auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "Accuracy": acc,
        "Balanced_Accuracy": bal_acc,
        "Precision_C1": prec_c1,
        "Recall_C1": rec_c1,
        "F1_C1": f1_c1,
        "Precision_C0": prec_c0,
        "Recall_C0": rec_c0,
        "F1_C0": f1_c0,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray, search_grid: List[float] = THRESHOLD_SEARCH_GRID) -> Tuple[float, Dict[str, float]]:
    """
    Select optimal classification threshold using training-only OOF probabilities.
    Objective: Maximize Balanced Accuracy while maintaining Class 0 recall >= 0.60.
    """
    best_thresh = 0.50
    best_bal_acc = -1.0
    best_metrics = None

    for thresh in search_grid:
        metrics = calculate_metrics(y_true, y_proba, thresh)
        if metrics["Recall_C0"] >= 0.60 and metrics["Balanced_Accuracy"] > best_bal_acc:
            best_bal_acc = metrics["Balanced_Accuracy"]
            best_thresh = thresh
            best_metrics = metrics

    if best_metrics is None:
        best_thresh = 0.50
        best_metrics = calculate_metrics(y_true, y_proba, 0.50)

    return best_thresh, best_metrics


def run_adaboost_experiments(X: pd.DataFrame, y: pd.Series):
    """
    Execute 5-fold cross-validation across the three AdaBoost configurations:
    1. Decision Tree Stumps (max_depth=1)
    2. Deeper Decision Tree (max_depth=3)
    3. Hyperparameter-Tuned AdaBoost
    """
    print("\n" + "=" * 80, flush=True)
    print(" " * 18 + "PHASE 10: ADABOOST EXPERIMENTATION (5-FOLD CV)", flush=True)
    print("=" * 80, flush=True)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # -------------------------------------------------------------------------
    # Step A: Hyperparameter Tuning for Config 3 on Training Data
    # -------------------------------------------------------------------------
    print("\n[Step A] Tuning AdaBoost Hyperparameters on Training Partition...", flush=True)
    tune_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            random_state=RANDOM_STATE
        ))
    ])

    param_distributions = {
        "classifier__estimator__max_depth": [1, 2, 3, 4],
        "classifier__estimator__min_samples_split": [2, 5, 10],
        "classifier__n_estimators": [50, 100, 150],
        "classifier__learning_rate": [0.03, 0.05, 0.1, 0.5, 1.0]
    }

    random_search = RandomizedSearchCV(
        estimator=tune_pipe,
        param_distributions=param_distributions,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1
    )
    random_search.fit(X, y)

    best_tune_params = {
        "max_depth": random_search.best_params_["classifier__estimator__max_depth"],
        "min_samples_split": random_search.best_params_["classifier__estimator__min_samples_split"],
        "n_estimators": random_search.best_params_["classifier__n_estimators"],
        "learning_rate": random_search.best_params_["classifier__learning_rate"]
    }
    print(f"  * Best CV ROC-AUC: {random_search.best_score_:.4f}", flush=True)
    print(f"  * Best Hyperparameters: {best_tune_params}", flush=True)

    # -------------------------------------------------------------------------
    # Step B: Define Configurations to Evaluate Across Folds
    # -------------------------------------------------------------------------
    configs = {
        "AdaBoost (Decision Stumps)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                n_estimators=100,
                learning_rate=1.0,
                random_state=RANDOM_STATE
            ))
        ]),
        "AdaBoost (Deeper Tree depth=3)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3, min_samples_split=5, random_state=RANDOM_STATE),
                n_estimators=100,
                learning_rate=1.0,
                random_state=RANDOM_STATE
            ))
        ]),
        "AdaBoost (Tuned)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", AdaBoostClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=best_tune_params["max_depth"],
                    min_samples_split=best_tune_params["min_samples_split"],
                    random_state=RANDOM_STATE
                ),
                n_estimators=best_tune_params["n_estimators"],
                learning_rate=best_tune_params["learning_rate"],
                random_state=RANDOM_STATE
            ))
        ])
    }

    # Tracking storage
    oof_probas = {name: np.zeros(len(y)) for name in configs}
    fold_results = {name: {thresh: [] for thresh in EVAL_THRESHOLDS} for name in configs}

    # Cross-validation loop
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        print(f"\n--- Cross-Validation Fold {fold_idx}/{CV_FOLDS} ---", flush=True)
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        for name, pipe in configs.items():
            pipe.fit(X_tr, y_tr)
            proba = pipe.predict_proba(X_va)[:, 1]
            oof_probas[name][val_idx] = proba

            for thresh in EVAL_THRESHOLDS:
                res = calculate_metrics(y_va.values, proba, thresh)
                res["Fold"] = fold_idx
                res["Threshold"] = thresh
                fold_results[name][thresh].append(res)

            print(f"  [{name:28s}] ROC-AUC={roc_auc_score(y_va, proba):.4f} | PR-AUC={average_precision_score(y_va, proba):.4f}", flush=True)

    return configs, oof_probas, fold_results, best_tune_params, y.values


def compile_comparison_table(
    fold_results: Dict[str, Dict[float, List[Dict[str, Any]]]],
    oof_probas: Dict[str, np.ndarray],
    y_true: np.ndarray
) -> pd.DataFrame:
    """
    Compile fold-by-fold, mean/std, and pooled metrics across thresholds (0.50, 0.40, and optimal).
    Add reference benchmarks from earlier phases for comparison.
    """
    records = []
    metric_cols = [
        "Accuracy", "Balanced_Accuracy",
        "Recall_C1", "Precision_C1", "F1_C1",
        "Recall_C0", "Precision_C0", "F1_C0",
        "ROC_AUC", "PR_AUC"
    ]

    for model_name, thresh_dict in fold_results.items():
        # 1. Evaluate at 0.50 and 0.40
        for thresh in EVAL_THRESHOLDS:
            df_f = pd.DataFrame(thresh_dict[thresh])

            # Fold rows
            for _, r in df_f.iterrows():
                rec = {
                    "Model": model_name,
                    "Threshold": thresh,
                    "Evaluation_Type": f"Fold_{int(r['Fold'])}"
                }
                for c in metric_cols:
                    rec[c] = r[c]
                rec["TN"] = r["TN"]
                rec["FP"] = r["FP"]
                rec["FN"] = r["FN"]
                rec["TP"] = r["TP"]
                records.append(rec)

            # Mean & Std rows
            rec_mean = {"Model": model_name, "Threshold": thresh, "Evaluation_Type": "Outer_CV_Mean"}
            rec_std = {"Model": model_name, "Threshold": thresh, "Evaluation_Type": "Outer_CV_Std"}
            for c in metric_cols:
                rec_mean[c] = float(df_f[c].mean())
                rec_std[c] = float(df_f[c].std())
            records.append(rec_mean)
            records.append(rec_std)

            # Pooled row
            pooled_m = calculate_metrics(y_true, oof_probas[model_name], thresh)
            rec_pooled = {"Model": model_name, "Threshold": thresh, "Evaluation_Type": "Outer_CV_Pooled"}
            for c in metric_cols:
                rec_pooled[c] = pooled_m[c]
            rec_pooled["TN"] = pooled_m["TN"]
            rec_pooled["FP"] = pooled_m["FP"]
            rec_pooled["FN"] = pooled_m["FN"]
            rec_pooled["TP"] = pooled_m["TP"]
            records.append(rec_pooled)

        # 2. Find and add Optimal Threshold for this model
        opt_thresh, opt_metrics = find_optimal_threshold(y_true, oof_probas[model_name])
        rec_opt = {
            "Model": model_name,
            "Threshold": opt_thresh,
            "Evaluation_Type": "Outer_CV_Optimal_Threshold"
        }
        for c in metric_cols:
            rec_opt[c] = opt_metrics[c]
        rec_opt["TN"] = opt_metrics["TN"]
        rec_opt["FP"] = opt_metrics["FP"]
        rec_opt["FN"] = opt_metrics["FN"]
        rec_opt["TP"] = opt_metrics["TP"]
        records.append(rec_opt)

    # 3. Add Reference Benchmarks from Phase 8 & Phase 9
    benchmarks = [
        {
            "Model": "Production Random Forest (Phase 9 Reference)",
            "Threshold": 0.40,
            "Evaluation_Type": "Reference_Production_Champion",
            "Accuracy": 0.6458, "Balanced_Accuracy": 0.6336,
            "Recall_C1": 0.5783, "Precision_C1": 0.5432, "F1_C1": 0.5602,
            "Recall_C0": 0.6890, "Precision_C0": 0.7187, "F1_C0": 0.7035,
            "ROC_AUC": 0.6849, "PR_AUC": 0.5987,
            "TN": 1101, "FP": 497, "FN": 431, "TP": 591
        },
        {
            "Model": "Phase 8 Extra Trees (Reference)",
            "Threshold": 0.40,
            "Evaluation_Type": "Reference_Phase_8_Challenger",
            "Accuracy": 0.6573, "Balanced_Accuracy": 0.6460,
            "Recall_C1": 0.5949, "Precision_C1": 0.5568, "F1_C1": 0.5752,
            "Recall_C0": 0.6971, "Precision_C0": 0.7289, "F1_C0": 0.7126,
            "ROC_AUC": 0.6985, "PR_AUC": 0.6110,
            "TN": 1114, "FP": 484, "FN": 414, "TP": 608
        },
        {
            "Model": "Phase 9 Extra Trees Nested CV (Reference)",
            "Threshold": 0.40,
            "Evaluation_Type": "Reference_Phase_9_Nested_Challenger",
            "Accuracy": 0.6523, "Balanced_Accuracy": 0.6402,
            "Recall_C1": 0.5851, "Precision_C1": 0.5512, "F1_C1": 0.5676,
            "Recall_C0": 0.6952, "Precision_C0": 0.7238, "F1_C0": 0.7092,
            "ROC_AUC": 0.6960, "PR_AUC": 0.6147,
            "TN": 1111, "FP": 487, "FN": 424, "TP": 598
        }
    ]
    records.extend(benchmarks)

    df_out = pd.DataFrame(records)
    return df_out


def plot_adaboost_comparisons(
    summary_df: pd.DataFrame,
    oof_probas: Dict[str, np.ndarray],
    y_true: np.ndarray,
    save_path: Path
):
    """
    Render comprehensive 4-panel diagnostic plot comparing AdaBoost models
    against Production Random Forest and Extra Trees references.
    """
    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    models = ["AdaBoost (Decision Stumps)", "AdaBoost (Deeper Tree depth=3)", "AdaBoost (Tuned)"]
    palette = {
        "AdaBoost (Decision Stumps)": "#1f77b4",
        "AdaBoost (Deeper Tree depth=3)": "#ff7f0e",
        "AdaBoost (Tuned)": "#2ca02c",
        "Random Forest (Production Ref)": "#d62728",
        "Extra Trees (Challenger Ref)": "#9467bd"
    }

    # 1. Subplot 1: Discrimination Metrics (ROC-AUC and PR-AUC at Pooled OOF)
    ax1 = axes[0, 0]
    pooled_rows = summary_df[
        (summary_df["Evaluation_Type"] == "Outer_CV_Pooled") &
        (summary_df["Threshold"] == 0.50)
    ]
    ref_rows = summary_df[summary_df["Evaluation_Type"].str.startswith("Reference_")]
    combined_comp = pd.concat([pooled_rows, ref_rows])

    bar_data = []
    for _, r in combined_comp.iterrows():
        label = r["Model"].replace(" (Phase 9 Reference)", " Ref").replace(" (Reference)", " Ref").replace(" Nested CV", "")
        bar_data.append({"Model": label, "Metric": "ROC-AUC", "Score": r["ROC_AUC"]})
        bar_data.append({"Model": label, "Metric": "PR-AUC", "Score": r["PR_AUC"]})
    df_bar = pd.DataFrame(bar_data)

    sns.barplot(data=df_bar, x="Metric", y="Score", hue="Model", ax=ax1)
    ax1.set_title("Discrimination Comparison (ROC-AUC & PR-AUC)", fontsize=13, weight="bold")
    ax1.set_ylim(0.45, 0.75)
    ax1.legend(loc="lower right", framealpha=0.9, fontsize=9)

    # 2. Subplot 2: Balanced Accuracy & Recall C1 at Threshold 0.40
    ax2 = axes[0, 1]
    t40_rows = summary_df[
        (summary_df["Evaluation_Type"] == "Outer_CV_Pooled") &
        (summary_df["Threshold"] == 0.40)
    ]
    combined_t40 = pd.concat([t40_rows, ref_rows])

    t40_data = []
    for _, r in combined_t40.iterrows():
        label = r["Model"].replace(" (Phase 9 Reference)", " Ref").replace(" (Reference)", " Ref").replace(" Nested CV", "")
        t40_data.append({"Model": label, "Metric": "Balanced Accuracy", "Score": r["Balanced_Accuracy"]})
        t40_data.append({"Model": label, "Metric": "Class 1 Recall", "Score": r["Recall_C1"]})
    df_t40 = pd.DataFrame(t40_data)

    sns.barplot(data=df_t40, x="Metric", y="Score", hue="Model", ax=ax2)
    ax2.set_title("Operational Performance at Threshold 0.40", fontsize=13, weight="bold")
    ax2.set_ylim(0.45, 0.70)
    ax2.legend(loc="lower right", framealpha=0.9, fontsize=9)

    # 3. Subplot 3: ROC Curves
    ax3 = axes[1, 0]
    for name in models:
        fpr, tpr, _ = roc_curve(y_true, oof_probas[name])
        score = roc_auc_score(y_true, oof_probas[name])
        ax3.plot(fpr, tpr, label=f"{name} (AUC={score:.4f})", color=palette[name], lw=2)
    ax3.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (0.50)")
    ax3.set_title("Pooled Out-of-Fold ROC Curves (N=2,620)", fontsize=13, weight="bold")
    ax3.set_xlabel("False Positive Rate (1 - Specificity)")
    ax3.set_ylabel("True Positive Rate (Sensitivity)")
    ax3.legend(loc="lower right", framealpha=0.9, fontsize=9)

    # 4. Subplot 4: Precision-Recall Curves
    ax4 = axes[1, 1]
    baseline_c1 = (y_true == 1).mean()
    for name in models:
        prec, rec, _ = precision_recall_curve(y_true, oof_probas[name])
        pr_score = average_precision_score(y_true, oof_probas[name])
        ax4.plot(rec, prec, label=f"{name} (PR-AUC={pr_score:.4f})", color=palette[name], lw=2)
    ax4.axhline(baseline_c1, color="k", linestyle="--", alpha=0.5, label=f"No-Skill Baseline ({baseline_c1:.3f})")
    ax4.set_title("Pooled Out-of-Fold Precision-Recall Curves", fontsize=13, weight="bold")
    ax4.set_xlabel("Class 1 Recall")
    ax4.set_ylabel("Class 1 Precision")
    ax4.legend(loc="upper right", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Phase 10 comparison visualization -> {save_path.name}", flush=True)


def persist_best_adaboost_model(
    X: pd.DataFrame,
    y: pd.Series,
    best_params: Dict[str, Any],
    summary_df: pd.DataFrame
):
    """
    Train final AdaBoost pipeline on all training records using best hyperparameter configuration.
    Save strictly under models/experiments/adaboost_best.joblib.
    """
    ensure_dir(EXPERIMENTS_DIR)

    print("\n" + "=" * 80, flush=True)
    print("STEP 3: PERSISTING BEST ADABOOST MODEL UNDER models/experiments/", flush=True)
    print("=" * 80, flush=True)
    print(f"Training best AdaBoost pipeline with parameters: {best_params}", flush=True)

    best_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                random_state=RANDOM_STATE
            ),
            n_estimators=best_params["n_estimators"],
            learning_rate=best_params["learning_rate"],
            random_state=RANDOM_STATE
        ))
    ])
    best_pipeline.fit(X, y)

    model_path = EXPERIMENTS_DIR / "adaboost_best.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"  * Persisted best AdaBoost pipeline -> {model_path.name}", flush=True)

    # Save metadata info
    info_path = EXPERIMENTS_DIR / "phase_10_adaboost_info.json"
    metadata = {
        "model_architecture": "AdaBoostClassifier",
        "base_estimator": "DecisionTreeClassifier",
        "hyperparameters": best_params,
        "training_samples": len(X),
        "validation_strategy": "Stratified 5-Fold Cross-Validation on Training Partition",
        "status": "experimental_adaboost"
    }
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"  * Persisted metadata -> {info_path.name}", flush=True)


def main():
    """Main execution flow for Phase 10."""
    ensure_dir(ARTIFACTS_DIR)
    ensure_dir(EXPERIMENTS_DIR)

    # 1. Load training partition only
    X_train, y_train = load_training_data()

    # 2. Run AdaBoost experiments
    configs, oof_probas, fold_results, best_tune_params, y_arr = run_adaboost_experiments(X_train, y_train)

    # 3. Compile and save results
    summary_df = compile_comparison_table(fold_results, oof_probas, y_arr)
    csv_path = ARTIFACTS_DIR / "phase_10_adaboost_comparison.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"\n  [SAVED] AdaBoost comparison CSV -> {csv_path.name}", flush=True)

    # 4. Generate diagnostic plot
    plot_path = ARTIFACTS_DIR / "phase_10_adaboost_comparison.png"
    plot_adaboost_comparisons(summary_df, oof_probas, y_arr, plot_path)

    # 5. Persist best AdaBoost model
    persist_best_adaboost_model(X_train, y_train, best_tune_params, summary_df)

    print("\n" + "=" * 80, flush=True)
    print("                    PHASE 10 EXPERIMENTATION COMPLETE", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()

