"""
Phase 14: Final Extra Trees Holdout Evaluation Script.

Project: Water Quality Prediction Using Machine Learning
Objective:
- One-time final evaluation of the selected Extra Trees model:
  models/experiments/phase_9_extra_trees_final.joblib
  on the holdout test partition (data/processed/X_test.csv, data/processed/y_test.csv).
- Fixed classification threshold: 0.40.
- Compare against historical Random Forest holdout evaluation.
- Outputs saved under outputs/phase_14/.
- Generates artifacts/phase_14_final_holdout_evaluation.md.
"""

import os
import sys
import json
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np

# Configure non-interactive backend
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import joblib
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "experiments" / "phase_9_extra_trees_final.joblib"
X_TEST_PATH = PROJECT_ROOT / "data" / "processed" / "X_test.csv"
Y_TEST_PATH = PROJECT_ROOT / "data" / "processed" / "y_test.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase_14"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

FIXED_THRESHOLD = 0.40

# Historical Random Forest Holdout Metrics (Evaluated at threshold 0.40)
HISTORICAL_RF_TEST = {
    "model": "Tuned Random Forest (Historical Baseline)",
    "threshold": 0.40,
    "accuracy": 0.6296,
    "balanced_accuracy": 0.6070,
    "class_0_recall": 0.7100,
    "class_0_precision": 0.6910,
    "class_0_f1": 0.7004,
    "class_1_recall": 0.5039,
    "class_1_precision": 0.5265,
    "class_1_f1": 0.5150,
    "roc_auc": 0.6603,
    "pr_auc": 0.5750,  # approximate baseline
    "tn": 284, "fp": 116, "fn": 127, "tp": 129
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("================================================================================")
    print("           PHASE 14: FINAL EXTRA TREES HOLDOUT TEST EVALUATION")
    print("================================================================================")

    # 1. Load Extra Trees Model
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Selected Extra Trees model not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    print(f"Loaded Extra Trees pipeline from: {MODEL_PATH.name}")
    print(f"Pipeline steps: {list(model.named_steps.keys())}")

    # 2. Load Holdout Test Set
    if not X_TEST_PATH.is_file() or not Y_TEST_PATH.is_file():
        raise FileNotFoundError("Holdout test dataset not found in data/processed/")
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze()

    n_total = len(y_test)
    n_c0 = int((y_test == 0).sum())
    n_c1 = int((y_test == 1).sum())
    print(f"Loaded holdout test dataset: {n_total} samples (Class 0: {n_c0}, Class 1: {n_c1})")

    # 3. Predict Probabilities & Apply Threshold 0.40
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred_40 = (y_proba >= FIXED_THRESHOLD).astype(int)
    y_pred_50 = (y_proba >= 0.50).astype(int)

    # 4. Calculate Comprehensive Metrics at Threshold 0.40
    acc_40 = float(accuracy_score(y_test, y_pred_40))
    bal_acc_40 = float(balanced_accuracy_score(y_test, y_pred_40))
    rec_c1_40 = float(recall_score(y_test, y_pred_40, pos_label=1))
    prec_c1_40 = float(precision_score(y_test, y_pred_40, pos_label=1))
    f1_c1_40 = float(f1_score(y_test, y_pred_40, pos_label=1))
    rec_c0_40 = float(recall_score(y_test, y_pred_40, pos_label=0))  # Specificity
    prec_c0_40 = float(precision_score(y_test, y_pred_40, pos_label=0))
    f1_c0_40 = float(f1_score(y_test, y_pred_40, pos_label=0))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    pr_auc = float(average_precision_score(y_test, y_proba))

    cm_40 = confusion_matrix(y_test, y_pred_40, labels=[0, 1])
    tn_40, fp_40, fn_40, tp_40 = cm_40.ravel()

    # Also calculate at threshold 0.50 for reference
    acc_50 = float(accuracy_score(y_test, y_pred_50))
    bal_acc_50 = float(balanced_accuracy_score(y_test, y_pred_50))
    rec_c1_50 = float(recall_score(y_test, y_pred_50, pos_label=1))
    prec_c1_50 = float(precision_score(y_test, y_pred_50, pos_label=1))
    f1_c1_50 = float(f1_score(y_test, y_pred_50, pos_label=1))
    rec_c0_50 = float(recall_score(y_test, y_pred_50, pos_label=0))
    prec_c0_50 = float(precision_score(y_test, y_pred_50, pos_label=0))
    f1_c0_50 = float(f1_score(y_test, y_pred_50, pos_label=0))
    cm_50 = confusion_matrix(y_test, y_pred_50, labels=[0, 1])
    tn_50, fp_50, fn_50, tp_50 = cm_50.ravel()

    print("\n--------------------------------------------------------------------------------")
    print("HOLDOUT EVALUATION RESULTS: EXTRA TREES (THRESHOLD = 0.40)")
    print("--------------------------------------------------------------------------------")
    print(f"ROC-AUC:               {roc_auc:.4f}")
    print(f"PR-AUC:                {pr_auc:.4f}")
    print(f"Accuracy:              {acc_40:.4f} ({acc_40*100:.2f}%)")
    print(f"Balanced Accuracy:     {bal_acc_40:.4f} ({bal_acc_40*100:.2f}%)")
    print(f"Class 1 Recall:        {rec_c1_40:.4f} ({rec_c1_40*100:.2f}%) [{tp_40}/{n_c1}]")
    print(f"Class 1 Precision:     {prec_c1_40:.4f} ({prec_c1_40*100:.2f}%)")
    print(f"Class 1 F1-Score:      {f1_c1_40:.4f}")
    print(f"Class 0 Recall (Spec): {rec_c0_40:.4f} ({rec_c0_40*100:.2f}%) [{tn_40}/{n_c0}]")
    print(f"Class 0 Precision:     {prec_c0_40:.4f} ({prec_c0_40*100:.2f}%)")
    print(f"Class 0 F1-Score:      {f1_c0_40:.4f}")
    print(f"Confusion Matrix:      TN={tn_40}, FP={fp_40}, FN={fn_40}, TP={tp_40}")

    clf_report_text = classification_report(
        y_test, y_pred_40,
        target_names=["Non-Potable (0)", "Potable (1)"],
        digits=4
    )
    print("\nClassification Report:\n" + clf_report_text)

    # 5. Generate Diagnostic Visualizations
    sns.set_theme(style="whitegrid", palette="muted")

    # Plot A: ROC Curve & PR Curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0].plot(fpr, tpr, color="#2ca02c", lw=2.5, label=f"Extra Trees Holdout (ROC-AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (0.50)")
    axes[0].set_title("Holdout Test ROC Curve (N=656)", fontsize=13, weight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", framealpha=0.9)

    # PR Curve
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    baseline_pr = n_c1 / n_total
    axes[1].plot(rec, prec, color="#2ca02c", lw=2.5, label=f"Extra Trees Holdout (PR-AUC = {pr_auc:.4f})")
    axes[1].axhline(baseline_pr, color="k", linestyle="--", alpha=0.5, label=f"No-Skill Baseline ({baseline_pr:.3f})")
    axes[1].set_title("Holdout Test Precision-Recall Curve (N=656)", fontsize=13, weight="bold")
    axes[1].set_xlabel("Class 1 Recall")
    axes[1].set_ylabel("Class 1 Precision")
    axes[1].legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    roc_pr_path = OUTPUT_DIR / "roc_pr_curves.png"
    plt.savefig(roc_pr_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] ROC and PR curves -> {roc_pr_path.name}")

    # Plot B: Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_annot = [
        [f"TN: {tn_40}\n({tn_40/n_c0:.1%})", f"FP: {fp_40}\n({fp_40/n_c0:.1%})"],
        [f"FN: {fn_40}\n({fn_40/n_c1:.1%})", f"TP: {tp_40}\n({tp_40/n_c1:.1%})"]
    ]
    sns.heatmap(
        cm_40,
        annot=cm_annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        ax=ax,
        annot_kws={"size": 12, "weight": "bold"}
    )
    ax.set_title(f"Extra Trees Holdout Confusion Matrix\n(Threshold = {FIXED_THRESHOLD:.2f}, N=656)", fontsize=13, weight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
    ax.set_yticklabels(["Non-Potable (0)", "Potable (1)"])

    plt.tight_layout()
    cm_path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Confusion matrix -> {cm_path.name}")

    # Plot C: Side-by-side Model Comparison Bar Chart (RF Holdout vs ET Holdout)
    fig, ax = plt.subplots(figsize=(10, 5))
    comp_metrics = ["ROC-AUC", "Balanced Accuracy", "Class 1 Recall", "Class 1 Precision", "Class 1 F1", "Accuracy"]
    rf_vals = [
        HISTORICAL_RF_TEST["roc_auc"],
        HISTORICAL_RF_TEST["balanced_accuracy"],
        HISTORICAL_RF_TEST["class_1_recall"],
        HISTORICAL_RF_TEST["class_1_precision"],
        HISTORICAL_RF_TEST["class_1_f1"],
        HISTORICAL_RF_TEST["accuracy"]
    ]
    et_vals = [roc_auc, bal_acc_40, rec_c1_40, prec_c1_40, f1_c1_40, acc_40]

    df_comp = pd.DataFrame({
        "Metric": comp_metrics * 2,
        "Model": ["Random Forest (Historical)"] * len(comp_metrics) + ["Extra Trees (Holdout)"] * len(comp_metrics),
        "Score": rf_vals + et_vals
    })

    sns.barplot(data=df_comp, x="Metric", y="Score", hue="Model", palette=["#1f77b4", "#2ca02c"], ax=ax)
    ax.set_title("Holdout Test Set Comparison: Random Forest vs. Extra Trees (@ 0.40)", fontsize=13, weight="bold")
    ax.set_ylim(0.40, 0.75)
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f"{height:.3f}", (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=9, xytext=(0, 2),
                        textcoords='offset points')
    ax.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout()
    bar_path = OUTPUT_DIR / "model_comparison_holdout.png"
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Holdout comparison bar chart -> {bar_path.name}")

    # Save summary data to json
    results_json = {
        "model": "ExtraTreesClassifier",
        "threshold": FIXED_THRESHOLD,
        "test_samples": n_total,
        "class_0_samples": n_c0,
        "class_1_samples": n_c1,
        "metrics_at_0_40": {
            "accuracy": acc_40,
            "balanced_accuracy": bal_acc_40,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "class_1_recall": rec_c1_40,
            "class_1_precision": prec_c1_40,
            "class_1_f1": f1_c1_40,
            "class_0_recall": rec_c0_40,
            "class_0_precision": prec_c0_40,
            "class_0_f1": f1_c0_40,
            "confusion_matrix": {
                "tn": int(tn_40), "fp": int(fp_40), "fn": int(fn_40), "tp": int(tp_40)
            }
        },
        "metrics_at_0_50": {
            "accuracy": acc_50,
            "balanced_accuracy": bal_acc_50,
            "class_1_recall": rec_c1_50,
            "class_1_precision": prec_c1_50,
            "class_1_f1": f1_c1_50,
            "class_0_recall": rec_c0_50,
            "class_0_precision": prec_c0_50,
            "class_0_f1": f1_c0_50,
            "confusion_matrix": {
                "tn": int(tn_50), "fp": int(fp_50), "fn": int(fn_50), "tp": int(tp_50)
            }
        },
        "historical_rf_comparison": HISTORICAL_RF_TEST
    }
    with open(OUTPUT_DIR / "phase_14_results.json", "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=4)
    print("Saved evaluation results to phase_14_results.json")


if __name__ == "__main__":
    main()
