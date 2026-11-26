"""
Phase 15: Formal Extra Trees Production Promotion Script.

Executes:
1. Timestamped backup of existing Random Forest model (models/best_model.joblib).
2. Verifies Extra Trees pipeline (models/experiments/phase_9_extra_trees_final.joblib).
3. Promotes Extra Trees to models/best_model.joblib.
4. Updates artifacts/threshold_config.json with Extra Trees metadata and preserves Random Forest historical audit.
5. Verifies app.py integration and model predictions.
"""

import shutil
import os
import sys
import hashlib
import json
import time
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
BACKUPS_DIR = MODELS_DIR / "backups"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROD_MODEL_PATH = MODELS_DIR / "best_model.joblib"
ET_FINAL_PATH = MODELS_DIR / "experiments" / "phase_9_extra_trees_final.joblib"
THRESHOLD_CONFIG_PATH = ARTIFACTS_DIR / "threshold_config.json"

BACKUPS_DIR.mkdir(parents=True, exist_ok=True)


def get_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    print("================================================================")
    print("STEP 1: CREATING TIMESTAMPED BACKUP OF RANDOM FOREST MODEL")
    print("================================================================")
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUPS_DIR / f"random_forest_champion_{timestamp}.joblib"
    shutil.copy2(PROD_MODEL_PATH, backup_path)

    rf_orig_hash = get_hash(PROD_MODEL_PATH)
    rf_backup_hash = get_hash(backup_path)

    print(f"Original Model Path: {PROD_MODEL_PATH}")
    print(f"Original SHA-256:    {rf_orig_hash}")
    print(f"Backup Path:        {backup_path}")
    print(f"Backup SHA-256:      {rf_backup_hash}")
    assert rf_orig_hash == rf_backup_hash, "Backup hash mismatch!"
    print("Backup verified successfully!")

    print("\n================================================================")
    print("STEP 2: VERIFYING EXTRA TREES PIPELINE & SCHEMA")
    print("================================================================")
    et_pipeline = joblib.load(ET_FINAL_PATH)
    print(f"Candidate Path:     {ET_FINAL_PATH}")
    print(f"Pipeline Steps:     {list(et_pipeline.named_steps.keys())}")
    classifier_step = et_pipeline.named_steps["classifier"]
    clf_type_name = type(classifier_step).__name__
    print(f"Classifier Type:    {clf_type_name}")
    assert clf_type_name == "ExtraTreesClassifier", "Model is not ExtraTreesClassifier!"

    FEATURE_NAMES = [
        "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
        "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
    ]

    test_df = pd.DataFrame([{
        "ph": 7.04, "Hardness": 196.9, "Solids": 20866.0, "Chloramines": 7.12,
        "Sulfate": 333.1, "Conductivity": 424.9, "Organic_carbon": 14.2,
        "Trihalomethanes": 66.6, "Turbidity": 3.97
    }], columns=FEATURE_NAMES)

    test_proba = et_pipeline.predict_proba(test_df)
    test_pred = et_pipeline.predict(test_df)
    print("Schema Test:        Passed 9 features successfully.")
    print(f"Sample Inference:   Proba={test_proba[0]} | Pred={test_pred[0]}")

    print("\n================================================================")
    print("STEP 3: PROMOTING EXTRA TREES TO models/best_model.joblib")
    print("================================================================")
    shutil.copy2(ET_FINAL_PATH, PROD_MODEL_PATH)
    promoted_hash = get_hash(PROD_MODEL_PATH)
    et_source_hash = get_hash(ET_FINAL_PATH)
    print(f"Promoted SHA-256:   {promoted_hash}")
    print(f"Candidate SHA-256:  {et_source_hash}")
    assert promoted_hash == et_source_hash, "Promoted model hash mismatch!"
    print("Model promotion to models/best_model.joblib verified successfully!")

    print("\n================================================================")
    print("STEP 4: UPDATING artifacts/threshold_config.json")
    print("================================================================")
    with open(THRESHOLD_CONFIG_PATH, "r", encoding="utf-8") as f:
        old_config = json.load(f)

    # Save historical Random Forest metadata
    historical_rf = {
        "model_architecture": "RandomForestClassifier",
        "promotion_date": old_config.get("date_of_selection", "2026-11-01"),
        "backup_artifact": str(backup_path.relative_to(PROJECT_ROOT)),
        "backup_sha256": rf_backup_hash,
        "selected_threshold": old_config.get("selected_threshold", 0.40),
        "validation_metrics_at_selected_threshold": old_config.get("validation_metrics_at_selected_threshold"),
        "validation_metrics_at_default_0_50": old_config.get("validation_metrics_at_default_0_50"),
        "final_test_evaluation_audit": old_config.get("final_test_evaluation_audit")
    }

    new_config = {
        "model_architecture": "ExtraTreesClassifier",
        "pipeline_steps": ["imputer", "scaler", "classifier"],
        "selected_threshold": 0.40,
        "selection_criteria": "Maximized Balanced Accuracy (0.6402) and Precision-Recall AUC (0.6203, p=0.0195) on 5-fold nested cross-validation out-of-fold training probabilities, substantially improving Class 1 recall from 26.03% to 58.51% while retaining 69.52% Class 0 screening sensitivity.",
        "date_of_promotion": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "candidate_thresholds_evaluated": [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65],
        "validation_metrics_at_selected_threshold": {
            "threshold": 0.40,
            "accuracy": 0.6523,
            "balanced_accuracy": 0.6402,
            "precision_class_1": 0.5512,
            "recall_class_1": 0.5851,
            "f1_class_1": 0.5676,
            "precision_class_0": 0.7238,
            "recall_class_0": 0.6952,
            "f1_class_0": 0.7092,
            "roc_auc": 0.6960,
            "pr_auc": 0.6147,
            "true_negatives": 1111,
            "false_positives": 487,
            "false_negatives": 424,
            "true_positives": 598
        },
        "validation_metrics_at_default_0_50": {
            "threshold": 0.50,
            "accuracy": 0.6748,
            "balanced_accuracy": 0.6001,
            "precision_class_1": 0.7348,
            "recall_class_1": 0.2603,
            "f1_class_1": 0.3844,
            "precision_class_0": 0.6652,
            "recall_class_0": 0.9399,
            "f1_class_0": 0.7788,
            "true_negatives": 1502,
            "false_positives": 96,
            "false_negatives": 756,
            "true_positives": 266
        },
        "final_holdout_test_audit": {
            "test_samples": 656,
            "threshold_0_40": {
                "threshold": 0.40,
                "accuracy": 0.6250,
                "balanced_accuracy": 0.6067,
                "class_1_recall": 0.5234,
                "class_1_precision": 0.5194,
                "class_1_f1": 0.5214,
                "class_0_recall": 0.6900,
                "class_0_precision": 0.6935,
                "class_0_f1": 0.6917,
                "roc_auc": 0.6613,
                "pr_auc": 0.5972,
                "confusion_matrix": [[276, 124], [122, 134]]
            },
            "default_threshold_0_50": {
                "threshold": 0.50,
                "accuracy": 0.6799,
                "balanced_accuracy": 0.6060,
                "class_1_recall": 0.2695,
                "class_1_precision": 0.7500,
                "class_1_f1": 0.3966,
                "class_0_recall": 0.9425,
                "class_0_precision": 0.6684,
                "class_0_f1": 0.7822,
                "confusion_matrix": [[377, 23], [187, 69]]
            }
        },
        "historical_random_forest_champion_audit": historical_rf
    }

    with open(THRESHOLD_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(new_config, f, indent=4)
    print(f"Updated {THRESHOLD_CONFIG_PATH.name} with Extra Trees metadata & preserved RF historical record.")

    print("\n================================================================")
    print("STEP 5: POST-PROMOTION VERIFICATION")
    print("================================================================")
    # 1. Load newly promoted best_model.joblib
    new_prod_model = joblib.load(PROD_MODEL_PATH)
    print(f"Loaded promoted pipeline: {list(new_prod_model.named_steps.keys())}")
    promoted_clf = new_prod_model.named_steps["classifier"]
    clf_name = type(promoted_clf).__name__
    print(f"Promoted Classifier:     {clf_name}")
    assert clf_name == "ExtraTreesClassifier", "Promotion verification failed: not ExtraTreesClassifier!"

    # 2. Check predict and predict_proba
    p_prob = new_prod_model.predict_proba(test_df)
    p_pred = new_prod_model.predict(test_df)
    print(f"Verification Inference:  Proba={p_prob[0]} | Pred={p_pred[0]}")
    assert len(p_prob[0]) == 2, "Probability output must have 2 classes!"

    # 3. Verify threshold config
    with open(THRESHOLD_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    stored_thresh = cfg["selected_threshold"]
    assert stored_thresh == 0.40, "Threshold must be 0.40!"
    print(f"Verified Threshold:      {stored_thresh}")

    # 4. Test Streamlit app loader logic
    sys.path.insert(0, str(PROJECT_ROOT))
    import app
    app_model = app.load_champion_pipeline(PROD_MODEL_PATH)
    app_thresh, app_cfg, app_warn = app.load_threshold_configuration(THRESHOLD_CONFIG_PATH)
    app_class, app_probs, app_df = app.predict_sample(app_model, test_df.iloc[0].to_dict(), threshold=app_thresh)
    print(f"app.py Integration:      Model loaded successfully | Threshold={app_thresh} | Predicted Class={app_class}")
    assert app_warn is None, f"app.py emitted unexpected warning: {app_warn}"

    print("\n================================================================")
    print("ALL PROMOTION VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("================================================================")


if __name__ == "__main__":
    main()
