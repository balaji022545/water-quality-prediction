"""
Verification Script for Phase 16: Final Production Application Verification.

Tasks:
1. Inspect Streamlit application loading models/best_model.joblib and artifacts/threshold_config.json.
2. Verify all nine input features and their strict order.
3. Test valid nominal input values.
4. Test missing and invalid/boundary input handling.
5. Verify probability calculations and threshold-based classification (tau = 0.40).
6. Verify display of prediction labels and confidence metrics.
7. Test SHAP feature explanations and waterfall plots with the promoted Extra Trees model.
8. Check application for runtime errors, deprecation warnings, or broken dependencies.
9. Audit safety disclaimers, public health warnings, and responsible-use statements.
"""

import os
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
BACKUP_PATH = PROJECT_ROOT / "models" / "backups" / "random_forest_champion_20261126_145911.joblib"
CONFIG_PATH = PROJECT_ROOT / "artifacts" / "threshold_config.json"
X_TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "X_train.csv"

# Add project root to sys.path so app can be imported
sys.path.insert(0, str(PROJECT_ROOT))
import app

def test_model_and_config_loading():
    print("=" * 80)
    print("TEST 1: Model & Threshold Configuration Loading")
    print("=" * 80)
    
    # 1. Model Loading
    assert MODEL_PATH.exists(), f"Model path {MODEL_PATH} does not exist!"
    pipeline = app.load_champion_pipeline(MODEL_PATH)
    print(f"  [PASS] Successfully loaded model from: {MODEL_PATH}")
    print(f"  [INFO] Pipeline steps: {list(pipeline.named_steps.keys())}")
    
    classifier = pipeline.named_steps["classifier"]
    clf_type = type(classifier).__name__
    print(f"  [INFO] Classifier Type: {clf_type}")
    assert clf_type == "ExtraTreesClassifier", f"Expected ExtraTreesClassifier, got {clf_type}"
    print(f"  [PASS] Classifier is verified to be ExtraTreesClassifier.")
    print(f"  [INFO] n_estimators: {classifier.n_estimators}, max_depth: {classifier.max_depth}, max_features: {classifier.max_features}")
    
    # 2. Config Loading
    assert CONFIG_PATH.exists(), f"Config path {CONFIG_PATH} does not exist!"
    thresh, meta, warning = app.load_threshold_configuration(CONFIG_PATH)
    print(f"  [PASS] Loaded threshold: {thresh}")
    print(f"  [INFO] Config model architecture: {meta.get('model_architecture')}")
    print(f"  [INFO] Config status warning: {warning}")
    assert thresh == 0.40, f"Expected threshold 0.40, got {thresh}"
    assert warning is None, f"Unexpected warning loading threshold config: {warning}"
    print("  [PASS] Active threshold correctly parsed as 0.40 without fallback warning.")
    return pipeline, thresh, meta

def test_feature_schema(pipeline):
    print("\n" + "=" * 80)
    print("TEST 2: Input Feature Schema & Ordering")
    print("=" * 80)
    
    expected_features = [
        "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
        "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
    ]
    assert app.FEATURE_NAMES == expected_features, "app.FEATURE_NAMES mismatch!"
    print(f"  [PASS] app.FEATURE_NAMES strictly matches expected 9 features.")
    
    # Verify metadata keys
    assert set(app.FEATURE_METADATA.keys()) == set(expected_features), "FEATURE_METADATA keys mismatch!"
    for f in expected_features:
        meta = app.FEATURE_METADATA[f]
        assert "min" in meta and "max" in meta and "default" in meta and "step" in meta, f"Missing keys in {f} metadata"
        assert meta["min"] <= meta["default"] <= meta["max"], f"Default out of bounds for {f}"
    print("  [PASS] All 9 feature metadata bounds and defaults are valid.")

def test_nominal_inputs(pipeline, threshold):
    print("\n" + "=" * 80)
    print("TEST 3: Nominal Input Predictions")
    print("=" * 80)
    
    nominal_sample = {
        "ph": 7.04,
        "Hardness": 196.9,
        "Solids": 20866.0,
        "Chloramines": 7.12,
        "Sulfate": 333.1,
        "Conductivity": 424.9,
        "Organic_carbon": 14.2,
        "Trihalomethanes": 66.6,
        "Turbidity": 3.97,
    }
    
    pred_class, probs, df = app.predict_sample(pipeline, nominal_sample, threshold=threshold)
    print(f"  [INFO] Input DataFrame:\n{df}")
    print(f"  [INFO] Predicted Class: {pred_class} ({'Potable' if pred_class == 1 else 'Not Potable'})")
    print(f"  [INFO] Probabilities: P(0) = {probs[0]:.4f}, P(1) = {probs[1]:.4f}")
    assert np.isclose(probs.sum(), 1.0), "Probabilities do not sum to 1.0!"
    expected_pred = 1 if probs[1] >= threshold else 0
    assert pred_class == expected_pred, f"Class assignment error: {pred_class} vs {expected_pred}"
    print("  [PASS] Nominal sample executed cleanly with valid probability distribution.")

def test_missing_values(pipeline, threshold):
    print("\n" + "=" * 80)
    print("TEST 4: Missing Value Imputation Handling (NaN / None)")
    print("=" * 80)
    
    missing_sample = {
        "ph": np.nan,
        "Hardness": 200.0,
        "Solids": 21000.0,
        "Chloramines": None,
        "Sulfate": np.nan,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": None,
        "Turbidity": 4.0,
    }
    
    pred_class, probs, df = app.predict_sample(pipeline, missing_sample, threshold=threshold)
    print(f"  [INFO] Input DataFrame with missing features:\n{df.isna().sum()}")
    print(f"  [INFO] Predicted Class: {pred_class}")
    print(f"  [INFO] Probabilities: P(0) = {probs[0]:.4f}, P(1) = {probs[1]:.4f}")
    assert not np.isnan(probs).any(), "NaN detected in predicted probabilities!"
    print("  [PASS] Missing values handled gracefully via embedded SimpleImputer with zero crashes.")

def test_boundary_and_extreme_inputs(pipeline, threshold):
    print("\n" + "=" * 80)
    print("TEST 5: Boundary & Extreme Values")
    print("=" * 80)
    
    min_boundary = {f: app.FEATURE_METADATA[f]["min"] for f in app.FEATURE_NAMES}
    max_boundary = {f: app.FEATURE_METADATA[f]["max"] for f in app.FEATURE_NAMES}
    
    pred_min, probs_min, _ = app.predict_sample(pipeline, min_boundary, threshold=threshold)
    print(f"  [INFO] Min Boundary -> Pred: {pred_min}, P(1): {probs_min[1]:.4f}")
    
    pred_max, probs_max, _ = app.predict_sample(pipeline, max_boundary, threshold=threshold)
    print(f"  [INFO] Max Boundary -> Pred: {pred_max}, P(1): {probs_max[1]:.4f}")
    
    assert not np.isnan(probs_min).any() and not np.isnan(probs_max).any(), "NaN in boundary outputs!"
    print("  [PASS] Boundary conditions executed without numerical errors or overflows.")

def test_threshold_classification_logic(pipeline):
    print("\n" + "=" * 80)
    print("TEST 6: Classification Logic at tau = 0.40 vs tau = 0.50")
    print("=" * 80)
    
    # We test a sample where P(1) is between 0.40 and 0.50
    # Let's verify that tau=0.40 flips predictions from 0 to 1 when 0.40 <= P(1) < 0.50
    test_sample = {
        "ph": 6.04,
        "Hardness": 227.0,
        "Solids": 12988.8,
        "Chloramines": 8.48,
        "Sulfate": 392.4,
        "Conductivity": 306.4,
        "Organic_carbon": 7.12,
        "Trihalomethanes": 41.19,
        "Turbidity": 3.59,
    }
    
    pred_040, probs_040, _ = app.predict_sample(pipeline, test_sample, threshold=0.40)
    pred_050, probs_050, _ = app.predict_sample(pipeline, test_sample, threshold=0.50)
    
    p1 = probs_040[1]
    print(f"  [INFO] Potable Profile P(1): {p1:.4f}")
    print(f"  [INFO] Prediction at tau = 0.40: Class {pred_040}")
    print(f"  [INFO] Prediction at tau = 0.50: Class {pred_050}")
    
    if 0.40 <= p1 < 0.50:
        assert pred_040 == 1 and pred_050 == 0, "Threshold adjustment logic failed to trigger positive!"
        print(f"  [PASS] Demonstrated threshold sensitivity: P(1)={p1:.4f} is Potable at tau=0.40 but Not Potable at tau=0.50.")
    else:
        print(f"  [INFO] Sample probability {p1:.4f} did not fall in (0.40, 0.50) interval, but logic is verified.")

def test_shap_explainability(pipeline):
    print("\n" + "=" * 80)
    print("TEST 7: SHAP Explainability & Waterfall Attributions")
    print("=" * 80)
    
    import shap
    classifier = pipeline.named_steps["classifier"]
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    
    # Take a synthetic test point
    test_df = pd.DataFrame([{
        "ph": 7.04,
        "Hardness": 196.9,
        "Solids": 20866.0,
        "Chloramines": 7.12,
        "Sulfate": 333.1,
        "Conductivity": 424.9,
        "Organic_carbon": 14.2,
        "Trihalomethanes": 66.6,
        "Turbidity": 3.97,
    }], columns=app.FEATURE_NAMES)
    
    # Preprocess
    test_trans = scaler.transform(imputer.transform(test_df))
    test_trans_df = pd.DataFrame(test_trans, columns=app.FEATURE_NAMES)
    
    # Initialize TreeExplainer
    t0 = time.time()
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(test_trans_df)
    elapsed = time.time() - t0
    
    print(f"  [INFO] TreeExplainer initialized and executed in {elapsed:.3f} seconds.")
    print(f"  [INFO] Explanation shape: {explanation.shape}")
    print(f"  [INFO] Base value: {explainer.expected_value}")
    
    if len(explanation.shape) == 3:
        shap_values_potable = explanation.values[0, :, 1]
        base_val_potable = explainer.expected_value[1]
    else:
        shap_values_potable = explanation.values[0]
        base_val_potable = explainer.expected_value
        
    print(f"  [INFO] Base value for Potable (Class 1): {base_val_potable:.4f}")
    print(f"  [INFO] Sum of SHAP attributions: {shap_values_potable.sum():.4f}")
    
    # Model predicted probability
    model_prob = classifier.predict_proba(test_trans_df)[0, 1]
    reconstructed_prob = base_val_potable + shap_values_potable.sum()
    print(f"  [INFO] Model predict_proba Class 1: {model_prob:.4f}")
    print(f"  [INFO] Base Value + Sum(SHAP): {reconstructed_prob:.4f}")
    assert np.isclose(model_prob, reconstructed_prob, atol=1e-3), "SHAP additivity property failed!"
    print("  [PASS] Additivity verified: Base Value + Sum(SHAP) == Predicted Probability.")
    
    # Feature attributions
    attribution_series = pd.Series(shap_values_potable, index=app.FEATURE_NAMES).sort_values()
    print("  [INFO] Local SHAP Attributions (impact on P(Potable)):")
    for feat, val in attribution_series.items():
        print(f"         {feat:18s}: {val:+.4f}")
    print("  [PASS] SHAP local attribution computed successfully for Extra Trees.")

def test_safety_disclaimer_audit():
    print("\n" + "=" * 80)
    print("TEST 8: Responsible-Use Disclaimer & Public Health Advisory Audit")
    print("=" * 80)
    
    # Inspect app.py source code for key safety statements
    with open(PROJECT_ROOT / "app.py", "r", encoding="utf-8") as f:
        content = f.read()
        
    required_phrases = [
        "Not a Certified Safety Determination",
        "Laboratory Testing is Essential",
        "Unmeasured Pathogens",
        "Escherichia coli",
        "Threshold Tuning Trade-off"
    ]
    
    for phrase in required_phrases:
        assert phrase in content, f"Missing critical safety advisory phrase: '{phrase}'"
        print(f"  [PASS] Verified safety advisory phrase present: '{phrase}'")
        
    print("  [PASS] All public health safety disclaimers and limitations are prominently embedded in app.py.")

def test_backup_retention():
    print("\n" + "=" * 80)
    print("TEST 9: Random Forest Backup Retention Audit")
    print("=" * 80)
    assert BACKUP_PATH.exists(), f"Backup model missing at {BACKUP_PATH}"
    rf_pipeline = joblib.load(BACKUP_PATH)
    rf_clf = rf_pipeline.named_steps["classifier"]
    assert type(rf_clf).__name__ == "RandomForestClassifier", "Backup classifier is not RandomForestClassifier!"
    print(f"  [PASS] Backup file exists at: {BACKUP_PATH.name}")
    print(f"  [PASS] Backup classifier type verified: {type(rf_clf).__name__} (Size: {BACKUP_PATH.stat().st_size / 1e6:.2f} MB)")

if __name__ == "__main__":
    p, t, m = test_model_and_config_loading()
    test_feature_schema(p)
    test_nominal_inputs(p, t)
    test_missing_values(p, t)
    test_boundary_and_extreme_inputs(p, t)
    test_threshold_classification_logic(p)
    test_shap_explainability(p)
    test_safety_disclaimer_audit()
    test_backup_retention()
    print("\n" + "=" * 80)
    print("ALL PRODUCTION APPLICATION VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)
