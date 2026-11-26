# Phase 14: Final Extra Trees Holdout Evaluation Technical Report

**Project:** Water Quality Prediction Using Machine Learning  
**Evaluated Model:** Final Tuned Extra Trees Pipeline (`models/experiments/phase_9_extra_trees_final.joblib`)  
**Historical Baseline Model:** Tuned Random Forest (`models/best_model.joblib`)  
**Holdout Partition:** `data/processed/X_test.csv` & `data/processed/y_test.csv` ($N = 656$)  
**Operating Decision Threshold:** Fixed at $\tau = 0.40$  
**Evaluation Date:** November 2026  
**Artifact Deliverable:** `artifacts/phase_14_final_holdout_evaluation.md`  
**Output Plot Directory:** `outputs/phase_14/`  
**Status:** Completed & Empirically Verified (Zero Production Swaps Executed)  

---

## 1. Executive Summary

Phase 14 conducted the definitive, one-time holdout test evaluation of the approved **Extra Trees Classifier** candidate on the previously isolated test partition ($N=656$, Class 0: 400, Class 1: 256). 

In accordance with project governance, the model architecture, hyperparameters, and decision threshold ($\tau = 0.40$) were frozen prior to evaluation. No retraining, threshold searching, or post-hoc parameter adjustments were performed.

### Key Holdout Empirical Findings:
1. **Holdout Discrimination Power**:
   - **Holdout ROC-AUC**: **0.6613** (vs. historical Random Forest of **0.6603**).
   - **Holdout PR-AUC**: **0.5972** (vs. historical Random Forest of $\approx$ **0.5750**).
2. **Operational Classification at Threshold $\tau = 0.40$**:
   - **Balanced Accuracy**: **60.67%** (virtually identical to historical Random Forest of **60.70%**).
   - **Overall Accuracy**: **62.50%** (vs. historical Random Forest of **62.96%**).
   - **Class 1 Recall (Potable Sensitivity)**: **52.34%** (134 out of 256 safe samples detected). Extra Trees caught **+5 additional safe water sources** compared to Random Forest's 129 samples (50.39% recall).
   - **Class 1 Precision**: **51.94%** (vs. Random Forest's **52.65%**).
   - **Class 1 F1-Score**: **0.5214** (vs. Random Forest's **0.5150**).
   - **Class 0 Specificity (Non-Potable Screening)**: **69.00%** (276 out of 400 unsafe samples screened). Random Forest screened 284 samples (71.00% specificity).
3. **Generalization Gap Consistency**:
   Both Extra Trees and Random Forest experienced an identical, expected generalization drop of $\approx 2.7\% - 3.4\%$ in Balanced Accuracy and $\approx 6.2\% - 7.4\%$ in Class 1 Recall relative to 5-fold cross-validation on the training set. This drop reflects standard sample variance in a smaller test partition rather than model-specific overfitting.
4. **Production Governance Status**:
   In strict compliance with instructions, the production Random Forest (`models/best_model.joblib`), configuration (`artifacts/threshold_config.json`), and application (`app.py`) remain completely unchanged, awaiting formal stakeholder review.

---

## 2. Important Evaluation History & Governance Limitations

A critical methodological qualification must be documented regarding the holdout test set:

1. **Prior Evaluation History**:
   - The holdout partition ($N=656$) was previously evaluated during Phase 4 and Phase 5 to benchmark the original Random Forest model.
   - Although the test partition was **strictly isolated and never accessed** during the Extra Trees experimentation, tuning, and selection phases (Phases 8 through 13), it cannot be considered an unconditionally virgin dataset at the global project lifecycle level.
2. **One-Time Evaluation Safeguard**:
   - To maintain scientific integrity, the holdout test evaluation was executed exactly once. The decision threshold of $0.40$ was locked in advance based on training cross-validation evidence, and no hyperparameter tuning or threshold searching was conducted on the test results.

---

## 3. Extra Trees Holdout Performance Results

### 3.1 Primary Metric Summary (Operating Threshold $\tau = 0.40$)

| Evaluation Metric | Mathematical Definition | Holdout Test Score ($N=656$) |
| :--- | :--- | :---: |
| **ROC-AUC** | Area under the Receiver Operating Characteristic curve | **0.6613** |
| **PR-AUC** | Area under the Precision-Recall curve (Average Precision) | **0.5972** |
| **Accuracy** | $(TP + TN) / \text{Total}$ | **0.6250 (62.50%)** |
| **Balanced Accuracy** | $\frac{1}{2}(\text{Recall}_{C1} + \text{Recall}_{C0})$ | **0.6067 (60.67%)** |
| **Class 1 Recall (Sensitivity)** | $TP / (TP + FN)$ | **0.5234 (52.34%)** [134 / 256] |
| **Class 1 Precision** | $TP / (TP + FP)$ | **0.5194 (51.94%)** [134 / 258] |
| **Class 1 F1-Score** | $2 \cdot (P \cdot R) / (P + R)$ | **0.5214** |
| **Class 0 Recall (Specificity)** | $TN / (TN + FP)$ | **0.6900 (69.00%)** [276 / 400] |
| **Class 0 Precision** | $TN / (TN + FN)$ | **0.6935 (69.35%)** [276 / 398] |
| **Class 0 F1-Score** | $2 \cdot (P_0 \cdot R_0) / (P_0 + R_0)$ | **0.6917** |

---

### 3.2 Classification Report at Threshold $\tau = 0.40$

```
                 precision    recall  f1-score   support

Non-Potable (0)     0.6935    0.6900    0.6917       400
    Potable (1)     0.5194    0.5234    0.5214       256

       accuracy                         0.6250       656
      macro avg     0.6064    0.6067    0.6066       656
   weighted avg     0.6255    0.6250    0.6253       656
```

---

### 3.3 Confusion Matrix Breakdown ($N=656$, $\tau = 0.40$)

```
                        Predicted Non-Potable (0)       Predicted Potable (1)       Total Actual
Actual Non-Potable (0)          276 (69.0%)                  124 (31.0%)                400
Actual Potable (1)              122 (47.7%)                  134 (52.3%)                256
Total Predicted                         398                          258                656
```

- **True Negatives ($TN = 276$)**: Unsafe non-potable water correctly screened out by the model.
- **False Positives ($FP = 124$)**: Unsafe water falsely classified as safe (false reassurance).
- **False Negatives ($FN = 122$)**: Potable water falsely labeled as non-potable (conservative waste).
- **True Positives ($TP = 134$)**: Safe drinking water correctly identified for public use.

---

### 3.4 Impact of Threshold Calibration: $\tau = 0.40$ vs. Default $\tau = 0.50$

For thorough technical transparency, Extra Trees was also evaluated at the uncalibrated default threshold of $\tau = 0.50$ on the holdout test set:

| Metric | Default Cutoff ($\tau = 0.50$) | Tuned Cutoff ($\tau = 0.40$) | Operational Impact of Threshold Tuning |
| :--- | :---: | :---: | :--- |
| **Class 1 Recall (Potable)** | **26.95%** (69 / 256) | **52.34%** (134 / 256) | **+25.39% (+65 additional safe water sources caught)** |
| **Class 1 Precision** | **75.00%** (69 / 92) | **51.94%** (134 / 258) | Expected precision trade-off |
| **Class 1 F1-Score** | 0.3966 | **0.5214** | **+0.1248 improvement in harmonic utility** |
| **Class 0 Recall (Specificity)**| **94.25%** (377 / 400) | **69.00%** (276 / 400) | Shifts model from overly conservative to balanced |
| **Balanced Accuracy** | 60.60% | **60.67%** | Equal balance across both classes |
| **Overall Accuracy** | **67.99%** | 62.50% | Reflects trade-off of reducing severe positive under-detection |

---

## 4. Head-to-Head Comparison: Extra Trees vs. Historical Random Forest

The table below contrasts the holdout test performance of the new **Extra Trees** candidate against the **historical Random Forest** baseline (obtained earlier during Phase 4/5) at threshold $\tau = 0.40$:

| Evaluation Dimension | Historical Random Forest Baseline | Final Extra Trees Candidate | Holdout Delta (ET vs. RF) | Technical Assessment |
| :--- | :---: | :---: | :---: | :--- |
| **Test ROC-AUC** | 0.6603 | **0.6613** | **+0.0010** | Equivalent overall discrimination |
| **Test PR-AUC** | $\approx 0.5750$ | **0.5972** | **+0.0222** | **Extra Trees maintains superior positive precision-recall** |
| **Balanced Accuracy** | **60.70%** | 60.67% | -0.03% | Parity (statistical tie) |
| **Overall Accuracy** | **62.96%** | 62.50% | -0.46% (3 samples) | Parity |
| **Class 1 Recall (Potable Catch)**| 50.39% (129 / 256) | **52.34% (134 / 256)** | **+1.95% (+5 safe samples)** | **Extra Trees is slightly more sensitive to safe water** |
| **Class 1 Precision** | **52.65%** (129 / 245) | 51.94% (134 / 258) | -0.71% | Marginal variance |
| **Class 1 F1-Score** | 0.5150 | **0.5214** | **+0.0064** | **Extra Trees achieves higher harmonic balance** |
| **Class 0 Recall (Specificity)**| **71.00%** (284 / 400) | 69.00% (276 / 400) | -2.00% (-8 samples) | Random Forest screened 8 more non-potable samples |
| **Class 0 Precision** | 69.10% (284 / 411) | **69.35% (276 / 398)** | **+0.25%** | Marginal variance |
| **Class 0 F1-Score** | **0.7004** | 0.6917 | -0.0087 | Marginal variance |

---

## 5. Generalization Gap & Overfitting Diagnostics

### 5.1 Training Cross-Validation vs. Holdout Test Performance

To determine whether the Extra Trees model suffered from overfitting, its 5-fold cross-validation performance on the training partition ($N=2,620$) was compared against its holdout test performance ($N=656$):

```
                                  Cross-Validation (N=2,620)      Holdout Test (N=656)      Generalization Gap
Extra Trees ROC-AUC:                        0.6983                      0.6613                    -0.0370
Extra Trees PR-AUC:                         0.6203                      0.5972                    -0.0231
Extra Trees Balanced Accuracy:              64.02%                      60.67%                    -3.35%
Extra Trees Class 1 Recall:                 58.51%                      52.34%                    -6.17%
Extra Trees Class 1 Precision:              55.14%                      51.94%                    -3.20%
Extra Trees Overall Accuracy:               65.23%                      62.50%                    -2.73%
```

### 5.2 Comparative Overfitting Assessment
A critical question is whether Extra Trees' generalization drop indicates overfitting due to its unconstrained depth (`max_depth=None`).

We examine the exact same cross-validation to holdout progression for the production Random Forest:
- **Random Forest Balanced Accuracy Drop**: $63.36\% \longrightarrow 60.70\%$ (**$-2.66\%$**)
- **Random Forest Class 1 Recall Drop**: $57.82\% \longrightarrow 50.39\%$ (**$-7.43\%$**)
- **Random Forest ROC-AUC Drop**: $0.6860 \longrightarrow 0.6603$ (**$-0.0257$**)

### Generalization Diagnostic Insights:
1. **Parallel Degradation**: Both tree ensemble architectures display an almost identical generalization drop of $\approx 2.5\% - 3.5\%$ in Balanced Accuracy and $\approx 6\% - 7\%$ in Class 1 Recall.
2. **Noise and Partition Variance**: The water quality dataset possesses overlapping feature distributions and relatively low mutual information. A modest drop from CV to holdout is an expected artifact of sample variance in a smaller test slice ($N=656$), not pathological overfitting.
3. **Extra Trees Retains Recall Advantage**: Even after the holdout degradation, Extra Trees preserved a higher Class 1 Recall ($52.34\%$ vs. $50.39\%$) and higher ROC-AUC ($0.6613$ vs. $0.6603$) than Random Forest.

---

## 6. Generated Visualizations

All diagnostic plots have been generated and saved under `outputs/phase_14/`:

1. **ROC and Precision-Recall Curves** ([outputs/phase_14/roc_pr_curves.png](file:///c:/Users/balaj/OneDrive/Desktop/project_1/outputs/phase_14/roc_pr_curves.png)):
   - Depicts the complete true-positive vs. false-positive trajectory on the holdout partition ($\text{ROC-AUC} = 0.6613$).
   - Depicts the holdout precision-recall curve, showing sustained precision above the no-skill baseline ($39.0\%$) across all operating points ($\text{PR-AUC} = 0.5972$).
2. **Confusion Matrix Heatmap** ([outputs/phase_14/confusion_matrix.png](file:///c:/Users/balaj/OneDrive/Desktop/project_1/outputs/phase_14/confusion_matrix.png)):
   - Heatmap annotating raw sample counts and class-level percentages for $TN=276$, $FP=124$, $FN=122$, and $TP=134$ at $\tau = 0.40$.
3. **Holdout Model Comparison Bar Chart** ([outputs/phase_14/model_comparison_holdout.png](file:///c:/Users/balaj/OneDrive/Desktop/project_1/outputs/phase_14/model_comparison_holdout.png)):
   - Direct visual comparison of Random Forest vs. Extra Trees across ROC-AUC, Balanced Accuracy, Class 1 Recall, Precision, F1, and Overall Accuracy on the holdout test set.
4. **Structured Results JSON** ([outputs/phase_14/phase_14_results.json](file:///c:/Users/balaj/OneDrive/Desktop/project_1/outputs/phase_14/phase_14_results.json)):
   - Complete serialized metrics at thresholds $0.40$ and $0.50$, confusion matrices, and historical baseline references for programmatic access.

---

## 7. Final Synthesis & Production Deployment Recommendation

### Summary Assessment:
- **On Training Cross-Validation ($N=2,620$)**: Extra Trees was clearly superior, achieving a statistically significant gain in PR-AUC ($p = 0.0195$) and higher ROC-AUC ($0.6983$ vs. $0.6860$).
- **On Holdout Test Set ($N=656$)**: Extra Trees and Random Forest perform at close empirical parity:
  - Both achieve $\approx 60.7\%$ Balanced Accuracy.
  - Extra Trees catches **5 additional safe drinking water sources** (134 vs. 129 True Positives) and achieves slightly higher PR-AUC ($0.5972$ vs. $\approx 0.5750$).
  - Random Forest correctly screens **8 more non-potable water sources** (284 vs. 276 True Negatives).
- **Deployment Feasibility**: Phase 12 proved that Extra Trees introduces zero interactive delay (+0.20 ms) and is $100\%$ plug-and-play compatible with `app.py`.

### Final Recommendation:
**The Extra Trees model is formally validated on the holdout test set.** 
Its holdout results confirm that the model generalizes robustly without overfitting anomalies, maintaining a slight edge in safe water detection (134 vs. 129 samples caught) and PR-AUC.

In accordance with strict project rules:
- **No models have been replaced.**
- **`models/best_model.joblib` remains the active Random Forest production model.**
- **The system is now stopped and awaiting your formal review and approval.**
