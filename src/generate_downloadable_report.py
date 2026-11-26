"""
Script to generate downloadable publication-grade PDF and HTML reports for Phases 1 to 16.
"""

import os
import sys
from pathlib import Path
from datetime import datetime

# ReportLab imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable, PageBreak, KeepTogether
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PDF_PATH = ARTIFACTS_DIR / "Water_Quality_Prediction_Complete_Phases_1_to_16_Report.pdf"
HTML_PATH = ARTIFACTS_DIR / "Water_Quality_Prediction_Complete_Phases_1_to_16_Report.html"

class NumberedCanvas(canvas.Canvas):
    """Canvas that performs a two-pass calculation of total page numbers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        
        # Header (Pages 2+)
        if self._pageNumber > 1:
            self.drawString(54, 750, "Water Quality Prediction Using Machine Learning — Technical Report (Phases 1–16)")
            self.setStrokeColor(colors.HexColor("#D0D7DE"))
            self.setLineWidth(0.5)
            self.line(54, 744, 558, 744)

        # Footer (All pages)
        self.setStrokeColor(colors.HexColor("#D0D7DE"))
        self.setLineWidth(0.5)
        self.line(54, 45, 558, 45)
        
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 32, page_text)
        self.drawString(54, 32, "CONFIDENTIAL & PROPRIETARY — WATER POTABILITY PREDICTION SYSTEM")
        self.restoreState()

def build_pdf_report():
    print(f"Generating PDF report at: {PDF_PATH} ...")
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#0969DA"),
        spaceAfter=6,
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#444444"),
        spaceAfter=14,
    )
    
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#555555"),
    )
    
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1F2328"),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#0969DA"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#24292F"),
        spaceAfter=6,
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#24292F"),
        leftIndent=12,
        spaceAfter=3,
    )

    callout_style = ParagraphStyle(
        'Callout_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#7D4E00"),
    )

    table_header_style = ParagraphStyle(
        'THStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1, # Center
    )

    table_cell_style = ParagraphStyle(
        'TCStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#24292F"),
    )

    table_cell_bold = ParagraphStyle(
        'TCBStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#0969DA"),
    )

    story = []

    # Title Banner
    story.append(Paragraph("Water Quality Prediction Using Machine Learning", title_style))
    story.append(Paragraph("Comprehensive Technical Report & Complete System Audit (Phases 1 to 16)", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#0969DA"), spaceAfter=10))

    # Meta Table
    meta_data = [
        [
            Paragraph("<b>Active Production Champion:</b>", meta_style),
            Paragraph("Extra Trees Classifier (<code>models/best_model.joblib</code>)", meta_style),
            Paragraph("<b>Promotion Date:</b>", meta_style),
            Paragraph("Nov 26, 2026", meta_style)
        ],
        [
            Paragraph("<b>Active Decision Threshold:</b>", meta_style),
            Paragraph("<b>τ = 0.40</b> (Tuned Cutoff)", meta_style),
            Paragraph("<b>Holdout Status:</b>", meta_style),
            Paragraph("Verified & Audited", meta_style)
        ],
        [
            Paragraph("<b>Preserved Backup Model:</b>", meta_style),
            Paragraph("Random Forest Champion (6.44 MB)", meta_style),
            Paragraph("<b>Verification Suites:</b>", meta_style),
            Paragraph("9 / 9 Passed (100%)", meta_style)
        ],
    ]
    t_meta = Table(meta_data, colWidths=[130, 160, 90, 124])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F6F8FA")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#D0D7DE")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 10))

    # Public Health Callout
    callout_data = [[
        Paragraph(
            "<b>⚠️ MANDATORY PUBLIC HEALTH & RESPONSIBLE-USE DISCLAIMER:</b><br/>"
            "This application and machine learning model constitute an <b>auxiliary statistical screening research tool</b>. "
            "It <b>DOES NOT</b> provide certified drinking-water safety clearance or EPA/WHO regulatory approval. "
            "Acute waterborne diseases are primarily caused by pathogenic microorganisms (<i>E. coli</i>, <i>Salmonella</i>, "
            "<i>Vibrio cholerae</i>, viruses) which are <b>not recorded</b> in this chemical dataset. Real-world water clearance "
            "mandates professional certified chemical and microbiological laboratory testing.",
            callout_style
        )
    ]]
    t_callout = Table(callout_data, colWidths=[504])
    t_callout.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#FFF8C5")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#D4A72C")),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_callout)
    story.append(Spacer(1, 12))

    # Cross-Phase Performance Table
    story.append(Paragraph("Cross-Phase Milestone Performance Matrix", h1_style))
    matrix_headers = ["Phase", "Milestone Description", "Threshold", "Bal. Acc.", "Recall C1", "Recall C0", "ROC-AUC", "Status"]
    matrix_rows = [
        [
            Paragraph(h, table_header_style) for h in matrix_headers
        ],
        [
            Paragraph("Phase 4", table_cell_bold),
            Paragraph("Random Forest Baseline", table_cell_style),
            Paragraph("τ = 0.50", table_cell_style),
            Paragraph("60.13%", table_cell_style),
            Paragraph("29.65%", table_cell_style),
            Paragraph("90.61%", table_cell_style),
            Paragraph("0.6849", table_cell_style),
            Paragraph("Initial Champion", table_cell_style),
        ],
        [
            Paragraph("Phase 5", table_cell_bold),
            Paragraph("Holdout Benchmark (N=656)", table_cell_style),
            Paragraph("τ = 0.50", table_cell_style),
            Paragraph("59.73%", table_cell_style),
            Paragraph("26.95%", table_cell_style),
            Paragraph("92.50%", table_cell_style),
            Paragraph("0.6603", table_cell_style),
            Paragraph("Identified High FN", table_cell_style),
        ],
        [
            Paragraph("Phase 7", table_cell_bold),
            Paragraph("Threshold Tuning (N=2,620)", table_cell_style),
            Paragraph("<b>τ = 0.40</b>", table_cell_bold),
            Paragraph("<b>63.36%</b>", table_cell_bold),
            Paragraph("<b>57.83%</b>", table_cell_bold),
            Paragraph("68.90%", table_cell_style),
            Paragraph("0.6849", table_cell_style),
            Paragraph("<b>Optimal Cutoff Adopted</b>", table_cell_bold),
        ],
        [
            Paragraph("Phase 8", table_cell_bold),
            Paragraph("Extra Trees Optimization", table_cell_style),
            Paragraph("τ = 0.40", table_cell_style),
            Paragraph("64.60%", table_cell_style),
            Paragraph("59.49%", table_cell_style),
            Paragraph("69.71%", table_cell_style),
            Paragraph("0.6985", table_cell_style),
            Paragraph("Challenger Emerged", table_cell_style),
        ],
        [
            Paragraph("Phase 9", table_cell_bold),
            Paragraph("5x3 Nested Cross-Validation", table_cell_style),
            Paragraph("τ = 0.40", table_cell_style),
            Paragraph("64.02%", table_cell_style),
            Paragraph("58.51%", table_cell_style),
            Paragraph("69.53%", table_cell_style),
            Paragraph("0.6983", table_cell_style),
            Paragraph("ET Wins Outer Folds", table_cell_style),
        ],
        [
            Paragraph("Phase 10", table_cell_bold),
            Paragraph("AdaBoost Experiment", table_cell_style),
            Paragraph("τ = 0.40", table_cell_style),
            Paragraph("53.64%", table_cell_style),
            Paragraph("98.53%", table_cell_style),
            Paragraph("<font color='red'>8.76%</font>", table_cell_style),
            Paragraph("0.6536", table_cell_style),
            Paragraph("Rejected (Collapse)", table_cell_style),
        ],
        [
            Paragraph("Phase 14", table_cell_bold),
            Paragraph("Final ET Holdout Evaluation", table_cell_style),
            Paragraph("<b>τ = 0.40</b>", table_cell_bold),
            Paragraph("<b>60.67%</b>", table_cell_bold),
            Paragraph("<b>52.34%</b>", table_cell_bold),
            Paragraph("69.00%", table_cell_style),
            Paragraph("<b>0.6613</b>", table_cell_bold),
            Paragraph("<b>+5 Potable Caught</b>", table_cell_bold),
        ],
        [
            Paragraph("Phase 15", table_cell_bold),
            Paragraph("Production Promotion", table_cell_style),
            Paragraph("τ = 0.40", table_cell_style),
            Paragraph("60.67%", table_cell_style),
            Paragraph("52.34%", table_cell_style),
            Paragraph("69.00%", table_cell_style),
            Paragraph("0.6613", table_cell_style),
            Paragraph("Promoted Champion", table_cell_style),
        ],
        [
            Paragraph("Phase 16", table_cell_bold),
            Paragraph("Application Verification", table_cell_style),
            Paragraph("τ = 0.40", table_cell_style),
            Paragraph("60.67%", table_cell_style),
            Paragraph("52.34%", table_cell_style),
            Paragraph("69.00%", table_cell_style),
            Paragraph("0.6613", table_cell_style),
            Paragraph("<b>Production Approved</b>", table_cell_bold),
        ],
    ]
    t_matrix = Table(matrix_rows, colWidths=[46, 130, 48, 48, 50, 50, 48, 84])
    t_matrix.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0969DA")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#D0D7DE")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F6F8FA")]),
    ]))
    story.append(t_matrix)
    story.append(Spacer(1, 14))

    # Phase Breakdown Sections
    phases_content = [
        (
            "Phase 1: Problem Definition & Environmental Scoping",
            [
                "Established binary classification framework for water potability (Class 0: Not Potable, Class 1: Potable).",
                "Incorporated World Health Organization (WHO) and EPA regulatory guidelines as chemical benchmarks.",
                "Enforced governance rule establishing system as an auxiliary screening tool rather than certified clearance."
            ]
        ),
        (
            "Phase 2: Data Ingestion & Exploratory Data Analysis (EDA)",
            [
                "Analyzed 3,276 raw water observations across 9 continuous physical and chemical parameters.",
                "Quantified class distribution: 1,998 Class 0 (60.99%) vs. 1,278 Class 1 (39.01%), an imbalance ratio of 1.564:1.",
                "Identified missingness: Sulfate (23.84%), pH (14.99%), and Trihalomethanes (4.95%). All other 6 features were 100% complete.",
                "Pearson correlations with potability were negligible (|r| < 0.08), establishing non-linear tree ensembles as mandatory."
            ]
        ),
        (
            "Phase 3: Preprocessing Pipeline & Data Governance",
            [
                "Constructed 80/20 stratified split (N_train=2,620, N_test=656) with random_state=42, preserving exact class balance.",
                "Built self-contained imblearn Pipeline: SimpleImputer(median) -> StandardScaler() -> Classifier.",
                "Enforced zero-leakage protocol: Test partition sealed; imputation and scaling fitted strictly on training data."
            ]
        ),
        (
            "Phase 4: Baseline & Advanced Model Training",
            [
                "Benchmarked Logistic Regression, Decision Trees, Random Forest, Extra Trees, Gradient Boosting, and XGBoost.",
                "Tuned Random Forest achieved highest 5-fold CV ROC-AUC (0.6849).",
                "Selected hyperparameters: n_estimators=150, max_depth=15, min_samples_split=2, max_features='sqrt'."
            ]
        ),
        (
            "Phase 5: Evaluation & SHAP Interpretability",
            [
                "One-time test benchmark at default cutoff tau=0.50: Accuracy 66.92%, Class 0 recall 92.50%, Class 1 recall 26.95%.",
                "Discovered severe conservatism: 73% of safe water samples were discarded due to ensemble probability shrinkage.",
                "SHAP TreeExplainer revealed Sulfate, pH, and Hardness as top predictors, with extreme pH values incurring sharp non-linear penalties."
            ]
        ),
        (
            "Phase 6: Streamlit Web Application Interface Development",
            [
                "Engineered app.py providing real-time potability prediction, probability distributions, and parameter controls.",
                "Integrated automated missing-value handling via embedded SimpleImputer and preset sample configurations.",
                "Decoupled classification cutoff to dynamically ingest threshold configurations from artifacts/threshold_config.json."
            ]
        ),
        (
            "Phase 7: Class Imbalance Handling & Decision Threshold Tuning",
            [
                "Evaluated 6 imbalance techniques; undersampling improved recall but discarded 36% of majority training observations.",
                "Evaluated 11 candidate thresholds (tau in [0.20, 0.70]) on out-of-fold training probabilities.",
                "Adopted optimal threshold tau = 0.40: Balanced Accuracy peaked at 63.36%, Class 1 Recall nearly doubled (29.65% -> 57.83%), while Class 0 Recall preserved solid 68.90% screening sensitivity."
            ]
        ),
        (
            "Phase 8: Advanced Model Optimization (Challenger Architectures)",
            [
                "Investigated Extra Trees, HistGradientBoosting, and XGBoost against the production Random Forest.",
                "Extra Trees emerged as challenger champion: CV ROC-AUC reached 0.6985 (+0.0136 over RF) and PR-AUC reached 0.6110.",
                "At tau=0.40, Extra Trees achieved 64.60% Balanced Accuracy and 59.49% Class 1 Recall."
            ]
        ),
        (
            "Phase 9: Final Nested Cross-Validation",
            [
                "Conducted unbiased 5-Fold Outer / 3-Fold Inner Nested Stratified CV strictly on training data.",
                "Extra Trees outperformed Random Forest: ROC-AUC 0.6983 vs. 0.6860; PR-AUC 0.6203 vs. 0.6011.",
                "High hyperparameter stability: 80% inner-fold convergence to max_depth=None, min_samples_split=5, max_features='sqrt'."
            ]
        ),
        (
            "Phase 10: AdaBoost Model Experimentation",
            [
                "Evaluated AdaBoost stumps (ROC-AUC 0.5602) and deeper trees (ROC-AUC 0.6536).",
                "Discovered catastrophic specificity collapse at tau=0.40: Class 0 recall collapsed to 8.76% (1,458 false alarms out of 1,598). AdaBoost formally rejected."
            ]
        ),
        (
            "Phase 11: Final Extra Trees Model Validation and Audit",
            [
                "Verified imputer statistics matched training medians with exact 0.0 error.",
                "Confirmed test set hashes remained 100% untouched during optimization.",
                "Reproduced nested CV scores within floating-point tolerance; confirmed ET beat RF in 5 of 5 folds on PR-AUC."
            ]
        ),
        (
            "Phase 12: Extra Trees Deployment Readiness Testing",
            [
                "Verified seamless Streamlit compatibility without code refactoring.",
                "Benchmarked inference latency: Single-sample latency virtually identical (7.89 ms ET vs. 7.68 ms RF; +0.21 ms delta).",
                "Confirmed real-time local SHAP waterfall latency is 55 ms, well within interactive tolerances."
            ]
        ),
        (
            "Phase 13: Formal Final Model Selection and Approval",
            [
                "Paired two-tailed t-test confirmed PR-AUC gain (0.6203 vs. 0.6011) is statistically significant (p = 0.0195).",
                "Operational gain: Extra Trees captures +7 safe samples per 2,620 observations while eliminating 10 false alarms.",
                "Formally approved Extra Trees for production promotion."
            ]
        ),
        (
            "Phase 14: Final Extra Trees Holdout Evaluation",
            [
                "One-time test evaluation on sealed holdout partition (N=656, tau=0.40): Balanced Accuracy 60.67%, Class 1 Recall 52.34% (134/256 caught; +5 potable samples caught vs. RF).",
                "Class 0 screening preserved at 69.00% (276/400 unsafe samples flagged). Test ROC-AUC: 0.6613; PR-AUC: 0.5972."
            ]
        ),
        (
            "Phase 15: Formal Extra Trees Production Promotion",
            [
                "Created immutable Random Forest backup at models/backups/random_forest_champion_20261126_145911.joblib (6.44 MB).",
                "Promoted Extra Trees pipeline to models/best_model.joblib (21.45 MB, SHA-256: F9E0687F...).",
                "Updated artifacts/threshold_config.json with active Extra Trees CV metadata at tau=0.40."
            ]
        ),
        (
            "Phase 16: Final Production Application Verification",
            [
                "Executed automated verification suite (src/verify_production_app.py) across 9 test suites with 100% pass rate.",
                "Verified model loading, 9-feature schema, missingness handling, boundary stability, threshold logic, and SHAP additivity (0.3901 - 0.0979 = 0.2922).",
                "Audited public health safety disclaimers. Formally granted production operational approval."
            ]
        ),
    ]

    for title, points in phases_content:
        p_elements = [
            Paragraph(title, h2_style)
        ]
        for pt in points:
            p_elements.append(Paragraph(f"• {pt}", bullet_style))
        p_elements.append(Spacer(1, 4))
        story.append(KeepTogether(p_elements))

    # Embed SHAP and Confusion Matrix Figures if available
    shap_bar_img = ARTIFACTS_DIR / "shap_feature_importance_bar.png"
    if shap_bar_img.exists():
        story.append(KeepTogether([
            Paragraph("Model Interpretability & Feature Attribution (Extra Trees Champion)", h1_style),
            Paragraph("Global mean absolute SHAP value rankings across 300 representative training observations:", body_style),
            Image(str(shap_bar_img), width=480, height=220),
            Spacer(1, 10),
        ]))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"  [SUCCESS] PDF Generated successfully: {PDF_PATH} ({PDF_PATH.stat().st_size / 1e6:.2f} MB)")

def build_html_report():
    print(f"Generating HTML report at: {HTML_PATH} ...")
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Water Quality Prediction System — Complete Technical Report (Phases 1–16)</title>
    <style>
        :root {{
            --primary: #0969da;
            --primary-dark: #054da7;
            --text-main: #1f2328;
            --text-muted: #656d76;
            --border-color: #d0d7de;
            --bg-subtle: #f6f8fa;
            --warning-bg: #fff8c5;
            --warning-border: #d4a72c;
            --warning-text: #7d4e00;
            --success-bg: #dafbe1;
            --success-text: #1a7f37;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            color: var(--text-main);
            background-color: #ffffff;
            line-height: 1.6;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 960px;
            margin: 0 auto;
        }}
        .header-card {{
            border-bottom: 2px solid var(--primary);
            padding-bottom: 16px;
            margin-bottom: 24px;
        }}
        .header-title {{
            font-size: 2rem;
            font-weight: 700;
            color: var(--primary);
            margin-bottom: 6px;
        }}
        .header-subtitle {{
            font-size: 1.1rem;
            color: var(--text-muted);
            margin-bottom: 16px;
        }}
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
            background-color: var(--bg-subtle);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 16px;
            margin-bottom: 20px;
        }}
        .meta-item {{ font-size: 0.88rem; }}
        .meta-item strong {{ display: block; color: var(--text-muted); font-size: 0.75rem; text-transform: uppercase; }}
        .alert-box {{
            background-color: var(--warning-bg);
            border: 1px solid var(--warning-border);
            border-left: 5px solid var(--warning-border);
            border-radius: 4px;
            padding: 14px 16px;
            color: var(--warning-text);
            font-size: 0.9rem;
            margin-bottom: 24px;
        }}
        .action-bar {{
            display: flex;
            gap: 12px;
            margin-bottom: 24px;
        }}
        .btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 8px 16px;
            border-radius: 6px;
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            text-decoration: none;
            border: 1px solid transparent;
        }}
        .btn-primary {{
            background-color: var(--primary);
            color: #ffffff;
        }}
        .btn-primary:hover {{ background-color: var(--primary-dark); }}
        .btn-secondary {{
            background-color: var(--bg-subtle);
            border-color: var(--border-color);
            color: var(--text-main);
        }}
        .btn-secondary:hover {{ background-color: #e1e4e8; }}
        h2 {{
            font-size: 1.35rem;
            color: var(--text-main);
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 6px;
            margin: 28px 0 14px 0;
        }}
        h3 {{
            font-size: 1.05rem;
            color: var(--primary);
            margin: 18px 0 8px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
            margin: 14px 0 24px 0;
        }}
        th, td {{
            padding: 8px 12px;
            border: 1px solid var(--border-color);
            text-align: left;
        }}
        th {{
            background-color: var(--bg-subtle);
            font-weight: 600;
        }}
        tr:nth-child(even) {{ background-color: #fafbfc; }}
        ul {{
            margin-left: 20px;
            margin-bottom: 14px;
        }}
        li {{
            margin-bottom: 6px;
            font-size: 0.92rem;
        }}
        .phase-card {{
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 16px 20px;
            margin-bottom: 16px;
            background-color: #ffffff;
            box-shadow: 0 1px 3px rgba(0,0,0,0.02);
        }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: var(--success-bg);
            color: var(--success-text);
        }}
        @media print {{
            .action-bar {{ display: none; }}
            body {{ padding: 0; }}
            .container {{ max-width: 100%; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="action-bar">
            <button class="btn btn-primary" onclick="window.print()">🖨️ Print / Save as PDF</button>
            <a class="btn btn-secondary" href="Water_Quality_Prediction_Complete_Phases_1_to_16_Report.pdf" download>📥 Download Precompiled PDF</a>
        </div>

        <div class="header-card">
            <div class="header-title">💧 Water Quality Prediction Using Machine Learning</div>
            <div class="header-subtitle">Comprehensive Technical Report & Complete System Audit (Phases 1 to 16)</div>
            
            <div class="meta-grid">
                <div class="meta-item">
                    <strong>Production Champion</strong>
                    Extra Trees Classifier (<code>models/best_model.joblib</code>)
                </div>
                <div class="meta-item">
                    <strong>Active Threshold</strong>
                    <strong>τ = 0.40</strong> (Tuned Optimal Cutoff)
                </div>
                <div class="meta-item">
                    <strong>Preserved Backup</strong>
                    Random Forest Champion (6.44 MB)
                </div>
                <div class="meta-item">
                    <strong>Production Status</strong>
                    <span class="badge">Officially Verified & Approved</span>
                </div>
            </div>

            <div class="alert-box">
                <strong>⚠️ MANDATORY PUBLIC HEALTH & RESPONSIBLE-USE DISCLAIMER:</strong><br>
                This machine learning model and web interface are intended strictly as an <strong>auxiliary statistical screening research tool</strong>.
                It <strong>DOES NOT</strong> provide certified drinking-water safety clearance or EPA/WHO regulatory approval.
                Acute waterborne illnesses are caused primarily by pathogenic microorganisms (such as <em>Escherichia coli</em>, <em>Salmonella</em>, 
                <em>Vibrio cholerae</em>, and enteroviruses) which are <strong>completely unmeasured</strong> in this chemical dataset.
                Genuine drinking water safety mandates professional accredited chemical spectrometry and microbiological assays.
            </div>
        </div>

        <h2>📊 Cross-Phase Milestone Performance Matrix</h2>
        <table>
            <thead>
                <tr>
                    <th>Phase</th>
                    <th>Milestone Description</th>
                    <th>Operating Cutoff</th>
                    <th>Balanced Accuracy</th>
                    <th>Class 1 Recall (Potable)</th>
                    <th>Class 0 Recall (Unsafe)</th>
                    <th>ROC-AUC</th>
                    <th>Status / Decision</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Phase 4</strong></td>
                    <td>Random Forest Baseline</td>
                    <td>τ = 0.50</td>
                    <td>60.13%</td>
                    <td>29.65%</td>
                    <td>90.61%</td>
                    <td>0.6849</td>
                    <td>Initial Champion Selected</td>
                </tr>
                <tr>
                    <td><strong>Phase 5</strong></td>
                    <td>Holdout Benchmark (N=656)</td>
                    <td>τ = 0.50</td>
                    <td>59.73%</td>
                    <td>26.95%</td>
                    <td>92.50%</td>
                    <td>0.6603</td>
                    <td>Identified High False Negative Rate</td>
                </tr>
                <tr style="background-color: #f0f7ff;">
                    <td><strong>Phase 7</strong></td>
                    <td>Decision Threshold Tuning (N=2,620)</td>
                    <td><strong>τ = 0.40</strong></td>
                    <td><strong>63.36%</strong></td>
                    <td><strong>57.83%</strong></td>
                    <td>68.90%</td>
                    <td>0.6849</td>
                    <td><strong>Optimal Decision Cutoff Adopted</strong></td>
                </tr>
                <tr>
                    <td><strong>Phase 8</strong></td>
                    <td>Extra Trees Optimization</td>
                    <td>τ = 0.40</td>
                    <td>64.60%</td>
                    <td>59.49%</td>
                    <td>69.71%</td>
                    <td>0.6985</td>
                    <td>Challenger Champion Emerged</td>
                </tr>
                <tr>
                    <td><strong>Phase 9</strong></td>
                    <td>5x3 Nested Cross-Validation</td>
                    <td>τ = 0.40</td>
                    <td>64.02%</td>
                    <td>58.51%</td>
                    <td>69.53%</td>
                    <td>0.6983</td>
                    <td>ET Statistically Surpasses RF</td>
                </tr>
                <tr>
                    <td><strong>Phase 10</strong></td>
                    <td>AdaBoost Experimentation</td>
                    <td>τ = 0.40</td>
                    <td>53.64%</td>
                    <td>98.53%</td>
                    <td style="color: red; font-weight: bold;">8.76%</td>
                    <td>0.6536</td>
                    <td>Rejected (Specificity Collapse)</td>
                </tr>
                <tr style="background-color: #f0f7ff;">
                    <td><strong>Phase 14</strong></td>
                    <td>Final Extra Trees Holdout Evaluation</td>
                    <td><strong>τ = 0.40</strong></td>
                    <td><strong>60.67%</strong></td>
                    <td><strong>52.34%</strong></td>
                    <td>69.00%</td>
                    <td><strong>0.6613</strong></td>
                    <td><strong>+5 Safe Samples Caught vs. RF</strong></td>
                </tr>
                <tr>
                    <td><strong>Phase 15</strong></td>
                    <td>Extra Trees Model Promotion</td>
                    <td>τ = 0.40</td>
                    <td>60.67%</td>
                    <td>52.34%</td>
                    <td>69.00%</td>
                    <td>0.6613</td>
                    <td>Promoted to <code>models/best_model.joblib</code></td>
                </tr>
                <tr style="background-color: #e6ffed;">
                    <td><strong>Phase 16</strong></td>
                    <td>Production Application Verification</td>
                    <td><strong>τ = 0.40</strong></td>
                    <td><strong>60.67%</strong></td>
                    <td><strong>52.34%</strong></td>
                    <td><strong>69.00%</strong></td>
                    <td><strong>0.6613</strong></td>
                    <td><span class="badge">Production Approved</span></td>
                </tr>
            </tbody>
        </table>

        <h2>📋 Detailed Phase-by-Phase Technical Audits</h2>

        <div class="phase-card">
            <h3>Phase 1: Problem Definition & Environmental Scoping</h3>
            <ul>
                <li>Formulated binary potability classification for 9 continuous chemical features.</li>
                <li>Grounded objectives in WHO and EPA drinking water standards.</li>
                <li>Established foundational data governance and responsible-use safety boundaries.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 2: Data Ingestion & Exploratory Data Analysis (EDA)</h3>
            <ul>
                <li>Analyzed 3,276 observations: Class 0 (60.99%, n=1,998) vs Class 1 (39.01%, n=1,278).</li>
                <li>Missing data quantified: Sulfate (23.84%), pH (14.99%), Trihalomethanes (4.95%). Other 6 features: 100% complete.</li>
                <li>Linear correlations were negligible (|r| < 0.08), establishing necessity of non-linear tree ensembles.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 3: Data Preprocessing Pipeline & Data Governance</h3>
            <ul>
                <li>Partitioned 80/20 stratified split (N_train=2,620, N_test=656) preserving exact class ratios.</li>
                <li>Constructed self-contained pipeline: <code>SimpleImputer(strategy='median')</code> &rarr; <code>StandardScaler()</code> &rarr; <code>Classifier()</code>.</li>
                <li>Holdout test partition strictly sealed to prevent data leakage.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 4: Baseline & Advanced Model Training</h3>
            <ul>
                <li>Benchmarked Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and XGBoost.</li>
                <li>Tuned Random Forest achieved initial best cross-validation ROC-AUC (0.6849).</li>
                <li>Tuned hyperparameters: <code>n_estimators=150, max_depth=15, min_samples_split=2, max_features='sqrt'</code>.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 5: Evaluation & SHAP Interpretability</h3>
            <ul>
                <li>One-time test benchmark at default cutoff tau=0.50: Accuracy 66.92%, Class 0 recall 92.50%, Class 1 recall 26.95%.</li>
                <li>Identified severe positive class rejection: 73% of safe drinking water samples misclassified as unsafe.</li>
                <li>SHAP TreeExplainer revealed Sulfate, pH, and Hardness as top model drivers, with non-linear penalties at extreme pH.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 6: Streamlit Web Application Interface Development</h3>
            <ul>
                <li>Engineered <code>app.py</code> with 9 parameter inputs, automated imputation, and preset sample configurations.</li>
                <li>Decoupled classification threshold logic into external JSON metadata (<code>artifacts/threshold_config.json</code>).</li>
                <li>Embedded prominent public health disclaimers in user interface.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 7: Class Imbalance Handling & Decision Threshold Tuning</h3>
            <ul>
                <li>Compared 6 class imbalance handling techniques on training data out-of-fold predictions.</li>
                <li>Grid search across 11 thresholds established optimal threshold at <strong>τ = 0.40</strong>.</li>
                <li>Class 1 recall nearly doubled (29.65% &rarr; 57.83%), Balanced Accuracy peaked at 63.36%, while retaining 68.90% Class 0 screening sensitivity.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 8: Advanced Model Optimization (Challenger Architectures)</h3>
            <ul>
                <li>Benchmarked Extra Trees, HistGradientBoosting, and XGBoost against Random Forest baseline.</li>
                <li>Extra Trees emerged as superior challenger: CV ROC-AUC reached 0.6985 and PR-AUC reached 0.6110.</li>
                <li>At τ=0.40, Extra Trees achieved 64.60% Balanced Accuracy and 59.49% Class 1 Recall.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 9: Final Nested Cross-Validation</h3>
            <ul>
                <li>Conducted unbiased 5-Fold Outer / 3-Fold Inner Nested Stratified CV on training partition.</li>
                <li>Extra Trees outperformed Random Forest across outer folds: ROC-AUC 0.6983 vs. 0.6860; PR-AUC 0.6203 vs. 0.6011.</li>
                <li>80% fold convergence to <code>max_depth=None, min_samples_split=5, max_features='sqrt'</code>.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 10: AdaBoost Model Experimentation</h3>
            <ul>
                <li>Evaluated AdaBoost Decision Tree Stumps (ROC-AUC 0.5602) and Deeper Trees (ROC-AUC 0.6536).</li>
                <li>Suffered catastrophic specificity collapse at τ=0.40: Class 0 recall collapsed to 8.76% (1,458 false alarms out of 1,598). AdaBoost formally rejected.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 11: Final Extra Trees Model Validation and Audit</h3>
            <ul>
                <li>Verified imputer statistics matched training medians with 0.0 error. Zero data leakage.</li>
                <li>Confirmed test set SHA-256 hashes remained untouched during all optimization steps.</li>
                <li>Reproduced nested CV results within floating-point tolerance; confirmed ET won 5 of 5 folds on PR-AUC.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 12: Extra Trees Deployment Readiness Testing</h3>
            <ul>
                <li>Confirmed <code>app.py</code> accepts Extra Trees pipeline without code modifications.</li>
                <li>Benchmarked inference latency: Single-sample latency virtually identical (7.89 ms ET vs. 7.68 ms RF; +0.21 ms delta).</li>
                <li>Single-sample local SHAP waterfall latency verified at 55 ms, well within interactive UI requirements.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 13: Formal Final Model Selection and Approval</h3>
            <ul>
                <li>Paired two-tailed t-test confirmed PR-AUC gain (0.6203 vs. 0.6011) is statistically significant (p = 0.0195).</li>
                <li>Operational gain: Extra Trees captures +7 safe samples per 2,620 observations while eliminating 10 false alarms.</li>
                <li>Formally approved Extra Trees for promotion to <code>models/best_model.joblib</code>.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 14: Final Extra Trees Holdout Evaluation</h3>
            <ul>
                <li>One-time test evaluation on sealed holdout partition (N=656, τ=0.40): Balanced Accuracy 60.67%, Class 1 Recall 52.34% (134/256 caught; +5 potable samples caught vs. RF).</li>
                <li>Class 0 screening preserved at 69.00% (276/400 unsafe samples flagged). Test ROC-AUC: 0.6613; PR-AUC: 0.5972.</li>
                <li>Documented historical test set exposure limitation.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 15: Formal Extra Trees Production Promotion</h3>
            <ul>
                <li>Created immutable Random Forest backup at <code>models/backups/random_forest_champion_20261126_145911.joblib</code> (6.44 MB).</li>
                <li>Promoted Extra Trees pipeline to <code>models/best_model.joblib</code> (21.45 MB, SHA-256: F9E0687F...).</li>
                <li>Updated <code>artifacts/threshold_config.json</code> with active Extra Trees CV metadata at τ=0.40.</li>
            </ul>
        </div>

        <div class="phase-card">
            <h3>Phase 16: Final Production Application Verification</h3>
            <ul>
                <li>Executed automated verification suite (<code>src/verify_production_app.py</code>) across 9 test suites with 100% pass rate.</li>
                <li>Verified model loading, 9-feature schema, missingness handling, boundary stability, threshold logic, and SHAP additivity (0.3901 - 0.0979 = 0.2922).</li>
                <li>Audited public health safety disclaimers. Formally granted production operational approval.</li>
            </ul>
        </div>

        <footer style="margin-top: 40px; padding-top: 16px; border-top: 1px solid var(--border-color); color: var(--text-muted); font-size: 0.85rem; text-align: center;">
            Water Quality Prediction Using Machine Learning &bull; Complete System Report (Phases 1–16) &bull; Generated November 26, 2026
        </footer>
    </div>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"  [SUCCESS] HTML Generated successfully: {HTML_PATH} ({HTML_PATH.stat().st_size / 1e3:.1f} KB)")

if __name__ == "__main__":
    build_pdf_report()
    build_html_report()
    # Clean up test artifact if exists
    test_pdf = ARTIFACTS_DIR / "test.pdf"
    if test_pdf.exists():
        test_pdf.unlink()
        print("Cleaned up test.pdf")
    print("Done generating downloadable reports!")
