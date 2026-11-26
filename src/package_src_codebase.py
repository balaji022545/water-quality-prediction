"""
Script to package the src directory into:
1. A downloadable ZIP archive (artifacts/src_folder_complete.zip)
2. A single comprehensive readable Markdown document (artifacts/src_complete_codebase_readable.md)
3. A standalone interactive HTML code viewer (artifacts/src_complete_codebase_readable.html)
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BRAIN_DIR = Path(r"C:\Users\balaj\.gemini\antigravity\brain\5bdddebf-5b19-49c3-b309-99328b19e218")

ZIP_PATH = ARTIFACTS_DIR / "src_folder_complete.zip"
MD_PATH = ARTIFACTS_DIR / "src_complete_codebase_readable.md"
HTML_PATH = ARTIFACTS_DIR / "src_complete_codebase_readable.html"

# Order files logically by pipeline / execution phase
ORDERED_FILES = [
    "__init__.py",
    "utils.py",
    "data_ingestion.py",
    "data_preprocessing.py",
    "model_training.py",
    "model_evaluation.py",
    "model_explainability.py",
    "threshold_tuning.py",
    "class_imbalance.py",
    "advanced_model_optimization.py",
    "final_model_validation.py",
    "adaboost_experiment.py",
    "final_holdout_evaluation.py",
    "promote_model.py",
    "verify_production_app.py",
    "generate_downloadable_report.py",
]

MODULE_METADATA = {
    "__init__.py": {
        "title": "Package Initialization",
        "phase": "System Architecture",
        "summary": "Initializes the src module package and exports core package constants."
    },
    "utils.py": {
        "title": "Utility Functions & Configuration Helpers",
        "phase": "Cross-Cutting Utilities",
        "summary": "Common utility functions for directory verification, threshold configuration loading, and safe fallback handling."
    },
    "data_ingestion.py": {
        "title": "Data Ingestion & Integrity Audit",
        "phase": "Phase 2 (EDA & Ingestion)",
        "summary": "Loads raw water_potability.csv, audits missing values, schema types, shape, and performs initial sanity checks."
    },
    "data_preprocessing.py": {
        "title": "Stratified Data Preprocessing Pipeline",
        "phase": "Phase 3 (Preprocessing)",
        "summary": "Performs 80/20 stratified splitting and builds leakage-free median imputation and standard scaling transformers."
    },
    "model_training.py": {
        "title": "Baseline & Advanced Model Training",
        "phase": "Phase 4 (Model Training)",
        "summary": "Trains multiple classifiers (RF, GB, DT, Logistic Regression) using 5-Fold Stratified CV and hyperparameter grid tuning."
    },
    "model_evaluation.py": {
        "title": "Model Evaluation & Diagnostic Curves",
        "phase": "Phase 5 (Evaluation)",
        "summary": "Computes comprehensive evaluation metrics, ROC-AUC, PR-AUC, confusion matrices, and calibration diagnostics."
    },
    "model_explainability.py": {
        "title": "SHAP Explainability & Feature Interpretability",
        "phase": "Phase 5 (Interpretability)",
        "summary": "Computes TreeExplainer Shapley values, generates beeswarm plots, feature importance bar charts, and local waterfall explanations."
    },
    "threshold_tuning.py": {
        "title": "Classification Threshold Optimization",
        "phase": "Phase 7 (Threshold Tuning)",
        "summary": "Evaluates candidate probability decision thresholds on training out-of-fold predictions to optimize Balanced Accuracy and recall."
    },
    "class_imbalance.py": {
        "title": "Class Imbalance Experimentation",
        "phase": "Phase 7 (Class Imbalance)",
        "summary": "Compares 6 resampling and algorithmic imbalance methods: Oversampling, Undersampling, SMOTE, Class Weights, and Balanced Subsampling."
    },
    "advanced_model_optimization.py": {
        "title": "Advanced Model Optimization & Challenger Exploration",
        "phase": "Phase 8 (Advanced Optimization)",
        "summary": "Optimizes high-capacity tree architectures (Extra Trees, HistGradientBoosting, XGBoost) using 5-Fold CV on training data."
    },
    "final_model_validation.py": {
        "title": "Nested Cross-Validation & Model Selection",
        "phase": "Phase 9 (Final Validation)",
        "summary": "Executes 5-Fold Outer / 3-Fold Inner Nested Stratified CV to evaluate generalization without hyperparameter selection optimism."
    },
    "adaboost_experiment.py": {
        "title": "AdaBoost Algorithm Experimentation",
        "phase": "Phase 10 (AdaBoost Study)",
        "summary": "Benchmarks AdaBoost stumps vs. deeper trees; investigates probability calibration and specificity behavior at reduced thresholds."
    },
    "final_holdout_evaluation.py": {
        "title": "Final Extra Trees Holdout Evaluation",
        "phase": "Phase 14 (Holdout Evaluation)",
        "summary": "Executes one-time evaluation of the selected Extra Trees champion on the 20% holdout test partition at threshold 0.40."
    },
    "promote_model.py": {
        "title": "Production Model Promotion & Backup Automation",
        "phase": "Phase 15 (Model Promotion)",
        "summary": "Creates timestamped Random Forest backups, verifies Extra Trees schema, promotes pipeline to best_model.joblib, and updates threshold config."
    },
    "verify_production_app.py": {
        "title": "Production Application Verification Suite",
        "phase": "Phase 16 (App Verification)",
        "summary": "Automated 9-test verification suite validating model loading, schema, missingness handling, threshold logic, and SHAP additivity."
    },
    "generate_downloadable_report.py": {
        "title": "Downloadable Report Generator (PDF & HTML)",
        "phase": "Reporting & Documentation",
        "summary": "Compiles publication-grade PDF and standalone HTML executive reports for Phases 1 to 16 using ReportLab and HTML5."
    },
}

def create_zip_archive():
    print(f"Creating ZIP archive at: {ZIP_PATH} ...")
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zipf:
        for py_file in SRC_DIR.glob("*.py"):
            zipf.write(py_file, arcname=f"src/{py_file.name}")
    print(f"  [SUCCESS] ZIP created: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e3:.1f} KB)")

def create_readable_markdown():
    print(f"Creating master readable markdown at: {MD_PATH} ...")
    
    total_lines = 0
    file_stats = []
    
    for fname in ORDERED_FILES:
        fpath = SRC_DIR / fname
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                lines = f.readlines()
                lcount = len(lines)
                total_lines += lcount
                file_stats.append((fname, lcount, fpath.stat().st_size))

    md_lines = []
    md_lines.append("# Water Quality Prediction: Complete Source Codebase (`src/`)")
    md_lines.append(f"**Generated:** {datetime.now().strftime('%B %d, %Y')} | **Total Files:** {len(file_stats)} | **Total Lines of Python:** {total_lines:,}\n")
    md_lines.append("This document compiles the complete, un-truncated source code for all modules inside the `src/` directory of the Water Quality Prediction project.\n")
    md_lines.append("---\n")
    
    # Architecture Overview
    md_lines.append("## 🏗️ 1. Codebase Architecture & Module Summary\n")
    md_lines.append("| # | File Name | Phase / Role | Lines | Size | Purpose |")
    md_lines.append("|---|---|---|---:|---:|---|")
    for idx, (fname, lcount, size) in enumerate(file_stats, start=1):
        meta = MODULE_METADATA.get(fname, {"phase": "General", "summary": "Python module"})
        md_lines.append(f"| {idx} | [`{fname}`](#{fname.replace('.', '').replace('_', '-')}) | **{meta['phase']}** | {lcount:,} | {size/1e3:.1f} KB | {meta['summary']} |")
    md_lines.append("\n---\n")

    # Dependency Flow
    md_lines.append("## 🔄 2. Pipeline Execution & Dependency Flow\n")
    md_lines.append("```mermaid")
    md_lines.append("flowchart TD")
    md_lines.append("    DI[data_ingestion.py] --> DP[data_preprocessing.py]")
    md_lines.append("    DP --> MT[model_training.py]")
    md_lines.append("    MT --> ME[model_evaluation.py]")
    md_lines.append("    ME --> MX[model_explainability.py]")
    md_lines.append("    DP --> TT[threshold_tuning.py]")
    md_lines.append("    DP --> CI[class_imbalance.py]")
    md_lines.append("    DP --> AMO[advanced_model_optimization.py]")
    md_lines.append("    AMO --> FMV[final_model_validation.py]")
    md_lines.append("    DP --> ABE[adaboost_experiment.py]")
    md_lines.append("    FMV --> FHE[final_holdout_evaluation.py]")
    md_lines.append("    FHE --> PM[promote_model.py]")
    md_lines.append("    PM --> VPA[verify_production_app.py]")
    md_lines.append("    VPA --> GDR[generate_downloadable_report.py]")
    md_lines.append("```\n")
    md_lines.append("---\n")

    # Complete Code Listings
    md_lines.append("## 📄 3. Complete Source Code Listings\n")

    for fname in ORDERED_FILES:
        fpath = SRC_DIR / fname
        if not fpath.exists():
            continue
            
        with open(fpath, "r", encoding="utf-8") as f:
            code_text = f.read()

        meta = MODULE_METADATA.get(fname, {"title": fname, "phase": "Source Module", "summary": ""})
        anchor = fname.replace('.', '').replace('_', '-')
        
        md_lines.append(f"<a id='{anchor}'></a>")
        md_lines.append(f"### 📂 `{fname}` — {meta['title']}")
        md_lines.append(f"**Pipeline Role:** {meta['phase']}  ")
        md_lines.append(f"**Summary:** {meta['summary']}  ")
        md_lines.append(f"**Path:** `src/{fname}` ({len(code_text.splitlines())} lines, {fpath.stat().st_size / 1e3:.1f} KB)\n")
        md_lines.append("```python")
        md_lines.append(code_text)
        md_lines.append("```\n")
        md_lines.append("[▲ Back to Architecture Table](#1-codebase-architecture--module-summary)\n")
        md_lines.append("---\n")

    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"  [SUCCESS] Markdown created: {MD_PATH} ({MD_PATH.stat().st_size / 1e3:.1f} KB)")

def create_readable_html():
    print(f"Creating master readable HTML viewer at: {HTML_PATH} ...")
    
    file_sections = []
    nav_links = []
    
    for fname in ORDERED_FILES:
        fpath = SRC_DIR / fname
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            code_text = f.read()
            
        meta = MODULE_METADATA.get(fname, {"title": fname, "phase": "Source", "summary": ""})
        line_count = len(code_text.splitlines())
        size_kb = fpath.stat().st_size / 1e3
        
        escaped_code = (
            code_text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        
        anchor = fname.replace('.', '_')
        nav_links.append(f"""
            <a href="#{anchor}" class="nav-item">
                <span class="nav-fname">{fname}</span>
                <span class="nav-meta">{line_count} lines &bull; {meta['phase']}</span>
            </a>
        """)
        
        file_sections.append(f"""
        <section id="{anchor}" class="file-card">
            <div class="file-header">
                <div>
                    <h2 class="file-title">src/{fname}</h2>
                    <div class="file-subtitle">{meta['title']} &bull; <strong>{meta['phase']}</strong></div>
                </div>
                <div class="file-badges">
                    <span class="badge badge-lines">{line_count} lines</span>
                    <span class="badge badge-size">{size_kb:.1f} KB</span>
                </div>
            </div>
            <p class="file-desc">{meta['summary']}</p>
            <div class="code-container">
                <button class="copy-btn" onclick="copyCode('{anchor}_code')">📋 Copy</button>
                <pre><code id="{anchor}_code" class="python">{escaped_code}</code></pre>
            </div>
        </section>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Water Quality Prediction — Complete Source Codebase (src/)</title>
    <style>
        :root {{
            --primary: #0969da;
            --primary-dark: #054da7;
            --text-main: #1f2328;
            --text-muted: #656d76;
            --border-color: #d0d7de;
            --bg-body: #f6f8fa;
            --bg-card: #ffffff;
            --bg-code: #1e1e1e;
            --text-code: #d4d4d4;
            --sidebar-width: 320px;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
            color: var(--text-main);
            background-color: var(--bg-body);
            line-height: 1.5;
            display: flex;
            min-height: 100vh;
        }}
        /* Sidebar Navigation */
        .sidebar {{
            width: var(--sidebar-width);
            background-color: #ffffff;
            border-right: 1px solid var(--border-color);
            position: fixed;
            top: 0;
            bottom: 0;
            left: 0;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            z-index: 10;
        }}
        .sidebar-header {{
            padding: 16px;
            border-bottom: 1px solid var(--border-color);
            background-color: #f6f8fa;
        }}
        .sidebar-title {{
            font-size: 1rem;
            font-weight: 700;
            color: var(--primary);
            margin-bottom: 4px;
        }}
        .sidebar-subtitle {{
            font-size: 0.78rem;
            color: var(--text-muted);
        }}
        .nav-list {{
            list-style: none;
            padding: 8px 0;
            flex-grow: 1;
        }}
        .nav-item {{
            display: block;
            padding: 8px 16px;
            text-decoration: none;
            color: var(--text-main);
            border-left: 3px solid transparent;
            font-size: 0.82rem;
            transition: all 0.15s ease;
        }}
        .nav-item:hover {{
            background-color: #f3f4f6;
            border-left-color: var(--primary);
            color: var(--primary);
        }}
        .nav-fname {{
            font-weight: 600;
            font-family: monospace;
            display: block;
        }}
        .nav-meta {{
            font-size: 0.72rem;
            color: var(--text-muted);
            display: block;
        }}
        .sidebar-footer {{
            padding: 12px 16px;
            border-top: 1px solid var(--border-color);
            background-color: #f6f8fa;
        }}
        .btn-zip {{
            display: block;
            text-align: center;
            background-color: var(--primary);
            color: white;
            padding: 8px 12px;
            border-radius: 6px;
            text-decoration: none;
            font-size: 0.85rem;
            font-weight: 600;
        }}
        .btn-zip:hover {{ background-color: var(--primary-dark); }}

        /* Main Content */
        .content {{
            margin-left: var(--sidebar-width);
            flex-grow: 1;
            padding: 32px 40px;
            max-width: 1100px;
        }}
        .banner {{
            background-color: #ffffff;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 24px;
            margin-bottom: 28px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.02);
        }}
        .banner h1 {{
            font-size: 1.8rem;
            color: var(--primary);
            margin-bottom: 6px;
        }}
        .banner p {{
            color: var(--text-muted);
            font-size: 0.95rem;
            margin-bottom: 16px;
        }}
        .btn-group {{
            display: flex;
            gap: 10px;
        }}
        .btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 8px 16px;
            border-radius: 6px;
            font-size: 0.88rem;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            border: 1px solid transparent;
        }}
        .btn-main {{ background-color: var(--primary); color: white; }}
        .btn-sec {{ background-color: #ffffff; border-color: var(--border-color); color: var(--text-main); }}
        .btn-sec:hover {{ background-color: #f3f4f6; }}

        .file-card {{
            background-color: #ffffff;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            margin-bottom: 24px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
        }}
        .file-header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            padding: 16px 20px 10px 20px;
            background-color: #ffffff;
            border-bottom: 1px solid var(--border-color);
        }}
        .file-title {{
            font-size: 1.15rem;
            font-family: monospace;
            color: var(--primary);
            margin-bottom: 2px;
        }}
        .file-subtitle {{
            font-size: 0.82rem;
            color: var(--text-muted);
        }}
        .file-badges {{
            display: flex;
            gap: 6px;
        }}
        .badge {{
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .badge-lines {{ background-color: #e8f4fd; color: #0969da; }}
        .badge-size {{ background-color: #f3f4f6; color: #57606a; }}
        .file-desc {{
            padding: 10px 20px;
            font-size: 0.85rem;
            color: #57606a;
            background-color: #fcfcfc;
            border-bottom: 1px solid var(--border-color);
        }}
        .code-container {{
            position: relative;
            background-color: var(--bg-code);
        }}
        .copy-btn {{
            position: absolute;
            top: 8px;
            right: 8px;
            background-color: rgba(255,255,255,0.15);
            color: #ffffff;
            border: none;
            border-radius: 4px;
            padding: 4px 8px;
            font-size: 0.75rem;
            cursor: pointer;
            transition: background-color 0.2s;
        }}
        .copy-btn:hover {{ background-color: rgba(255,255,255,0.3); }}
        pre {{
            margin: 0;
            padding: 16px;
            overflow-x: auto;
            max-height: 550px;
        }}
        code {{
            font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
            font-size: 0.82rem;
            color: var(--text-code);
            line-height: 1.45;
        }}
    </style>
    <script>
        function copyCode(id) {{
            const codeEl = document.getElementById(id);
            navigator.clipboard.writeText(codeEl.innerText).then(() => {{
                alert("Code copied to clipboard!");
            }});
        }}
    </script>
</head>
<body>
    <div class="sidebar">
        <div class="sidebar-header">
            <div class="sidebar-title">📁 src/ Codebase</div>
            <div class="sidebar-subtitle">16 Python Modules &bull; Complete System</div>
        </div>
        <div class="nav-list">
            {"".join(nav_links)}
        </div>
        <div class="sidebar-footer">
            <a href="src_folder_complete.zip" class="btn-zip" download>📥 Download src.zip</a>
        </div>
    </div>

    <div class="content">
        <div class="banner">
            <h1>Water Quality Prediction — Complete Source Code</h1>
            <p>Unified, full-length readable code viewer and downloadable archive containing all 16 Python modules powering the system.</p>
            <div class="btn-group">
                <a href="src_folder_complete.zip" class="btn btn-main" download>📥 Download src_folder_complete.zip</a>
                <a href="src_complete_codebase_readable.md" class="btn btn-sec">📄 View as Markdown (.md)</a>
            </div>
        </div>

        {"".join(file_sections)}
    </div>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"  [SUCCESS] HTML created: {HTML_PATH} ({HTML_PATH.stat().st_size / 1e3:.1f} KB)")

def copy_to_brain():
    if BRAIN_DIR.exists():
        print(f"Copying files to brain artifact directory at: {BRAIN_DIR} ...")
        shutil.copy2(ZIP_PATH, BRAIN_DIR / "src_folder_complete.zip")
        shutil.copy2(MD_PATH, BRAIN_DIR / "src_complete_codebase_readable.md")
        shutil.copy2(HTML_PATH, BRAIN_DIR / "src_complete_codebase_readable.html")
        print("  [SUCCESS] Copied to brain directory.")

if __name__ == "__main__":
    create_zip_archive()
    create_readable_markdown()
    create_readable_html()
    copy_to_brain()
    print("Done packaging src codebase!")
