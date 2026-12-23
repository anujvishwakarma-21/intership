"""AI-Based Student Performance Prediction & Academic Risk Analyzer.

Pure Python + Streamlit application using a Random Forest Classifier to predict
student placement_status (Placed / Not Placed) from six behavioral and prior
academic features while strictly excluding exam_score to prevent data leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_dataset.csv"

FEATURE_COLS = [
    "study_hours",
    "attendance",
    "sleep_hours",
    "internet_usage",
    "assignments_completed",
    "previous_score",
]
EXCLUDED_LEAKAGE_COLS = ["exam_score"]
TARGET_COL = "placement_status"
POSITIVE_LABEL = "Placed"
NEGATIVE_LABEL = "Not Placed"

# Enforce leakage guard at import time
assert "exam_score" not in FEATURE_COLS, "exam_score must NEVER be used as an input feature!"

FEATURE_META: Dict[str, Dict[str, object]] = {
    "study_hours": {
        "label": "Daily Study Hours",
        "unit": "hrs/day",
        "min": 0.5,
        "max": 10.0,
        "default": 5.5,
        "step": 0.1,
        "help": "Average focused self-study hours per day.",
    },
    "attendance": {
        "label": "Class Attendance",
        "unit": "%",
        "min": 40.0,
        "max": 100.0,
        "default": 80.0,
        "step": 0.5,
        "help": "Percentage of lectures and lab sessions attended.",
    },
    "sleep_hours": {
        "label": "Daily Sleep Duration",
        "unit": "hrs/day",
        "min": 3.5,
        "max": 10.0,
        "default": 7.2,
        "step": 0.1,
        "help": "Average hours of sleep per night (optimal ~7–8 hrs).",
    },
    "internet_usage": {
        "label": "Leisure Internet Usage",
        "unit": "hrs/day",
        "min": 0.5,
        "max": 10.0,
        "default": 3.0,
        "step": 0.1,
        "help": "Daily non-academic screen/internet consumption.",
    },
    "assignments_completed": {
        "label": "Assignments Completed",
        "unit": "/ 10",
        "min": 0,
        "max": 10,
        "default": 7,
        "step": 1,
        "help": "Total graded assignments submitted out of 10.",
    },
    "previous_score": {
        "label": "Previous Semester Score",
        "unit": "%",
        "min": 35.0,
        "max": 99.0,
        "default": 72.0,
        "step": 0.5,
        "help": "Aggregate percentage score in the previous term.",
    },
}

PALETTE = {
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "indigo": "#4F46E5",
    "placed": "#059669",
    "not_placed": "#DC2626",
    "moderate": "#D97706",
    "slate": "#475569",
    "ink": "#0F172A",
    "grid": "#E2E8F0",
    "bg_card": "#FFFFFF",
}

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update(
    {
        "axes.edgecolor": PALETTE["grid"],
        "axes.linewidth": 0.8,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# ---------------------------------------------------------------------------
# Page Configuration & Responsive Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Student Performance & Risk Analyzer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Layout & Typography */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
            border-right: 1px solid #334155;
        }
        [data-testid="stSidebar"] * {
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] code {
            background: rgba(255, 255, 255, 0.14) !important;
            color: #93C5FD !important;
            padding: 0.1rem 0.35rem;
            border-radius: 5px;
        }
        [data-testid="stSidebar"] .stRadio label {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            margin-bottom: 0.4rem;
            transition: all 0.2s ease;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(37, 99, 235, 0.25);
            border-color: rgba(96, 165, 250, 0.5);
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.14);
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.16);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.98rem;
            color: #DBEAFE;
            line-height: 1.5;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.95rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
        }

        /* KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1.25rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        .kpi-card.green { border-top-color: #059669; }
        .kpi-card.indigo { border-top-color: #4F46E5; }
        .kpi-card.amber { border-top-color: #D97706; }
        .kpi-card.red { border-top-color: #DC2626; }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.8rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.3rem;
        }

        /* Content Cards */
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.6rem 0;
        }
        .result-card {
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
            border: 1px solid #E2E8F0;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
        }
        .result-placed {
            background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
            border-left: 6px solid #059669;
        }
        .result-not-placed {
            background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 100%);
            border-left: 6px solid #DC2626;
        }
        .pill {
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .pill-low { background: #D1FAE5; color: #065F46; }
        .pill-mod { background: #FEF3C7; color: #92400E; }
        .pill-high { background: #FEE2E2; color: #991B1B; }

        /* Rec items */
        .rec-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin-bottom: 0.55rem;
            font-size: 0.9rem;
            color: #1E293B;
        }
        .rec-item.warn { border-left-color: #D97706; background: #FFFBEB; }
        .rec-item.danger { border-left-color: #DC2626; background: #FEF2F2; }
        .rec-item.good { border-left-color: #059669; background: #ECFDF5; }

        /* Responsive Buttons */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.65rem 1.2rem;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #1D4ED8 0%, #1E40AF 100%);
        }

        /* Notice Footer */
        .footer-note {
            text-align: center;
            color: #64748B;
            font-size: 0.82rem;
            border-top: 1px solid #E2E8F0;
            padding-top: 1rem;
            margin-top: 2rem;
        }

        /* Responsive Media Queries */
        @media (max-width: 1024px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .hero-banner {
                padding: 1.35rem 1.4rem;
            }
            .hero-banner h1 {
                font-size: 1.5rem;
            }
        }
        @media (max-width: 640px) {
            .kpi-grid {
                grid-template-columns: 1fr;
            }
            .block-container {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .hero-banner h1 {
                font-size: 1.28rem;
            }
            .kpi-value {
                font-size: 1.5rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data Loading, Quality Audit & Model Training
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_audit_data(path: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Load CSV, run quality checks (missing, duplicates, dtypes), and clean safely."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Keep student_dataset.csv in the same folder as app.py."
        )

    raw_df = pd.read_csv(csv_path)

    required_cols = FEATURE_COLS + [TARGET_COL]
    missing_required = [c for c in required_cols if c not in raw_df.columns]
    if missing_required:
        raise ValueError(f"Dataset is missing required columns: {missing_required}")

    raw_rows = len(raw_df)
    missing_per_col = raw_df.isna().sum().to_dict()
    total_missing = int(raw_df.isna().sum().sum())
    duplicate_rows = int(raw_df.duplicated().sum())
    raw_dtypes = {col: str(dtype) for col, dtype in raw_df.dtypes.items()}

    # Cleaning pipeline
    clean_df = raw_df.copy()
    type_issues = []

    for col in FEATURE_COLS + [c for c in EXCLUDED_LEAKAGE_COLS if c in clean_df.columns]:
        if not pd.api.types.is_numeric_dtype(clean_df[col]):
            type_issues.append(f"{col} ({clean_df[col].dtype} -> numeric)")
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

    if duplicate_rows > 0:
        clean_df = clean_df.drop_duplicates().reset_index(drop=True)

    # Normalize target string labels
    clean_df[TARGET_COL] = clean_df[TARGET_COL].astype(str).str.strip()
    clean_df = clean_df[clean_df[TARGET_COL].isin([POSITIVE_LABEL, NEGATIVE_LABEL])].copy()

    # Impute any numeric missing values with column median
    imputed_count = 0
    for col in FEATURE_COLS:
        n_na = int(clean_df[col].isna().sum())
        if n_na > 0:
            clean_df[col] = clean_df[col].fillna(clean_df[col].median())
            imputed_count += n_na

    if "assignments_completed" in clean_df.columns:
        clean_df["assignments_completed"] = clean_df["assignments_completed"].round().astype(int)

    clean_df = clean_df.reset_index(drop=True)

    audit = {
        "raw_rows": raw_rows,
        "clean_rows": len(clean_df),
        "columns_count": len(raw_df.columns),
        "total_missing": total_missing,
        "missing_per_col": missing_per_col,
        "duplicate_rows": duplicate_rows,
        "type_issues": type_issues,
        "imputed_count": imputed_count,
        "raw_dtypes": raw_dtypes,
        "clean_dtypes": {col: str(dtype) for col, dtype in clean_df.dtypes.items()},
        "has_exam_score": "exam_score" in raw_df.columns,
    }
    return raw_df, clean_df, audit


def assign_risk_tier(placed_prob: float) -> Tuple[str, str]:
    """Map placement probability to an academic risk tier and CSS badge class."""
    if placed_prob >= 0.70:
        return "Low Risk", "pill-low"
    if placed_prob >= 0.40:
        return "Moderate Risk", "pill-mod"
    return "High Risk", "pill-high"


@st.cache_resource(show_spinner=False)
def train_random_forest(df: pd.DataFrame) -> Dict[str, object]:
    """Train Random Forest Classifier with an 80:20 stratified train-test split."""
    assert "exam_score" not in FEATURE_COLS, "Data leakage detected: exam_score in features!"

    X = df[FEATURE_COLS].copy()
    y = (df[TARGET_COL] == POSITIVE_LABEL).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=[NEGATIVE_LABEL, POSITIVE_LABEL],
        output_dict=True,
        zero_division=0,
    )

    feature_importance_df = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLS,
                "label": [FEATURE_META[c]["label"] for c in FEATURE_COLS],
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Full dataset scored copy for risk overview & download
    all_probs = model.predict_proba(X)[:, 1]
    all_preds = np.where(model.predict(X) == 1, POSITIVE_LABEL, NEGATIVE_LABEL)
    risk_tiers = [assign_risk_tier(float(p))[0] for p in all_probs]

    scored_df = df.copy()
    scored_df["predicted_status"] = all_preds
    scored_df["placement_probability_pct"] = np.round(all_probs * 100, 2)
    scored_df["academic_risk_tier"] = risk_tiers

    # Benchmarks from Placed students for actionable advice
    placed_subset = df[df[TARGET_COL] == POSITIVE_LABEL]
    benchmarks = {col: float(placed_subset[col].median()) for col in FEATURE_COLS}

    return {
        "model": model,
        "X_train_len": len(X_train),
        "X_test_len": len(X_test),
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "cv_scores": cv_scores,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "report_dict": report_dict,
        "feature_importance": feature_importance_df,
        "scored_df": scored_df,
        "benchmarks": benchmarks,
    }


def generate_recommendations(inputs: Dict[str, float], benchmarks: Dict[str, float]) -> list[Tuple[str, str]]:
    """Build grounded, factor-by-factor recommendations vs Placed median benchmarks."""
    recs: list[Tuple[str, str]] = []

    if inputs["study_hours"] < benchmarks["study_hours"] - 0.8:
        recs.append(
            (
                "warn",
                f"<strong>Increase Study Hours:</strong> Current value is <b>{inputs['study_hours']:.1f} hrs/day</b>, "
                f"below the Placed cohort median (<b>{benchmarks['study_hours']:.1f} hrs/day</b>). "
                "Add focused daily blocks using spaced repetition.",
            )
        )
    else:
        recs.append(
            (
                "good",
                f"<strong>Strong Study Routine:</strong> <b>{inputs['study_hours']:.1f} hrs/day</b> meets or exceeds "
                f"the Placed median ({benchmarks['study_hours']:.1f} hrs/day).",
            )
        )

    if inputs["attendance"] < 75.0:
        recs.append(
            (
                "danger",
                f"<strong>Critical Attendance Risk:</strong> <b>{inputs['attendance']:.1f}%</b> is below the 75% "
                "academic benchmark (Placed median: "
                f"<b>{benchmarks['attendance']:.1f}%</b>). Prioritize attending lectures and labs consistently.",
            )
        )
    elif inputs["attendance"] < benchmarks["attendance"] - 4.0:
        recs.append(
            (
                "warn",
                f"<strong>Improve Attendance:</strong> <b>{inputs['attendance']:.1f}%</b> trails the Placed median "
                f"(<b>{benchmarks['attendance']:.1f}%</b>). Regular attendance strongly supports placement readiness.",
            )
        )

    if inputs["assignments_completed"] < 7:
        recs.append(
            (
                "warn",
                f"<strong>Complete Remaining Assignments:</strong> Only <b>{int(inputs['assignments_completed'])}/10</b> "
                f"submitted (Placed median: <b>{benchmarks['assignments_completed']:.0f}/10</b>). "
                "Consistent coursework builds practical readiness.",
            )
        )

    if inputs["internet_usage"] > benchmarks["internet_usage"] + 1.0:
        recs.append(
            (
                "warn",
                f"<strong>Reduce Leisure Screen Time:</strong> <b>{inputs['internet_usage']:.1f} hrs/day</b> is above "
                f"the Placed median (<b>{benchmarks['internet_usage']:.1f} hrs/day</b>). "
                "Reallocate 1–2 hrs/day to mock tests or project work.",
            )
        )

    if inputs["sleep_hours"] < 6.0 or inputs["sleep_hours"] > 9.0:
        recs.append(
            (
                "warn",
                f"<strong>Balance Sleep Schedule:</strong> <b>{inputs['sleep_hours']:.1f} hrs/day</b> falls outside "
                "the healthy 6.5–8.5 hr window that supports memory retention and focus.",
            )
        )

    if inputs["previous_score"] < benchmarks["previous_score"] - 5.0:
        recs.append(
            (
                "danger" if inputs["previous_score"] < 55 else "warn",
                f"<strong>Strengthen Core Fundamentals:</strong> Previous score is <b>{inputs['previous_score']:.1f}%</b> "
                f"(Placed median: <b>{benchmarks['previous_score']:.1f}%</b>). Schedule faculty mentoring on weak subjects.",
            )
        )

    return recs


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI-Based Student Performance Prediction & Academic Risk Analyzer</h1>
            <p>
                End-to-end machine learning dashboard powered by a <strong>Random Forest Classifier</strong>
                to forecast placement outcomes, quantify academic risk, and recommend targeted interventions.
            </p>
            <div class="badge-row">
                <span class="hero-badge">Random Forest Classification</span>
                <span class="hero-badge">80:20 Stratified Split</span>
                <span class="hero-badge">6 Validated Features</span>
                <span class="hero-badge">exam_score Excluded (No Leakage)</span>
                <span class="hero-badge">Pure Python + Streamlit</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview(df: pd.DataFrame, audit: Dict[str, object], artifacts: Dict[str, object]) -> None:
    scored_df: pd.DataFrame = artifacts["scored_df"]  # type: ignore[assignment]
    total_students = len(df)
    placed_count = int((df[TARGET_COL] == POSITIVE_LABEL).sum())
    placed_rate = placed_count / total_students * 100.0
    high_risk_count = int((scored_df["academic_risk_tier"] == "High Risk").sum())

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Students</div>
                <div class="kpi-value">{total_students:,}</div>
                <div class="kpi-sub">80% train ({artifacts['X_train_len']}) · 20% test ({artifacts['X_test_len']})</div>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">Placed Rate</div>
                <div class="kpi-value">{placed_rate:.1f}%</div>
                <div class="kpi-sub">{placed_count:,} Placed · {total_students - placed_count:,} Not Placed</div>
            </div>
            <div class="kpi-card indigo">
                <div class="kpi-label">Test Accuracy</div>
                <div class="kpi-value">{artifacts['accuracy'] * 100:.2f}%</div>
                <div class="kpi-sub">F1-Score: {artifacts['f1'] * 100:.2f}% · AUC: {artifacts['roc_auc']:.3f}</div>
            </div>
            <div class="kpi-card red">
                <div class="kpi-label">High-Risk Students</div>
                <div class="kpi-value">{high_risk_count:,}</div>
                <div class="kpi-sub">{high_risk_count / total_students * 100:.1f}% with placement prob. &lt; 40%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-card"><div class="section-title">Cohort Placement & Academic Risk Distribution</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))

        # Placement status count
        status_counts = df[TARGET_COL].value_counts().reindex([POSITIVE_LABEL, NEGATIVE_LABEL], fill_value=0)
        bars = axes[0].bar(
            status_counts.index,
            status_counts.values,
            color=[PALETTE["placed"], PALETTE["not_placed"]],
            width=0.55,
            edgecolor="none",
        )
        axes[0].set_title("Actual Placement Status", fontsize=10.5, fontweight="bold", pad=10)
        axes[0].set_ylabel("Students")
        axes[0].set_ylim(0, max(status_counts.values) * 1.2)
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", fontweight="bold", fontsize=9.5)
        sns.despine(ax=axes[0])

        # Risk tier distribution
        tier_order = ["Low Risk", "Moderate Risk", "High Risk"]
        tier_counts = scored_df["academic_risk_tier"].value_counts().reindex(tier_order, fill_value=0)
        bars2 = axes[1].bar(
            tier_order,
            tier_counts.values,
            color=[PALETTE["placed"], PALETTE["moderate"], PALETTE["not_placed"]],
            width=0.55,
            edgecolor="none",
        )
        axes[1].set_title("Predicted Risk Tiers (All Students)", fontsize=10.5, fontweight="bold", pad=10)
        axes[1].set_ylim(0, max(tier_counts.values) * 1.2)
        axes[1].tick_params(axis="x", labelsize=8.8)
        for bar in bars2:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 10, f"{int(h)}", ha="center", fontweight="bold", fontsize=9.5)
        sns.despine(ax=axes[1])

        fig.tight_layout(pad=1.5)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-card"><div class="section-title">Top Feature Importances (Random Forest)</div>', unsafe_allow_html=True)
        fi_df: pd.DataFrame = artifacts["feature_importance"]  # type: ignore[assignment]
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        plot_df = fi_df.sort_values("importance", ascending=True)
        ax.barh(plot_df["label"], plot_df["importance"] * 100, color=PALETTE["primary"], height=0.58)
        ax.set_xlabel("Relative Importance (%)")
        ax.set_xlim(0, plot_df["importance"].max() * 122)
        ax.set_title("Contribution to Placement Prediction", fontsize=10.5, fontweight="bold", pad=10)
        for idx, (_, row) in enumerate(plot_df.iterrows()):
            ax.text(row["importance"] * 100 + 0.4, idx, f"{row['importance'] * 100:.1f}%", va="center", fontsize=8.8, fontweight="bold")
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-title">Model Configuration & Leakage Guard</div>
                <ul style="margin:0; padding-left:1.2rem; color:#334155; font-size:0.92rem; line-height:1.75;">
                    <li><strong>Algorithm:</strong> Random Forest Classifier (200 trees, balanced class weights)</li>
                    <li><strong>Target Variable:</strong> <code>{TARGET_COL}</code> (<code>Placed</code> / <code>Not Placed</code>)</li>
                    <li><strong>Train-Test Split:</strong> 80% Train ({artifacts['X_train_len']} rows) / 20% Test ({artifacts['X_test_len']} rows), stratified</li>
                    <li><strong>Excluded Feature:</strong> <code>exam_score</code> strictly dropped to prevent target leakage</li>
                    <li><strong>5-Fold CV Accuracy:</strong> <b>{artifacts['cv_mean'] * 100:.2f}% ± {artifacts['cv_std'] * 100:.2f}%</b></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-title">Dataset Quality Audit Summary</div>
                <ul style="margin:0; padding-left:1.2rem; color:#334155; font-size:0.92rem; line-height:1.75;">
                    <li><strong>Missing Values:</strong> {audit['total_missing']} detected (imputed: {audit['imputed_count']})</li>
                    <li><strong>Duplicate Records:</strong> {audit['duplicate_rows']} detected</li>
                    <li><strong>Data Type Issues:</strong> {len(audit['type_issues'])} detected</li>
                    <li><strong>Active Input Features:</strong> {len(FEATURE_COLS)} numeric columns verified</li>
                    <li><strong>Source Status:</strong> Synthetic demo dataset (<code>seed=42</code>, reproducible)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_predict(df: pd.DataFrame, artifacts: Dict[str, object]) -> None:
    model: RandomForestClassifier = artifacts["model"]  # type: ignore[assignment]
    benchmarks: Dict[str, float] = artifacts["benchmarks"]  # type: ignore[assignment]

    st.markdown("### Individual Student Placement & Academic Risk Prediction")
    st.caption("Adjust the six validated input sliders below (exam_score is excluded) or pick a preset profile, then click **Predict Placement & Risk**.")

    # Initialize session state for sliders
    for col, meta in FEATURE_META.items():
        key = f"slider_{col}"
        if key not in st.session_state:
            st.session_state[key] = meta["default"]

    # Preset buttons
    p_cols = st.columns(4)
    if p_cols[0].button("🌟 High Performer", width="stretch"):
        presets = {"study_hours": 8.0, "attendance": 94.0, "sleep_hours": 7.5, "internet_usage": 2.0, "assignments_completed": 10, "previous_score": 89.0}
        for k, v in presets.items():
            st.session_state[f"slider_{k}"] = v
        st.rerun()
    if p_cols[1].button("⚖️ Borderline Student", width="stretch"):
        presets = {"study_hours": 4.5, "attendance": 76.0, "sleep_hours": 6.5, "internet_usage": 4.2, "assignments_completed": 6, "previous_score": 66.0}
        for k, v in presets.items():
            st.session_state[f"slider_{k}"] = v
        st.rerun()
    if p_cols[2].button("🚨 At-Risk Student", width="stretch"):
        presets = {"study_hours": 1.8, "attendance": 54.0, "sleep_hours": 5.0, "internet_usage": 7.8, "assignments_completed": 3, "previous_score": 47.0}
        for k, v in presets.items():
            st.session_state[f"slider_{k}"] = v
        st.rerun()
    if p_cols[3].button("↩️ Reset Defaults", width="stretch"):
        for k, meta in FEATURE_META.items():
            st.session_state[f"slider_{k}"] = meta["default"]
        st.session_state.pop("last_prediction", None)
        st.rerun()

    st.markdown("")
    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with left_col:
        st.markdown('<div class="section-card"><div class="section-title">Student Profile Inputs (6 Model Features)</div>', unsafe_allow_html=True)
        inputs: Dict[str, float] = {}

        ic1, ic2 = st.columns(2)
        ordered_cols = FEATURE_COLS
        for i, col in enumerate(ordered_cols):
            meta = FEATURE_META[col]
            target_container = ic1 if i % 2 == 0 else ic2
            with target_container:
                val = st.slider(
                    f"{meta['label']} ({meta['unit']})",
                    min_value=meta["min"],
                    max_value=meta["max"],
                    step=meta["step"],
                    help=str(meta["help"]),
                    key=f"slider_{col}",
                )
                inputs[col] = float(val)

        predict_clicked = st.button("🔍 Predict Placement & Risk", type="primary", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        # Compact comparison table vs Placed median
        compare_rows = []
        for col in FEATURE_COLS:
            compare_rows.append(
                {
                    "Feature": FEATURE_META[col]["label"],
                    "Student": f"{inputs[col]:.1f}" if col != "assignments_completed" else f"{int(inputs[col])}",
                    "Placed Median": f"{benchmarks[col]:.1f}" if col != "assignments_completed" else f"{benchmarks[col]:.0f}",
                }
            )
        st.markdown('<div class="section-card"><div class="section-title">Student vs Placed Cohort Median</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Always compute live preview on button click OR store last prediction; run initial default if none yet
    if predict_clicked or "last_prediction" not in st.session_state:
        input_df = pd.DataFrame([[inputs[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
        probs = model.predict_proba(input_df)[0]
        not_placed_prob = float(probs[0])
        placed_prob = float(probs[1])
        pred_class = int(model.predict(input_df)[0])
        pred_label = POSITIVE_LABEL if pred_class == 1 else NEGATIVE_LABEL
        risk_tier, pill_class = assign_risk_tier(placed_prob)
        st.session_state["last_prediction"] = {
            "inputs": dict(inputs),
            "placed_prob": placed_prob,
            "not_placed_prob": not_placed_prob,
            "pred_label": pred_label,
            "risk_tier": risk_tier,
            "pill_class": pill_class,
        }

    pred = st.session_state["last_prediction"]
    with right_col:
        is_placed = pred["pred_label"] == POSITIVE_LABEL
        card_class = "result-placed" if is_placed else "result-not-placed"
        status_color = PALETTE["placed"] if is_placed else PALETTE["not_placed"]
        icon = "✅" if is_placed else "⚠️"

        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span style="font-size:0.82rem; font-weight:700; color:#475569; text-transform:uppercase;">Predicted Placement Outcome</span>
                    <span class="pill {pred['pill_class']}">{pred['risk_tier']}</span>
                </div>
                <div style="font-size:2.05rem; font-weight:800; color:{status_color}; margin:0.4rem 0 0.2rem 0;">
                    {icon} {pred['pred_label']}
                </div>
                <div style="font-size:0.95rem; color:#334155;">
                    Confidence: <b>{max(pred['placed_prob'], pred['not_placed_prob']) * 100:.1f}%</b> ·
                    Placement Probability: <b>{pred['placed_prob'] * 100:.1f}%</b> ·
                    Not-Placed Probability: <b>{pred['not_placed_prob'] * 100:.1f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probability chart
        fig, ax = plt.subplots(figsize=(6.0, 2.25))
        labels = [NEGATIVE_LABEL, POSITIVE_LABEL]
        values = [pred["not_placed_prob"] * 100, pred["placed_prob"] * 100]
        colors = [PALETTE["not_placed"], PALETTE["placed"]]
        bars = ax.barh(labels, values, color=colors, height=0.52)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Predicted Probability (%)")
        ax.set_title("Class Prediction Probabilities", fontsize=10.5, fontweight="bold", pad=8)
        for bar, v in zip(bars, values):
            ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9.8)
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        # If sliders changed since last click, remind user cleanly
        if any(abs(inputs[c] - pred["inputs"][c]) > 1e-6 for c in FEATURE_COLS):
            st.info("Slider values updated — click **Predict Placement & Risk** to refresh the result card.")

        st.markdown('<div class="section-card"><div class="section-title">Personalized Academic Recommendations</div>', unsafe_allow_html=True)
        recs = generate_recommendations(pred["inputs"], benchmarks)
        for level, text in recs:
            css_level = "rec-item" if level == "info" else f"rec-item {level}"
            st.markdown(f'<div class="{css_level}">{text}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def page_model_performance(artifacts: Dict[str, object]) -> None:
    st.markdown("### Random Forest Model Evaluation (80:20 Stratified Test Set)")
    st.caption(
        f"Evaluated strictly on **{artifacts['X_test_len']} unseen test samples** (out of {artifacts['X_train_len'] + artifacts['X_test_len']} total). "
        "No fabricated metrics — all figures are computed live from scikit-learn."
    )

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Accuracy</div>
                <div class="kpi-value">{artifacts['accuracy'] * 100:.2f}%</div>
                <div class="kpi-sub">5-Fold CV: {artifacts['cv_mean'] * 100:.2f}% ± {artifacts['cv_std'] * 100:.2f}%</div>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">Precision (Placed)</div>
                <div class="kpi-value">{artifacts['precision'] * 100:.2f}%</div>
                <div class="kpi-sub">TP / (TP + FP)</div>
            </div>
            <div class="kpi-card indigo">
                <div class="kpi-label">Recall (Placed)</div>
                <div class="kpi-value">{artifacts['recall'] * 100:.2f}%</div>
                <div class="kpi-sub">TP / (TP + FN)</div>
            </div>
            <div class="kpi-card amber">
                <div class="kpi-label">F1-Score</div>
                <div class="kpi-value">{artifacts['f1'] * 100:.2f}%</div>
                <div class="kpi-sub">ROC-AUC: {artifacts['roc_auc']:.4f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="section-card"><div class="section-title">Confusion Matrix (Test Set)</div>', unsafe_allow_html=True)
        cm: np.ndarray = artifacts["confusion_matrix"]  # type: ignore[assignment]
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=[NEGATIVE_LABEL, POSITIVE_LABEL],
            yticklabels=[NEGATIVE_LABEL, POSITIVE_LABEL],
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontweight="bold")
        ax.set_ylabel("Actual Label", fontweight="bold")
        ax.set_title("Confusion Matrix (n = 200)", fontsize=11, fontweight="bold", pad=10)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="section-card"><div class="section-title">ROC Curve</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        ax.plot(
            artifacts["fpr"],
            artifacts["tpr"],
            color=PALETTE["primary"],
            linewidth=2.4,
            label=f"Random Forest (AUC = {artifacts['roc_auc']:.3f})",
        )
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.4, label="Random Baseline (0.500)")
        ax.fill_between(artifacts["fpr"], artifacts["tpr"], alpha=0.10, color=PALETTE["primary"])
        ax.set_xlabel("False Positive Rate", fontweight="bold")
        ax.set_ylabel("True Positive Rate", fontweight="bold")
        ax.set_title("Receiver Operating Characteristic (ROC)", fontsize=11, fontweight="bold", pad=10)
        ax.legend(loc="lower right", frameon=True)
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    c3, c4 = st.columns([1.15, 1], gap="large")
    with c3:
        st.markdown('<div class="section-card"><div class="section-title">Detailed Feature Importance</div>', unsafe_allow_html=True)
        fi_df: pd.DataFrame = artifacts["feature_importance"]  # type: ignore[assignment]
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        plot_df = fi_df.sort_values("importance", ascending=True)
        colors = [PALETTE["indigo"] if i == len(plot_df) - 1 else PALETTE["primary"] for i in range(len(plot_df))]
        ax.barh(plot_df["label"], plot_df["importance"] * 100, color=colors, height=0.6)
        ax.set_xlabel("Gini Feature Importance (%)")
        ax.set_xlim(0, plot_df["importance"].max() * 122)
        ax.set_title("Random Forest Feature Ranking", fontsize=11, fontweight="bold", pad=10)
        for idx, (_, row) in enumerate(plot_df.iterrows()):
            ax.text(row["importance"] * 100 + 0.35, idx, f"{row['importance'] * 100:.2f}%", va="center", fontsize=9, fontweight="bold")
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown('<div class="section-card"><div class="section-title">Classification Report (Test Set)</div>', unsafe_allow_html=True)
        report_df = pd.DataFrame(artifacts["report_dict"]).transpose()
        display_rows = [NEGATIVE_LABEL, POSITIVE_LABEL, "macro avg", "weighted avg"]
        report_display = report_df.loc[display_rows, ["precision", "recall", "f1-score", "support"]].copy()
        report_display["precision"] = report_display["precision"].map(lambda x: f"{x * 100:.2f}%")
        report_display["recall"] = report_display["recall"].map(lambda x: f"{x * 100:.2f}%")
        report_display["f1-score"] = report_display["f1-score"].map(lambda x: f"{x * 100:.2f}%")
        report_display["support"] = report_display["support"].astype(int)
        st.dataframe(report_display, width="stretch")

        st.markdown("**5-Fold Cross-Validation Scores**")
        cv_df = pd.DataFrame(
            {
                "Fold": [f"Fold {i}" for i in range(1, 6)],
                "Accuracy (%)": [round(float(s) * 100, 2) for s in artifacts["cv_scores"]],  # type: ignore[union-attr]
            }
        )
        st.dataframe(cv_df, width="stretch", hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)


def page_analytics(df: pd.DataFrame, artifacts: Dict[str, object]) -> None:
    scored_df: pd.DataFrame = artifacts["scored_df"]  # type: ignore[assignment]
    st.markdown("### Interactive Analytics Dashboard")

    f1, f2 = st.columns([1.2, 1.8])
    with f1:
        selected_status = st.multiselect(
            "Filter by Placement Status",
            options=[POSITIVE_LABEL, NEGATIVE_LABEL],
            default=[POSITIVE_LABEL, NEGATIVE_LABEL],
        )
    with f2:
        att_min, att_max = st.slider(
            "Attendance Range (%)",
            min_value=float(df["attendance"].min()),
            max_value=float(df["attendance"].max()),
            value=(float(df["attendance"].min()), float(df["attendance"].max())),
            step=0.5,
        )

    filt = scored_df[
        scored_df[TARGET_COL].isin(selected_status)
        & (scored_df["attendance"] >= att_min)
        & (scored_df["attendance"] <= att_max)
    ]

    if filt.empty:
        st.warning("No records match your current filter selection. Please widen the filters.")
        return

    st.caption(f"Showing **{len(filt):,}** of **{len(df):,}** student records.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="section-card"><div class="section-title">Feature Distribution by Placement Status</div>', unsafe_allow_html=True)
        dist_col = st.selectbox(
            "Choose Feature",
            options=FEATURE_COLS,
            format_func=lambda c: str(FEATURE_META[c]["label"]),
        )
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        for label, color in [(NEGATIVE_LABEL, PALETTE["not_placed"]), (POSITIVE_LABEL, PALETTE["placed"])]:
            subset = filt[filt[TARGET_COL] == label][dist_col]
            if not subset.empty:
                sns.histplot(subset, kde=True, stat="density", bins=18, color=color, alpha=0.35, label=label, ax=ax)
        ax.set_xlabel(f"{FEATURE_META[dist_col]['label']} ({FEATURE_META[dist_col]['unit']})")
        ax.set_ylabel("Density")
        ax.set_title(f"{FEATURE_META[dist_col]['label']} vs Placement", fontsize=10.5, fontweight="bold", pad=8)
        ax.legend()
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="section-card"><div class="section-title">Feature Relationship Scatter Explorer</div>', unsafe_allow_html=True)
        sc1, sc2 = st.columns(2)
        x_col = sc1.selectbox("X-Axis", options=FEATURE_COLS, index=0, format_func=lambda c: str(FEATURE_META[c]["label"]))
        y_col = sc2.selectbox("Y-Axis", options=FEATURE_COLS, index=1, format_func=lambda c: str(FEATURE_META[c]["label"]))
        fig, ax = plt.subplots(figsize=(6.0, 3.35))
        sns.scatterplot(
            data=filt,
            x=x_col,
            y=y_col,
            hue=TARGET_COL,
            palette={POSITIVE_LABEL: PALETTE["placed"], NEGATIVE_LABEL: PALETTE["not_placed"]},
            alpha=0.68,
            s=42,
            edgecolor="white",
            linewidth=0.3,
            ax=ax,
        )
        ax.set_xlabel(str(FEATURE_META[x_col]["label"]))
        ax.set_ylabel(str(FEATURE_META[y_col]["label"]))
        ax.set_title(f"{FEATURE_META[x_col]['label']} vs {FEATURE_META[y_col]['label']}", fontsize=10.5, fontweight="bold", pad=8)
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    c3, c4 = st.columns([1.25, 1], gap="large")
    with c3:
        st.markdown('<div class="section-card"><div class="section-title">Correlation Matrix (Includes Exploratory exam_score)</div>', unsafe_allow_html=True)
        corr_cols = FEATURE_COLS + ([c for c in EXCLUDED_LEAKAGE_COLS if c in filt.columns])
        corr_df = filt[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        sns.heatmap(
            corr_df,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            annot_kws={"size": 8.5},
            ax=ax,
        )
        ax.set_title("Pearson Feature Correlations (exam_score NOT in ML Model)", fontsize=10, fontweight="bold", pad=10)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown('<div class="section-card"><div class="section-title">Mean Feature Profile: Placed vs Not Placed</div>', unsafe_allow_html=True)
        means = filt.groupby(TARGET_COL)[FEATURE_COLS].mean().T
        means.index = [str(FEATURE_META[c]["label"]) for c in FEATURE_COLS]
        means = means.round(2)
        st.dataframe(means, width="stretch")
        st.info("Notice how `exam_score` is displayed only in the exploratory heatmap above and is **strictly excluded** from model training to prevent data leakage.")
        st.markdown("</div>", unsafe_allow_html=True)


def page_dataset_audit(raw_df: pd.DataFrame, clean_df: pd.DataFrame, audit: Dict[str, object], artifacts: Dict[str, object]) -> None:
    scored_df: pd.DataFrame = artifacts["scored_df"]  # type: ignore[assignment]
    st.markdown("### Dataset Explorer, Data Quality Audit & Downloads")

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Rows Loaded</div>
                <div class="kpi-value">{audit['raw_rows']:,}</div>
                <div class="kpi-sub">Clean rows used: {audit['clean_rows']:,}</div>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">Missing Values</div>
                <div class="kpi-value">{audit['total_missing']}</div>
                <div class="kpi-sub">Imputed automatically: {audit['imputed_count']}</div>
            </div>
            <div class="kpi-card indigo">
                <div class="kpi-label">Duplicate Rows</div>
                <div class="kpi-value">{audit['duplicate_rows']}</div>
                <div class="kpi-sub">Removed before training</div>
            </div>
            <div class="kpi-card amber">
                <div class="kpi-label">Type Mismatches</div>
                <div class="kpi-value">{len(audit['type_issues'])}</div>
                <div class="kpi-sub">Total columns: {audit['columns_count']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Download buttons
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="⬇️ Download Original Dataset (student_dataset.csv)",
            data=raw_df.to_csv(index=False).encode("utf-8"),
            file_name="student_dataset.csv",
            mime="text/csv",
            width="stretch",
            type="primary",
        )
    with d2:
        st.download_button(
            label="⬇️ Download Dataset with AI Risk Predictions (CSV)",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="student_dataset_with_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

    tab1, tab2, tab3 = st.tabs(["📄 Data Preview", "🧹 Quality Audit & Schema", "📊 Summary Statistics"])
    with tab1:
        st.dataframe(scored_df.head(100), width="stretch", hide_index=True)
        st.caption("Showing first 100 rows including predicted placement status, probability (%), and academic risk tier.")
    with tab2:
        schema_rows = []
        for col in raw_df.columns:
            role = (
                "Input Feature (Model)"
                if col in FEATURE_COLS
                else "Target Variable"
                if col == TARGET_COL
                else "Excluded (Leakage Guard)"
                if col in EXCLUDED_LEAKAGE_COLS
                else "Identifier"
            )
            schema_rows.append(
                {
                    "Column": col,
                    "Role": role,
                    "Data Type": audit["raw_dtypes"][col],
                    "Missing Values": audit["missing_per_col"][col],
                    "Unique Values": int(raw_df[col].nunique()),
                }
            )
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)
    with tab3:
        st.dataframe(clean_df[FEATURE_COLS + [c for c in EXCLUDED_LEAKAGE_COLS if c in clean_df.columns]].describe().round(2), width="stretch")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    try:
        raw_df, clean_df, audit = load_and_audit_data(str(DATA_PATH))
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

    with st.spinner("Training Random Forest Classifier on 80:20 stratified split..."):
        artifacts = train_random_forest(clean_df)

    # Sidebar Navigation
    with st.sidebar:
        st.markdown("## 🎓 Risk Analyzer")
        st.caption("AI-Based Student Performance & Placement Prediction")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            options=[
                "📊 Overview & KPIs",
                "🔍 Predict Placement & Risk",
                "🧪 Model Performance",
                "📈 Analytics Dashboard",
                "🗄️ Dataset & Audit",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            f"""
            <div style="background:rgba(255,255,255,0.06); padding:0.85rem; border-radius:10px; font-size:0.82rem; line-height:1.6;">
                <b>Dataset:</b> <code>student_dataset.csv</code><br>
                <b>Records:</b> {len(clean_df):,} students<br>
                <b>Model:</b> Random Forest (200 trees)<br>
                <b>Split:</b> 80:20 Stratified<br>
                <b>Test Accuracy:</b> {artifacts['accuracy'] * 100:.2f}%<br>
                <b>Leakage Guard:</b> <code>exam_score</code> excluded
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.caption("Demo note: Uses reproducible synthetic dataset (seed=42). Replace `student_dataset.csv` with institutional data to retrain automatically.")

    render_hero()

    if page == "📊 Overview & KPIs":
        page_overview(clean_df, audit, artifacts)
    elif page == "🔍 Predict Placement & Risk":
        page_predict(clean_df, artifacts)
    elif page == "🧪 Model Performance":
        page_model_performance(artifacts)
    elif page == "📈 Analytics Dashboard":
        page_analytics(clean_df, artifacts)
    else:
        page_dataset_audit(raw_df, clean_df, audit, artifacts)

    st.markdown(
        """
        <div class="footer-note">
            <strong>AI-Based Student Performance Prediction & Academic Risk Analyzer</strong> ·
            Built with pure Python, Streamlit, scikit-learn (Random Forest), pandas, matplotlib & seaborn ·
            <code>exam_score</code> strictly excluded from ML input features ·
            Demo dataset generated reproducibly (<code>seed=42</code>).
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
