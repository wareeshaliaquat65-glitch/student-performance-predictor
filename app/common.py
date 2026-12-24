from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "clean.csv"

FEATURES = ["study_time", "absences", "failures", "higher_education", "grade_1", "grade_2"]
TARGET = "final_score"

NICE_NAMES = {
    "study_time": "Weekly study time",
    "absences": "Absences",
    "failures": "Past class failures",
    "higher_education": "Wants higher education",
    "grade_1": "First period grade",
    "grade_2": "Second period grade",
    "final_score": "Final grade",
}
STUDY_LABELS = {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "Over 10 hours"}

DEFAULT_PASS_PERCENT = 50
MAX_GRADE = 20

PRIMARY = "#4338CA"
NEGATIVE = "#E0486B"


def pass_mark():
    """The pass mark on the model's 0 to 20 scale, from the sidebar setting."""
    return round(st.session_state.get("pass_percent", DEFAULT_PASS_PERCENT) * MAX_GRADE / 100, 2)


def school_scale():
    """Total marks the school wants results shown out of."""
    return st.session_state.get("school_scale", MAX_GRADE)


def show_grade(grade):
    text = f"{grade:.1f} / {MAX_GRADE}"
    total = school_scale()
    if total != MAX_GRADE:
        text += f" ({grade * total / MAX_GRADE:.1f} / {total})"
    return text


def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&family=Figtree:wght@400;500;600&display=swap');

        .stApp p, .stApp li, .stApp label {font-family: 'Figtree', sans-serif;}
        .stApp h1, .stApp h2, .stApp h3 {font-family: 'Bricolage Grotesque', sans-serif; letter-spacing: -0.01em;}
        .block-container {max-width: 1500px; padding: 3rem 2.5rem 2rem;}
        footer {visibility: hidden;}

        /* Sidebar */
        [data-testid="stSidebar"] {background: #1E1B4B;}
        [data-testid="stSidebar"] * {color: #E8E7FF;}
        [data-testid="stSidebarNav"] a {padding: 0.7rem 0.9rem; border-radius: 10px; margin-bottom: 0.25rem;}
        [data-testid="stSidebarNav"] a span {font-size: 1.08rem; font-weight: 500;}
        [data-testid="stSidebarNav"] a:hover {background: #312E81;}
        [data-testid="stSidebarNav"] a[aria-current="page"] {background: #4F46E5;}

        /* Cards */
        [data-testid="stMetric"], [class*="st-key-card"] {
            background: #FFFFFF; border: 1px solid #E3E3F1; border-radius: 16px; padding: 1.1rem 1.3rem;}
        [class*="st-key-card"] {height: 100%;}
        [data-testid="stMetricValue"] {font-family: 'Bricolage Grotesque', sans-serif; color: #312E81;}

        /* Home banner */
        .hero {background: #1E1B4B; border-radius: 20px; padding: 2.2rem 2.4rem; margin-bottom: 0.5rem;}
        .hero h1 {color: #FFFFFF; font-size: 2.5rem; padding: 0 0 0.6rem;}
        .hero p {color: #D6D4FF; font-size: 1.08rem; max-width: 70ch; margin: 0;}

        /* Grade scale: 0 to 20, pass mark in the middle */
        .scale {display: flex; gap: 3px; margin: 1.4rem 0 0.3rem;}
        .scale span {flex: 1; height: 16px; border-radius: 4px; background: #E3E3F1;}
        .scale span.pass {background: #14927A;}
        .scale span.risk {background: #E0486B;}
        .hero .scale span.low {background: #4F46E5;}
        .hero .scale span.high {background: #FFC94A;}
        .scale-labels {display: flex; justify-content: space-between; font-size: 0.85rem; color: #6B6B8A;}
        .hero .scale-labels {color: #D6D4FF;}
        .grade {font-family: 'Bricolage Grotesque', sans-serif; font-size: 4.5rem; font-weight: 700; line-height: 1.1;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def grade_scale(grade=None):
    """A 20-block strip. With a grade, the blocks up to it are filled."""
    mark = pass_mark()
    blocks = ""
    for i in range(MAX_GRADE):
        if grade is None:
            css = "low" if i < mark else "high"
        else:
            css = ("pass" if grade >= mark else "risk") if i < int(grade + 0.5) else ""
        blocks += f'<span class="{css}"></span>'
    return (f'<div class="scale">{blocks}</div><div class="scale-labels">'
            f'<span>0</span><span>Pass mark {mark:g}</span><span>{MAX_GRADE}</span></div>')


def show_chart(chart, height=300):
    chart = chart.properties(height=height).configure_axis(labelLimit=250)
    st.altair_chart(chart, width="stretch")


@st.cache_resource
def _train_model():
    df = pd.read_csv(DATA_PATH)

    # Turn the yes/no column into 1/0 so the model can use it
    df["higher_education"] = (df["higher"] == "yes").astype(int)

    df = df[FEATURES + [TARGET]].dropna()

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "R2": r2_score(y_test, y_pred),
    }

    results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred.round(2)})
    results["Error"] = (results["Predicted"] - results["Actual"]).round(2)

    importance = pd.Series(model.coef_ * X_train.std(), index=FEATURES)

    return {
        "model": model,
        "metrics": metrics,
        "results": results,
        "importance": importance,
        "n_test": len(X_test),
        "df": df,
        "feature_means": X.mean(),
        "test_df": X_test.assign(final_score=y_test).reset_index(drop=True),
    }


def get_model():
    try:
        return _train_model()
    except FileNotFoundError:
        st.error(f"Dataset not found. Please check this path: {DATA_PATH}")
        st.stop()
    except Exception as e:
        st.error(f"Unable to load the model: {e}")
        st.stop()