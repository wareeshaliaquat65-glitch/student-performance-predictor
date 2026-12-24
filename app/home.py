import sys
from pathlib import Path

import streamlit as st

# Lets the pages in the views folder import common.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

from common import DEFAULT_PASS_PERCENT, TARGET, pass_mark, get_model, grade_scale, inject_css  # noqa: E402

inject_css()


def home_page():
    A = get_model()
    df, metrics = A["df"], A["metrics"]

    st.markdown(
        '<div class="hero"><h1>Student Academic Performance Predictor</h1>'
        "<p>Estimates a student's final grade from earlier grades, study time, absences, "
        "past failures and interest in higher education.</p>"
        + grade_scale() + "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(df))
    c2.metric("Average final grade", f"{df[TARGET].mean():.1f}")
    c3.metric("Pass rate", f"{(df[TARGET] >= pass_mark()).mean() * 100:.0f}%")
    c4.metric("Model R²", f"{metrics['R2']:.2f}")

    st.subheader("What you can do here")
    cards = [
        ("views/predict.py", "Predict a student", "Enter one student's details and see the likely grade."),
        ("views/upload.py", "Upload a class", "Predict for every student and spot who is at risk."),
        ("views/browse.py", "Browse students", "Filter the dataset and check predictions against real grades."),
        ("views/compare.py", "Compare two students", "See how different inputs change the prediction."),
    ]
    for i, (column, (page, title, text)) in enumerate(zip(st.columns(4), cards)):
        with column.container(key=f"card_{i}"):
            st.page_link(page, label=f"**{title}**")
            st.write(text)

    with st.expander("About the data and its limitations"):
        st.write(
            "The UCI Student Performance dataset (Cortez and Silva, 2008) contains records from two "
            "Portuguese secondary schools, for Mathematics and Portuguese language classes. The two "
            "files were combined, and students with a final grade of 0 were removed, leaving "
            f"{len(df)} students."
        )
        st.markdown(
            """
- Predictions are estimates, not guaranteed grades.
- The final grade is naturally close to the earlier grades, so high accuracy does not mean study habits have no effect.
- Adding past failures and interest in higher education does not noticeably improve accuracy when the earlier grades are known.
- Study time is a self-reported band, not exact hours.
- Students with a final grade of 0 were removed, so the model may underestimate risk for students heading towards a zero.
- The data comes from two schools in one country and may not apply elsewhere.
"""
        )


pages = [
    st.Page(home_page, title="Home", url_path="home", default=True),
    st.Page("views/predict.py", title="Predict"),
    st.Page("views/upload.py", title="Class upload"),
    st.Page("views/study.py", title="Study assistant"),
     st.Page("views/dashboard.py", title="Performance Dashboard"),
    st.Page("views/browse.py", title="Browse students"),
    st.Page("views/compare.py", title="Compare students"),
    
]

page = st.navigation(pages)

# Keep the settings when the user moves between pages
st.session_state["pass_percent"] = st.session_state.get("pass_percent", DEFAULT_PASS_PERCENT)
st.session_state["school_scale"] = st.session_state.get("school_scale", 20)

# Settings used by every page
with st.sidebar:
    st.number_input("Pass mark (%)", 1, 99, key="pass_percent")
    st.number_input("Show grades out of", 10, 1000, key="school_scale")

page.run()