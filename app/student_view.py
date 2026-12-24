"""Dashboard view for one student we have predicted."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import (FEATURES, MAX_GRADE, NEGATIVE, NICE_NAMES, pass_mark, show_grade, PRIMARY,
                    STUDY_LABELS, TARGET, get_model, grade_scale, show_chart)
from support import is_borderline, suggestions


def predicted_students():
    """Students from the Predict page and the Class upload page, by label."""
    found = {}
    single = st.session_state.get("single_student")
    if single:
        found[f"{single['name']} (Predict page)"] = single["values"]

    group = st.session_state.get("class_results")
    if group is not None:
        name_col = next((c for c in group.columns
                         if c.lower() in ("student", "name", "student name", "student_name",
                                          "id", "student_id", "student id")), None)
        for _, row in group.iterrows():
            label = f"Row {row['Row in file']}"
            if name_col:
                label = f"{row[name_col]} ({label})"
            found[label] = {f: float(row[f]) for f in FEATURES}
    return found


def show_student(values):
    A = get_model()
    model, data, means = A["model"], A["df"], A["feature_means"]
    student = pd.Series(values)[FEATURES].astype(float)
    pred = float(np.clip(model.predict(pd.DataFrame([student]))[0], 0, MAX_GRADE))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted final grade", f"{show_grade(pred)}")
    c2.metric("Status", "Pass" if pred >= pass_mark() else "At risk")
    c3.metric("Compared with dataset average", f"{pred - data[TARGET].mean():+.1f} points")
    c4.metric("Scored below this prediction", f"{(data[TARGET] < pred).mean():.0%}")
    st.markdown(grade_scale(pred), unsafe_allow_html=True)
    if is_borderline(pred):
        st.warning("Borderline: close to the pass mark.")

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Grade progress")
        stages = ["First period", "Second period", "Final"]
        progress = pd.DataFrame({
            "Stage": stages * 2,
            "Grade": [student["grade_1"], student["grade_2"], pred,
                      data["grade_1"].mean(), data["grade_2"].mean(), data[TARGET].mean()],
            "Who": ["This student (final is predicted)"] * 3 + ["Dataset average"] * 3,
        })
        line = alt.Chart(progress).mark_line(point=True).encode(
            x=alt.X("Stage:N", sort=stages, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Grade:Q", scale=alt.Scale(domain=[0, MAX_GRADE])),
            color=alt.Color("Who:N", legend=alt.Legend(title=None, orient="bottom"),
                            scale=alt.Scale(domain=["This student (final is predicted)", "Dataset average"],
                                            range=[PRIMARY, "#9CA3AF"])),
            tooltip=["Who", "Stage", alt.Tooltip("Grade:Q", format=".1f")],
        )
        show_chart(line, 300)

    with right:
        st.subheader("What moves this prediction")
        impact = pd.DataFrame({
            "Factor": [NICE_NAMES[f] for f in FEATURES],
            "Impact": (student - means).values * model.coef_,
        })
        impact["Color"] = np.where(impact["Impact"] >= 0, PRIMARY, NEGATIVE)
        bars = alt.Chart(impact).mark_bar().encode(
            x=alt.X("Impact:Q", title="Points compared with an average student"),
            y=alt.Y("Factor:N", sort="-x", title=None),
            color=alt.Color("Color:N", scale=None),
            tooltip=["Factor", alt.Tooltip("Impact:Q", format="+.2f")],
        )
        show_chart(bars, 300)

    st.subheader("Student compared with others")
    passed = data[data[TARGET] >= pass_mark()]
    table = pd.DataFrame({
        "This student": student,
        "Dataset average": data[FEATURES].mean(),
        "Average of passing students": passed[FEATURES].mean(),
    }).round(1).rename(index=NICE_NAMES)
    st.dataframe(table, width="stretch")
    st.caption(f"Study time is a band: {', '.join(f'{k} = {v.lower()}' for k, v in STUDY_LABELS.items())}. "
               "Higher education: 1 = yes, 0 = no.")

    if pred < pass_mark() or is_borderline(pred):
        st.subheader("Suggested support")
        st.markdown("\n".join(f"- {a}" for a in suggestions(student)))
