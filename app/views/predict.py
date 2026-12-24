import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import (FEATURES, MAX_GRADE, NEGATIVE, NICE_NAMES, pass_mark, show_grade, PRIMARY,
                    STUDY_LABELS, get_model, grade_scale, show_chart)
from support import MARGIN, is_borderline, suggestions

A = get_model()
model, metrics, feature_means = A["model"], A["metrics"], A["feature_means"]

st.title("Predict one student")

left, right = st.columns([1.2, 1], gap="large")

with left.container(key="card_inputs"):
    st.subheader("Student details")
    if st.radio("Enter study time as", ["Per week", "Hours per day"], horizontal=True) == "Per week":
        study_time = st.select_slider(
            "Weekly study time", options=[1, 2, 3, 4], value=2,
            format_func=lambda v: STUDY_LABELS[v],
        )
    else:
        per_day = st.number_input("Study hours per day", 0.0, 16.0, 1.0, 0.25)
        study_days = st.slider("Study days per week", 1, 7, 6)
        weekly = per_day * study_days
        study_time = 1 if weekly < 2 else 2 if weekly <= 5 else 3 if weekly <= 10 else 4
        st.caption(f"{weekly:g} hours a week: {STUDY_LABELS[study_time].lower()}")
    if st.radio("Enter attendance as", ["Absences", "Attendance %"], horizontal=True) == "Absences":
        absences = st.slider("Number of absences", 0, 100, 4)
    else:
        percent = st.number_input("Attendance percentage", 0.0, 100.0, 95.0, 1.0)
        total_classes = st.number_input("Total number of classes held", 1, 100, 80)
        absences = int(round((100 - percent) * total_classes / 100))
        st.caption(f"That is about {absences} absences.")
    c1, c2 = st.columns(2)
    failures = c1.slider("Past class failures", 0, 3, 0)
    higher = c2.radio("Wants higher education", ["Yes", "No"], horizontal=True)
    g1, g2 = st.columns(2)
    grade_1 = g1.slider("First period grade", 0, MAX_GRADE, 11)
    grade_2 = g2.slider("Second period grade", 0, MAX_GRADE, 11)

new_student = pd.DataFrame([{
    "study_time": study_time,
    "absences": absences,
    "failures": failures,
    "higher_education": 1 if higher == "Yes" else 0,
    "grade_1": grade_1,
    "grade_2": grade_2,
}])
pred = float(np.clip(model.predict(new_student)[0], 0, MAX_GRADE))

with right:
    with st.container(key="card_result"):
        st.subheader("Predicted final grade")
        passed = pred >= pass_mark()
        color = "#14927A" if passed else "#E0486B"
        st.markdown(
            f'<div class="grade" style="color:{color}">{show_grade(pred)}</div>'
            + grade_scale(pred),
            unsafe_allow_html=True,
        )
        if passed:
            st.success(f"At or above the pass mark ({pass_mark():g}).")
        else:
            st.error(f"Below the pass mark ({pass_mark():g}).")
        if is_borderline(pred):
            st.warning(f"Borderline: within {MARGIN} point of the pass mark.")
        st.caption(f"On the test students the model's average error was {metrics['MAE']:.2f} points.")

with right:
    st.subheader("What contributes to this prediction")
    st.caption("Effect of each input compared with an average student.")
    deltas = (new_student[FEATURES].iloc[0] - feature_means).values
    contribution = pd.DataFrame({
        "Factor": [NICE_NAMES[f] for f in FEATURES],
        "Impact": deltas * model.coef_,
    })
    contribution["Direction"] = np.where(contribution["Impact"] >= 0, "Raises grade", "Lowers grade")
    drive = alt.Chart(contribution).mark_bar().encode(
        x=alt.X("Impact:Q", title="Change in predicted grade (points)"),
        y=alt.Y("Factor:N", sort="-x", title=None),
        color=alt.Color("Direction:N", legend=None, scale=alt.Scale(
            domain=["Raises grade", "Lowers grade"], range=[PRIMARY, NEGATIVE])),
        tooltip=["Factor", alt.Tooltip("Impact:Q", format="+.2f")],
    )
    show_chart(drive, 210)

    # ---------------------------------------------------------- Support and report
    student = new_student.iloc[0]
    actions = suggestions(student) if pred < pass_mark() or is_borderline(pred) else []
    if actions:
        st.subheader("Suggested support")
        st.markdown("\n".join(f"- {a}" for a in actions))

    name = st.text_input("Student name for the report (optional)")
    if st.button("View this student's analytics"):
        st.session_state["single_student"] = {
            "name": name.strip() or "Student",
            "values": new_student.iloc[0].to_dict(),
        }
        st.switch_page("views/dashboard.py")
    details = {NICE_NAMES[f]: int(student[f]) for f in FEATURES}
    details[NICE_NAMES["study_time"]] = STUDY_LABELS[study_time]
    details[NICE_NAMES["higher_education"]] = higher
    rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in details.items())
    factors = "".join(f"<tr><td>{r.Factor}</td><td>{r.Impact:+.2f}</td></tr>"
                      for r in contribution.sort_values("Impact").itertuples())
    support = "".join(f"<li>{a}</li>" for a in actions)
    status = "Pass" if pred >= pass_mark() else "At risk"
    if is_borderline(pred):
        status += " (borderline)"
    report = f"""<!doctype html><html><head><meta charset="utf-8"><title>Student report</title><style>
body {{font-family: Arial, sans-serif; margin: 32px; color: #1B1B3A;}}
table {{border-collapse: collapse; margin-bottom: 16px;}}
td {{border: 1px solid #ccc; padding: 6px 12px;}}
</style></head><body>
<h1>Student report{": " + html.escape(name) if name else ""}</h1>
<h2>Predicted final grade: {show_grade(pred)} - {status}</h2>
<h3>Details</h3><table>{rows}</table>
<h3>Effect of each input, in points, compared with an average student</h3><table>{factors}</table>
{"<h3>Suggested support</h3><ul>" + support + "</ul>" if actions else ""}
<p>The grade is a model estimate, not a guaranteed result. Suggestions come from simple fixed rules.</p>
</body></html>"""
    st.download_button("Download student report", report.encode("utf-8"),
                       file_name="student_report.html", mime="text/html", type="primary")