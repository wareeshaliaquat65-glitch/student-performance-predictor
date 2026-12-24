import altair as alt
import pandas as pd
import streamlit as st

from common import (DATA_PATH, MAX_GRADE, pass_mark, PRIMARY, STUDY_LABELS, TARGET, show_chart)
from student_view import predicted_students, show_student

df = pd.read_csv(DATA_PATH)
df["subject"] = df["subject"].replace({"math": "Mathematics", "portuguese": "Portuguese"})
df["Study time"] = df["study_time"].map(STUDY_LABELS)

st.title("Performance Dashboard")

view = st.radio("Show", ["Predicted student", "Whole dataset"], horizontal=True)
if view == "Predicted student":
    students = predicted_students()
    if not students:
        st.info("No predictions yet. Predict a student or upload a class, then come back here.")
    else:
        show_student(students[st.selectbox("Student", list(students))])
    st.stop()

c1, c2 = st.columns(2)
subject = c1.selectbox("Subject", ["All subjects"] + sorted(df["subject"].unique()))
school = c2.selectbox("School", ["All schools"] + sorted(df["school"].unique()))
if subject != "All subjects":
    df = df[df["subject"] == subject]
if school != "All schools":
    df = df[df["school"] == school]
if df.empty:
    st.info("No students match these filters.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Students", len(df))
m2.metric("Average final grade", f"{df[TARGET].mean():.1f}")
m3.metric("Pass rate", f"{(df[TARGET] >= pass_mark()).mean():.0%}")
m4.metric("Average absences", f"{df['absences'].mean():.1f}")


def average_by(column, title, order):
    groups = df.groupby(column, as_index=False).agg(Grade=(TARGET, "mean"), Students=(TARGET, "size"))
    chart = alt.Chart(groups).mark_bar(color=PRIMARY).encode(
        x=alt.X(f"{column}:N", sort=order, title=title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Grade:Q", title="Average final grade", scale=alt.Scale(domain=[0, MAX_GRADE])),
        tooltip=[column, alt.Tooltip("Grade:Q", format=".1f"), "Students"],
    )
    show_chart(chart, 260)


left, right = st.columns(2, gap="large")

with left:
    st.subheader("Grade distribution")
    hist = alt.Chart(df).mark_bar(color=PRIMARY).encode(
        x=alt.X(f"{TARGET}:Q", bin=alt.Bin(step=1), title="Final grade"),
        y=alt.Y("count():Q", title="Number of students"),
    )
    show_chart(hist, 260)

    st.subheader("Grade by past failures")
    average_by("failures", "Past class failures", [0, 1, 2, 3])

with right:
    st.subheader("Grade by study time")
    average_by("Study time", "Weekly study time", list(STUDY_LABELS.values()))

    st.subheader("Grade by absences")
    df["Absence group"] = pd.cut(df["absences"], [-1, 0, 5, 10, 20, 1000],
                                 labels=["0", "1-5", "6-10", "11-20", "Over 20"]).astype(str)
    average_by("Absence group", "Absences", ["0", "1-5", "6-10", "11-20", "Over 20"])

st.caption("These charts show patterns in this dataset. They do not prove that one thing causes another. "
           "Some groups are small, so hover over a bar to see how many students it has.")