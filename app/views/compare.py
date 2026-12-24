import numpy as np
import pandas as pd
import streamlit as st

from common import (MAX_GRADE, pass_mark, show_grade, STUDY_LABELS, get_model, grade_scale)

model = get_model()["model"]

st.title("Compare two students")
st.write("Change one input at a time to see how much it moves the model's prediction.")


def student(column, name):
    with column.container(key=f"card_{name}"):
        st.subheader(f"Student {name}")
        study_time = st.select_slider("Weekly study time", options=[1, 2, 3, 4], value=2,
                                      format_func=lambda v: STUDY_LABELS[v], key=f"{name}_study")
        absences = st.slider("Number of absences", 0, 100, 4, key=f"{name}_abs")
        failures = st.slider("Past class failures", 0, 3, 0, key=f"{name}_fail")
        higher = st.radio("Wants higher education", ["Yes", "No"], horizontal=True, key=f"{name}_higher")
        grade_1 = st.slider("First period grade", 0, MAX_GRADE, 11, key=f"{name}_g1")
        grade_2 = st.slider("Second period grade", 0, MAX_GRADE, 11, key=f"{name}_g2")

        values = pd.DataFrame([{
            "study_time": study_time, "absences": absences, "failures": failures,
            "higher_education": 1 if higher == "Yes" else 0,
            "grade_1": grade_1, "grade_2": grade_2,
        }])
        pred = float(np.clip(model.predict(values)[0], 0, MAX_GRADE))

        color = "#14927A" if pred >= pass_mark() else "#E0486B"
        status = "Pass" if pred >= pass_mark() else "At risk"
        st.markdown(f'<div class="grade" style="color:{color}">{show_grade(pred)}</div>'
                    + grade_scale(pred), unsafe_allow_html=True)
        st.write(f"**{status}**")
    return pred


left, right = st.columns(2, gap="large")
a = student(left, "A")
b = student(right, "B")

difference = b - a
if abs(difference) < 0.05:
    st.info("Both students have about the same predicted grade.")
else:
    word = "higher" if difference > 0 else "lower"
    st.info(f"Student B is predicted **{abs(difference):.1f} points {word}** than student A.")
st.caption("This shows how the model responds. It does not prove that changing a habit causes a change in grade.")