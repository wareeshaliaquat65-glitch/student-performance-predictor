import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from common import (FEATURES, MAX_GRADE, NICE_NAMES, PASS_MARK, STUDY_LABELS, TARGET,
                    DATA_PATH, get_default_model, grade_scale)

SUBJECTS = {"math": "Mathematics", "portuguese": "Portuguese"}

A = get_default_model()  # this page shows the built-in dataset
model = A["model"]

df = pd.read_csv(DATA_PATH)
df["higher_education"] = (df["higher"] == "yes").astype(int)
df.insert(0, "Student", range(1, len(df) + 1))
df["subject"] = df["subject"].replace(SUBJECTS)
# Same split as the model, so we know which students it did not learn from
_, test_rows = train_test_split(A["df"].index, test_size=0.2, random_state=42)

st.title("Browse students")
st.write("Filter the dataset, then tick a row to see that student's record and prediction.")

c1, c2, c3 = st.columns(3)
schools = c1.multiselect("School", sorted(df["school"].unique()), placeholder="All schools")
subjects = c2.multiselect("Subject", sorted(df["subject"].unique()), placeholder="All subjects")
low, high = c3.slider("Actual final grade", 0, MAX_GRADE, (0, MAX_GRADE))

shown = df[df[TARGET].between(low, high)]
if schools:
    shown = shown[shown["school"].isin(schools)]
if subjects:
    shown = shown[shown["subject"].isin(subjects)]

if shown.empty:
    st.info("No students match these filters.")
    st.stop()

st.caption(f"{len(shown)} students")
table = shown[["Student", "school", "subject", "sex", "age", "grade_1", "grade_2", TARGET]].rename(
    columns={"school": "School", "subject": "Subject", "sex": "Sex", "age": "Age", **NICE_NAMES})
event = st.dataframe(table, hide_index=True, width="stretch", height=300,
                     on_select="rerun", selection_mode="single-row",
                     key=f"table_{schools}_{subjects}_{low}_{high}")

if not event.selection.rows:
    st.info("Tick the box beside a student to see the details.")
    st.stop()

row = shown.iloc[event.selection.rows[0]]
pred = float(np.clip(model.predict(pd.DataFrame([row[FEATURES].astype(float)]))[0], 0, MAX_GRADE))
actual = int(row[TARGET])

st.subheader(f"Student {row['Student']}")
left, right = st.columns(2, gap="large")

with left.container(key="card_record"):
    st.write(f"**{row['school']}** · {row['subject']} · {row['sex']} · age {row['age']}")
    values = {NICE_NAMES[f]: str(int(row[f])) for f in FEATURES}
    values[NICE_NAMES["study_time"]] = STUDY_LABELS[int(row["study_time"])]
    values[NICE_NAMES["higher_education"]] = "Yes" if row["higher_education"] else "No"
    st.table(pd.DataFrame({"Value": values}))

with right.container(key="card_outcome"):
    p, a = st.columns(2)
    p.metric("Predicted grade", f"{pred:.1f}")
    a.metric("Actual grade", actual)
    st.markdown(grade_scale(pred), unsafe_allow_html=True)
    st.write(f"The prediction is **{abs(pred - actual):.1f} points** away from the actual grade.")
    if (pred >= PASS_MARK) != (actual >= PASS_MARK):
        st.warning("The model gets pass or fail wrong for this student.")
    if row.name in test_rows:
        st.caption("The model did not see this student during training.")
    else:
        st.caption("This student was used to train the model, so this is not a fair accuracy test.")