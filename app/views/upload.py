import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common import FEATURES, MAX_GRADE, NEGATIVE, NICE_NAMES, pass_mark, school_scale, show_grade, PRIMARY, STUDY_LABELS, get_model, show_chart
from student_view import predicted_students
from support import MARGIN, is_borderline, suggestions

# Allowed range of each input. Rows outside these ranges are skipped.
LIMITS = {
    "study_time": (1, 4),
    "absences": (0, 100),
    "failures": (0, 3),
    "higher_education": (0, 1),
    "grade_1": (0, 20),
    "grade_2": (0, 20),
}

# Column names that are picked automatically (compared without spaces, _ or capitals)
GUESSES = {
    "study_time": ["studytime", "studyhours", "hoursstudied", "weeklystudyhours",
                   "studyhoursperday", "dailystudyhours", "hoursperday"],
    "absences": ["absences", "absence", "classesmissed", "daysabsent",
                 "attendance", "attendancepercentage", "attendancepercent"],
    "failures": ["failures", "pastfailures", "previousfailures"],
    "higher_education": ["highereducation", "higher", "wantshighereducation"],
    "grade_1": ["grade1", "g1", "firstperiodgrade", "midterm1"],
    "grade_2": ["grade2", "g2", "secondperiodgrade", "midterm2"],
    "final_score": ["finalscore", "g3", "finalgrade"],
}


def match_columns(raw, file_key):
    """Let the user say which of their columns goes with each model input."""
    st.subheader("Match your columns")
    st.caption("Choose the column in your file that means the same thing as each input. "
               "Matching names are already filled in.")

    columns = list(raw.columns)
    simple = {"".join(ch for ch in c.lower() if ch.isalnum()): c for c in columns}
    chosen = {}
    boxes = st.columns(3)
    for i, name in enumerate(FEATURES + ["final_score"]):
        guess = next((simple[g] for g in GUESSES[name] if g in simple), None)
        label = NICE_NAMES[name] + (" (optional)" if name == "final_score" else "")
        chosen[name] = boxes[i % 3].selectbox(
            label, columns, index=columns.index(guess) if guess else None,
            placeholder="Choose a column", key=f"{file_key}_{name}",
        )

    unmatched = [NICE_NAMES[f] for f in FEATURES if chosen[f] is None]
    if unmatched:
        st.info("Still to match: " + ", ".join(unmatched) + ". "
                "If your file does not have this information, it cannot be used with this model.")
        st.stop()

    used = [c for c in chosen.values() if c is not None]
    if len(used) != len(set(used)):
        st.error("The same column is chosen twice. Each input needs its own column.")
        st.stop()

    data = raw.drop(columns=used)
    for name, column in chosen.items():
        if column is not None:
            data[name] = raw[column]

    # Total marks: each exam can have its own total. Everything is converted to 0-20.
    st.markdown("**Total marks**")
    st.caption("Check these. The app guesses from the highest mark in your file, "
               "but only you know the real total.")
    grade_names = [n for n in ["grade_1", "grade_2", "final_score"] if n in data.columns]
    for box, name in zip(st.columns(len(grade_names)), grade_names):
        marks = pd.to_numeric(data[name], errors="coerce")
        top = marks.max()
        guess = next((t for t in [10, 20, 25, 30, 40, 50, 100] if top <= t), MAX_GRADE)
        total = box.number_input(f"{NICE_NAMES[name]} is out of", 1, 1000, guess,
                                 key=f"{file_key}_{name}_total_{guess}")
        if top > total:
            box.error(f"Your file has a mark of {top:g}, which is above this total.")
        data[name] = marks * MAX_GRADE / total

    # Absences: a count, or worked out from attendance percentage
    kinds = ["Number of absences", "Attendance percentage"]
    column = str(chosen["absences"]).lower()
    kind = st.radio("My absence column is", kinds, index=1 if "attend" in column or "%" in column else 0,
                    horizontal=True, key=f"{file_key}_attend_{chosen['absences']}")
    if kind == kinds[1]:
        total_classes = st.number_input("Total number of classes held", 1, 500, 100,
                                        key=f"{file_key}_classes")
        percent = pd.to_numeric(data["absences"].astype(str).str.rstrip("% "), errors="coerce")
        percent = percent.where(percent.between(0, 100))
        data["absences"] = ((100 - percent) * total_classes / 100).round()

    # Study time: the model uses four weekly bands
    formats = ["Bands 1 to 4", "Hours per day", "Hours per week"]
    values = pd.to_numeric(data["study_time"], errors="coerce")
    if "day" in str(chosen["study_time"]).lower():
        first = 1
    elif values.max() > 4 or (values.dropna() % 1 != 0).any():
        first = 2
    else:
        first = 0
    unit = st.radio("My study time column is in", formats, index=first, horizontal=True,
                    key=f"{file_key}_unit_{chosen['study_time']}")
    if unit != formats[0]:
        hours = values.where(values >= 0)
        if unit == formats[1]:
            days = st.slider("Study days per week", 1, 7, 6, key=f"{file_key}_days")
            hours = hours.where(hours <= 24) * days
        bands = np.select([hours < 2, hours <= 5, hours <= 10], [1, 2, 3], default=4)
        data["study_time"] = pd.Series(bands, index=data.index).where(hours.notna())

    answers = data["higher_education"].astype(str).str.strip().str.lower()
    data["higher_education"] = answers.map(
        {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    return data


A = get_model()
model = A["model"]

st.title("Predict for a whole class")
st.write(
    "Upload a CSV file with one row per student. The app predicts every student's final grade "
    "and lists the students predicted to fall below the pass mark."
)

# Pass mark and display scale. Saved so that the other pages use them too.
st.session_state.setdefault("pass_input", st.session_state.get("pass_percent", 50))
st.session_state.setdefault("scale_input", st.session_state.get("school_scale", MAX_GRADE))
c1, c2 = st.columns(2)
st.session_state["pass_percent"] = c1.number_input("Pass mark (%)", 1, 99, key="pass_input")
st.session_state["school_scale"] = c2.number_input("Show grades out of", 10, 1000, key="scale_input")

template = pd.DataFrame({
    "student": ["Student 1", "Student 2", "Student 3"],
    "study_time": [2, 3, 1],
    "absences": [4, 0, 12],
    "failures": [0, 0, 2],
    "higher": ["yes", "yes", "no"],
    "grade_1": [11, 15, 7],
    "grade_2": [12, 16, 6],
})

with st.expander("What the file should look like"):
    st.markdown(
        """
Your columns can have any names, because you match them after uploading. The file needs study time
(1 to 4, hours per day or hours per week), absences, past failures (0 to 3), whether the student wants higher
education (yes or no) and two earlier grades. A final grade is optional and is used to check accuracy.
"""
    )
    st.dataframe(template, hide_index=True, width="stretch")
    st.download_button("Download this example file", template.to_csv(index=False).encode("utf-8"),
                       file_name="class_example.csv", mime="text/csv")

source = st.radio("Data", ["Upload a file", "Use the test students from the dataset"], horizontal=True)

if source == "Upload a file":
    uploaded = st.file_uploader("Upload a CSV file", type="csv")
    if uploaded is None:
        st.info("Upload a CSV file to continue.")
        st.stop()
    try:
        # sep=None detects commas or semicolons
        data = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        st.error("The file could not be read as a CSV.")
        st.stop()
else:
    data = A["test_df"].copy()
    st.caption("These students were not used to train the model.")

# ---------------------------------------------------------------- Check the file
if source == "Upload a file":
    data.columns = [str(c).strip() for c in data.columns]
    data = match_columns(data, uploaded.file_id)

for col in FEATURES:
    data[col] = pd.to_numeric(data[col], errors="coerce")

empty_rows = data[FEATURES].isna().any(axis=1)
out_of_range = pd.Series(False, index=data.index)
for col, (low, high) in LIMITS.items():
    out_of_range |= (data[col] < low) | (data[col] > high)

# These inputs must be whole numbers
for col in ["study_time", "failures", "higher_education"]:
    out_of_range |= data[col].notna() & (data[col] % 1 != 0)

skipped = empty_rows | out_of_range
if skipped.any():
    st.warning(f"{int(skipped.sum())} rows were skipped because a value is missing or outside the allowed range.")
data = data[~skipped]
row_numbers = data.index + 1  # position in the uploaded file
data = data.reset_index(drop=True)

if data.empty:
    st.error("There are no valid rows to predict.")
    st.stop()

# ---------------------------------------------------------------- Predict
pred = np.clip(model.predict(data[FEATURES]), 0, MAX_GRADE)

out = data.copy()
out["Predicted final grade"] = pred.round(1)
out["Status"] = np.where(pred >= pass_mark(), "Pass", "At risk")



def main_reason(row):
    """The one or two inputs pulling this student furthest below an average student."""
    effect = pd.Series((row[FEATURES] - A["feature_means"]).values * model.coef_, index=FEATURES)
    reasons = []
    for name in effect[effect < -0.05].sort_values().index[:2]:
        value = int(row[name])
        if name == "study_time":
            value = STUDY_LABELS[value].lower()
        elif name == "higher_education":
            value = "yes" if value else "no"
        reasons.append(f"{NICE_NAMES[name]}: {value}")
    return "; ".join(reasons) or "No single weak input"


out["Main reason"] = [main_reason(row) if row["Status"] == "At risk" else "" for _, row in out.iterrows()]
out["Borderline"] = ["Yes" if is_borderline(p) else "" for p in pred]
out["Suggested support"] = [
    "; ".join(suggestions(row)) if row["Status"] == "At risk" or row["Borderline"] else ""
    for _, row in out.iterrows()
]
out.insert(0, "Row in file", row_numbers)

st.session_state["class_results"] = out.copy()  # used by the dashboard

has_actual = "final_score" in out.columns
if has_actual:
    out["final_score"] = pd.to_numeric(out["final_score"], errors="coerce")
    out["Error"] = (out["Predicted final grade"] - out["final_score"]).round(1)

# Put the prediction next to the student's name, before the inputs
id_cols = [c for c in out.columns
           if c not in FEATURES + ["higher", "final_score", "Predicted final grade", "Status", "Borderline", "Main reason", "Suggested support", "Error"]]
tail = [c for c in ["higher", "final_score", "Error"] if c in out.columns]
out = out[id_cols + ["Predicted final grade", "Status", "Borderline", "Main reason",
                     "Suggested support"] + FEATURES + tail]

# Also show the prediction on the school's own total marks
scaled = []
if school_scale() != MAX_GRADE:
    scaled = [f"Predicted out of {school_scale()}"]
    out.insert(out.columns.get_loc("Predicted final grade") + 1, scaled[0],
               (out["Predicted final grade"] * school_scale() / MAX_GRADE).round(1))

st.write("")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Students", len(out))
c2.metric("Average predicted grade", f"{out['Predicted final grade'].mean():.1f}")
c3.metric("Predicted to pass", int((out["Status"] == "Pass").sum()))
c4.metric("At risk", int((out["Status"] == "At risk").sum()))

st.write("")
left, right = st.columns(2, gap="large")

with left:
    st.subheader("Predicted grades")
    hist = alt.Chart(out).mark_bar(color=PRIMARY).encode(
        x=alt.X("Predicted final grade:Q", bin=alt.Bin(maxbins=15), title="Predicted final grade"),
        y=alt.Y("count():Q", title="Number of students"),
    )
    line = alt.Chart(pd.DataFrame({"x": [pass_mark()]})).mark_rule(
        color=NEGATIVE, strokeDash=[6, 4]
    ).encode(x="x:Q")
    show_chart(hist + line, 280)
    st.caption(f"The dashed line marks the pass mark ({pass_mark():g}).")

with right:
    st.subheader("Students at risk")
    at_risk = out[out["Status"] == "At risk"].sort_values("Predicted final grade")
    if at_risk.empty:
        st.success("No student is predicted to fall below the pass mark.")
    else:
        st.dataframe(at_risk[id_cols[:3] + ["Predicted final grade"] + scaled + ["Main reason", "Suggested support"]],
                     width="stretch", height=280, hide_index=True)

borderline_count = int((out["Borderline"] == "Yes").sum())
if borderline_count:
    st.info(f"Borderline students (within {MARGIN} point of the pass mark): {borderline_count}. "
            "A small model error could change their result.")

if has_actual and out["final_score"].notna().sum() >= 2:
    known = out.dropna(subset=["final_score"])
    st.subheader("Accuracy on this file")
    a1, a2, a3 = st.columns(3)
    a1.metric("MAE", f"{mean_absolute_error(known['final_score'], known['Predicted final grade']):.2f}")
    a2.metric("RMSE", f"{np.sqrt(mean_squared_error(known['final_score'], known['Predicted final grade'])):.2f}")
    a3.metric("R²", f"{r2_score(known['final_score'], known['Predicted final grade']):.3f}")

st.subheader("All results")
c1, c2, c3 = st.columns([2, 1.3, 1])
search = c1.text_input("Search", placeholder="Name or ID")
order = c2.selectbox("Sort by", ["File order", "Lowest grade first", "Highest grade first"])
only_risk = c3.toggle("Only at-risk students")
only_border = c3.toggle("Only borderline")

shown = out
if search.strip():
    name_cols = [c for c in id_cols
                 if "name" in c.lower() or c.lower() == "id" or c.lower().endswith("_id")]
    text = shown[name_cols or id_cols].astype(str)
    found = text.apply(lambda col: col.str.contains(search.strip(), case=False, regex=False))
    shown = shown[found.any(axis=1)]
if only_risk:
    shown = shown[shown["Status"] == "At risk"]
if only_border:
    shown = shown[shown["Borderline"] == "Yes"]
if order != "File order":
    shown = shown.sort_values("Predicted final grade", ascending=order == "Lowest grade first")

st.caption(f"Showing {len(shown)} of {len(out)} students")
st.dataframe(shown, width="stretch", height=360, hide_index=True)

# ---------------------------------------------------------------- Report
columns = id_cols[:3] + ["Predicted final grade"] + scaled + ["Status", "Borderline", "Main reason",
                         "Suggested support"]
report_rows = out.sort_values("Predicted final grade")[columns]
report = f"""<!doctype html><html><head><meta charset="utf-8"><title>Class report</title><style>
body {{font-family: Arial, sans-serif; margin: 32px; color: #1B1B3A;}}
table {{border-collapse: collapse; width: 100%; font-size: 13px;}}
th, td {{border: 1px solid #ccc; padding: 6px 8px; text-align: left;}}
th {{background: #EEEDFB;}}
</style></head><body>
<h1>Class performance report</h1>
<p><b>Students:</b> {len(out)} &nbsp; <b>Average predicted grade:</b> {show_grade(out['Predicted final grade'].mean())}
&nbsp; <b>Predicted to pass:</b> {int((out['Status'] == 'Pass').sum())} &nbsp; <b>At risk:</b> {int((out['Status'] == 'At risk').sum())}</p>
<p>Grades are model estimates, not guaranteed results. The main reason shows what lowers the model's
prediction most compared with an average student. It is not proof of cause.
Suggested support comes from simple fixed rules, so use your own judgement.</p>
{report_rows.to_html(index=False)}
</body></html>"""

d1, d2 = st.columns(2)
d1.download_button("Download class report", report.encode("utf-8"),
                   file_name="class_report.html", mime="text/html", type="primary")
d2.download_button("Download all data (CSV)", out.to_csv(index=False).encode("utf-8"),
                   file_name="predictions.csv", mime="text/csv")

# ---------------------------------------------------------------- Study assistant
st.subheader("Make a study plan")
labels = [s for s in predicted_students() if not s.endswith("(Predict page)")]
chosen_student = st.selectbox("Student", labels)
if st.button("Open study assistant"):
    st.session_state["study_student"] = chosen_student
    st.switch_page("views/study.py")
