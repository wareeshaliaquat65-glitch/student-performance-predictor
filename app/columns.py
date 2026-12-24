"""Matching the columns of an uploaded file to the model inputs."""
import numpy as np
import pandas as pd
import streamlit as st

from common import FEATURES, MAX_GRADE, NICE_NAMES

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
    "study_time": ["studytime", "studyhours", "hoursstudied", "weeklystudyhours"],
    "absences": ["absences", "absence", "classesmissed", "daysabsent"],
    "failures": ["failures", "pastfailures", "previousfailures"],
    "higher_education": ["highereducation", "higher", "wantshighereducation"],
    "grade_1": ["grade1", "g1", "firstperiodgrade", "midterm1"],
    "grade_2": ["grade2", "g2", "secondperiodgrade", "midterm2"],
    "final_score": ["finalscore", "g3", "finalgrade"],
}


def match_columns(raw, file_key, need_final=False):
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
        label = NICE_NAMES[name] + (" (optional)" if name == "final_score" and not need_final else "")
        chosen[name] = boxes[i % 3].selectbox(
            label, columns, index=columns.index(guess) if guess else None,
            placeholder="Choose a column", key=f"{file_key}_{name}",
        )

    left, right = st.columns(2)
    out_of = left.number_input("Grades in your file are out of", 1, 1000, MAX_GRADE,
                               key=f"{file_key}_out_of")
    in_hours = right.checkbox("My study time column is in hours per week", key=f"{file_key}_hours")

    needed = FEATURES + (["final_score"] if need_final else [])
    unmatched = [NICE_NAMES[f] for f in needed if chosen[f] is None]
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

    # Convert grades to the 0 to 20 scale the model was trained on
    for name in ["grade_1", "grade_2", "final_score"]:
        if name in data.columns:
            data[name] = pd.to_numeric(data[name], errors="coerce") * MAX_GRADE / out_of

    if in_hours:
        hours = pd.to_numeric(data["study_time"], errors="coerce")
        bands = np.select([hours < 2, hours <= 5, hours <= 10], [1, 2, 3], default=4)
        data["study_time"] = pd.Series(bands, index=data.index).where(hours >= 0)

    answers = data["higher_education"].astype(str).str.strip().str.lower()
    data["higher_education"] = answers.map(
        {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    return data
