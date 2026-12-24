import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error

from columns import LIMITS, match_columns
from common import FEATURES, MAX_GRADE, TARGET, get_default_model, train

MIN_ROWS = 50

st.title("Train on your own data")
st.write("Upload past results, including final grades. Check the accuracy first, then decide "
         "whether to use the new model.")
st.caption("Leave out names and ID numbers. The model is kept only for this browser session.")

if "custom_model" in st.session_state:
    st.success("Your school's model is in use.")
    if st.button("Go back to the built-in model"):
        del st.session_state["custom_model"]
        st.rerun()

uploaded = st.file_uploader("Upload past results (CSV)", type="csv")
if uploaded is None:
    st.stop()
try:
    raw = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
except Exception:
    st.error("The file could not be read as a CSV.")
    st.stop()

raw.columns = [str(c).strip() for c in raw.columns]
data = match_columns(raw, f"train_{uploaded.file_id}", need_final=True)

for col in FEATURES + [TARGET]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

valid = data[FEATURES + [TARGET]].notna().all(axis=1)
for col, (low, high) in LIMITS.items():
    valid &= data[col].between(low, high)
for col in ["study_time", "failures", "higher_education"]:
    valid &= data[col] % 1 == 0
# Final grades of 0 are left out, the same as in the built-in model
valid &= (data[TARGET] > 0) & (data[TARGET] <= MAX_GRADE)

if (~valid).any():
    st.warning(f"{int((~valid).sum())} rows were skipped (missing, out of range, or final grade 0).")
data = data[valid]
if len(data) < MIN_ROWS:
    st.error(f"At least {MIN_ROWS} valid rows are needed. This file has {len(data)}.")
    st.stop()

new = train(data)

# Compare on the same unseen students
test = new["test_df"]
built_in = np.clip(get_default_model()["model"].predict(test[FEATURES]), 0, MAX_GRADE)
new_mae = new["metrics"]["MAE"]
built_in_mae = mean_absolute_error(test[TARGET], built_in)
simple_mae = mean_absolute_error(test[TARGET], test["grade_2"])

st.subheader("Accuracy before you use it")
st.write(f"Trained on {len(new['df']) - new['n_test']} students and tested on {new['n_test']} others. "
         "The error is in points out of 20, so lower is better.")
c1, c2, c3 = st.columns(3)
c1.metric("Your new model", f"{new_mae:.2f}")
c2.metric("Built-in model", f"{built_in_mae:.2f}")
c3.metric("Just using the second period grade", f"{simple_mae:.2f}")
st.write(f"R² of your new model: **{new['metrics']['R2']:.2f}**")

if new_mae >= min(built_in_mae, simple_mae):
    st.warning("The new model is not more accurate than the alternatives on these students.")
else:
    st.success("The new model had the lowest error on these students.")
if new["n_test"] < 30:
    st.caption("The test group is small, so these numbers could change a lot with more data.")

if st.button("Use this model", type="primary"):
    st.session_state["custom_model"] = new
    st.rerun()
