import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import pandas as pd
import streamlit as st

from common import MAX_GRADE, NEGATIVE, PRIMARY, get_model, show_chart

A = get_model()
metrics, results = A["metrics"], A["results"]

st.title("Model performance")
st.write(f"Measured on {A['n_test']} students the model did not see during training.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Average error (MAE)", f"{metrics['MAE']:.2f}")
c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
c3.metric("R²", f"{metrics['R2']:.3f}")
c4.metric("Within 1 point", f"{(results['Error'].abs() <= 1).mean() * 100:.0f}%")

st.write("")
left, right = st.columns(2, gap="large")

with left:
    st.subheader("Actual vs predicted grades")
    scale = alt.Scale(domain=[0, MAX_GRADE])
    points = alt.Chart(results).mark_circle(size=70, opacity=0.5, color=PRIMARY).encode(
        x=alt.X("Actual:Q", scale=scale, title="Actual final grade"),
        y=alt.Y("Predicted:Q", scale=scale, title="Predicted final grade"),
        tooltip=["Actual", "Predicted", "Error"],
    )
    line = alt.Chart(pd.DataFrame({"x": [0, MAX_GRADE]})).mark_line(
        color=NEGATIVE, strokeDash=[6, 4]
    ).encode(x="x:Q", y="x:Q")
    show_chart(points + line, 340)
    st.caption("Points on the dashed line are perfect predictions.")

with right:
    st.subheader("Size of the errors")
    errors = alt.Chart(results).mark_bar(color=PRIMARY).encode(
        x=alt.X("Error:Q", bin=alt.Bin(maxbins=20), title="Predicted minus actual"),
        y=alt.Y("count():Q", title="Number of students"),
    )
    show_chart(errors, 340)
    st.caption("Most bars close to zero means most predictions are close.")

with st.expander("What the metrics mean"):
    st.markdown(
        """
- **MAE** is the average gap between actual and predicted grades. Lower is better.
- **RMSE** is similar, but large mistakes count more. Lower is better.
- **R²** is the share of the variation in final grades that the model explains. Closer to 1 is better.
"""
    )
