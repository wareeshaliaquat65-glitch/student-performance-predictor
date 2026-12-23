import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import numpy as np
import streamlit as st

from common import NEGATIVE, NICE_NAMES, PRIMARY, get_model, show_chart

A = get_model()
importance = A["importance"]

st.title("Feature importance")
st.subheader("Which inputs matter most")

imp = importance.rename(index=NICE_NAMES).reset_index()
imp.columns = ["Feature", "Importance"]
imp["Direction"] = np.where(imp["Importance"] >= 0, "Raises grade", "Lowers grade")

bars = alt.Chart(imp).mark_bar().encode(
    x=alt.X("Importance:Q", title="Effect on final grade (points)"),
    y=alt.Y("Feature:N", sort="-x", title=None),
    color=alt.Color("Direction:N", scale=alt.Scale(
        domain=["Raises grade", "Lowers grade"], range=[PRIMARY, NEGATIVE]),
        legend=alt.Legend(title=None, orient="bottom")),
    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
)
show_chart(bars, 300)

table = imp.assign(Size=imp["Importance"].abs()).sort_values("Size", ascending=False)
st.dataframe(table[["Feature", "Importance"]].round({"Importance": 3}),
             width="stretch", hide_index=True)
st.caption(
    "Importance is the model coefficient multiplied by the standard deviation of the input, "
    "so inputs on different scales can be compared. The two period grades are strongly "
    "correlated with each other, and these are associations, not proof of cause and effect."
)