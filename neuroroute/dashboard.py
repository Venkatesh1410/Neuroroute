"""A second view of the same planner, for people who want Streamlit.

    streamlit run neuroroute/dashboard.py --server.port 8743 --server.address 127.0.0.1
"""

from __future__ import annotations

import json

import streamlit as st

from neuroroute.loop import run_query
from neuroroute.runtime import STUDY_PATH

st.set_page_config(page_title="NeuroRoute", layout="wide")
st.title("NeuroRoute")
st.caption("Same planner as the main console. Tiers are simulated unless NEUROROUTE_BACKEND=live. Demo: https://youtu.be/RpKueBiyBvw")

query = st.text_area("Question", "What is the capital of Japan?")
pin = st.selectbox("First path", ["", "P1", "P2", "P5", "P8"], format_func=lambda value: value or "Estimator chooses")
if st.button("Route", type="primary"):
    trace = run_query(query, pin_first=pin or None)
    if trace["abstained"]:
        st.warning(trace["answer"] or trace["abstain_reason"])
    else:
        st.success(trace["answer"])
    st.write(trace["stop_reason"])
    st.metric("Cost", f"${trace['cost_usd']:.5f}")
    st.metric("Reference latency", f"{trace['latency_ms']:.0f} ms")
    for step in trace["steps"]:
        st.markdown(f"**{step['title']}**")
        st.write(step["reason"])

if STUDY_PATH.exists():
    study = json.loads(STUDY_PATH.read_text())
    st.header("Test cut")
    st.dataframe(
        [
            {
                "method": row["label"],
                "accuracy": round(row["accuracy"], 3),
                "mean cost": round(row["cost"], 5),
                "median latency ms": round(row["latency_ms"]),
            }
            for row in study["methods"]
        ],
        use_container_width=True,
    )
