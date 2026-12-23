import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Placement Predictor", page_icon="🎓", layout="centered")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "placement_pipeline.pkl"
PLOT_PATH = BASE_DIR / "decision_boundary.png"
DATA_PATH = BASE_DIR / "placement.csv"
BENCHMARK_PATH = BASE_DIR / "model_comparison.csv"


@st.cache_resource
def load_pipeline():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


pipe = load_pipeline()
scaler = pipe.named_steps["scaler"]
clf = pipe.named_steps["clf"]

st.title("Student Placement Predictor")
st.caption("End-to-end scikit-learn Pipeline (StandardScaler + LogisticRegression)")

col1, col2 = st.columns(2)
with col1:
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=6.8, step=0.1)
with col2:
    iq = st.number_input("IQ Score", min_value=0.0, max_value=250.0, value=123.0, step=1.0)

if st.button("Predict Placement", type="primary"):
    input_df = pd.DataFrame([[cgpa, iq]], columns=["cgpa", "iq"])
    pred = int(pipe.predict(input_df)[0])
    prob_placed = float(pipe.predict_proba(input_df)[0][1])

    # Out-of-distribution (OOD) guard based on training ranges
    ood_warnings = []
    if iq < 50 or iq > 200:
        ood_warnings.append("IQ is outside the typical training range (37–233; flag zone <50 or >200).")
    if cgpa < 3.0 or cgpa > 9.0:
        ood_warnings.append("CGPA is outside the typical training range (3.3–8.5; flag zone <3 or >9).")
    for msg in ood_warnings:
        st.warning(f"OOD Warning: {msg}")

    if pred == 1:
        st.success(f"Likely to be Placed — Probability: {prob_placed * 100:.1f}%")
    else:
        st.info(f"Unlikely to be Placed — Probability of Placement: {prob_placed * 100:.1f}%")

    # Feature-contribution breakdown in log-odds space
    z = (input_df.to_numpy(dtype=float)[0] - scaler.mean_) / scaler.scale_
    contrib_cgpa = float(z[0] * clf.coef_[0][0])
    contrib_iq = float(z[1] * clf.coef_[0][1])
    intercept = float(clf.intercept_[0])
    logit = contrib_cgpa + contrib_iq + intercept

    st.subheader("Why This Prediction Happened (Log-Odds)")
    st.caption(
        f"z·w → CGPA: {contrib_cgpa:+.2f} | IQ: {contrib_iq:+.2f} | "
        f"Intercept: {intercept:+.2f} | Total logit: {logit:+.2f}"
    )

    fig, ax = plt.subplots(figsize=(6, 2.6))
    names = ["CGPA (z·w)", "IQ (z·w)"]
    vals = [contrib_cgpa, contrib_iq]
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in vals]
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to log-odds (positive → favors placement)")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with st.expander("Model Benchmark (5-Fold Stratified CV)"):
    if BENCHMARK_PATH.exists():
        st.dataframe(pd.read_csv(BENCHMARK_PATH), width="stretch", hide_index=True)
    else:
        st.caption("Run `python train.py` to generate `model_comparison.csv`.")

with st.expander("Model Visuals & Dataset Preview"):
    if PLOT_PATH.exists():
        st.image(str(PLOT_PATH), width="stretch")
    if DATA_PATH.exists():
        st.dataframe(pd.read_csv(DATA_PATH).head(10), width="stretch")