import pickle
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Placement Predictor", page_icon="🎓", layout="centered")

MODEL_PATH = Path(__file__).parent / "placement_pipeline.pkl"
PLOT_PATH = Path(__file__).parent / "decision_boundary.png"
DATA_PATH = Path(__file__).parent / "placement.csv"


@st.cache_resource
def load_pipeline():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


pipe = load_pipeline()

st.title("Student Placement Predictor")
st.caption("End-to-end scikit-learn Pipeline (StandardScaler + LogisticRegression)")

col1, col2 = st.columns(2)
with col1:
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=6.8, step=0.1)
with col2:
    iq = st.number_input("IQ Score", min_value=30.0, max_value=250.0, value=123.0, step=1.0)

if st.button("Predict Placement", type="primary"):
    input_df = pd.DataFrame([[cgpa, iq]], columns=["cgpa", "iq"])
    pred = int(pipe.predict(input_df)[0])
    prob_placed = float(pipe.predict_proba(input_df)[0][1])

    if pred == 1:
        st.success(f"Likely to be Placed — Probability: {prob_placed * 100:.1f}%")
    else:
        st.warning(f"Unlikely to be Placed — Probability of Placement: {prob_placed * 100:.1f}%")

with st.expander("Model Visuals & Dataset Preview"):
    if PLOT_PATH.exists():
        st.image(str(PLOT_PATH), use_container_width=True)
    if DATA_PATH.exists():
        st.dataframe(pd.read_csv(DATA_PATH).head(10), use_container_width=True)