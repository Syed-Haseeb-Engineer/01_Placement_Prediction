# Student Placement Predictor

End-to-end binary classification project predicting student placement from `cgpa` and `iq`, packaged as a leakage-free scikit-learn `Pipeline` and served with Streamlit.

## Key Findings (Honest UX)
- Dataset: `placement.csv` (100 rows; columns `si_no`, `cgpa`, `iq`, `placement`; `si_no` dropped before modeling).
- Correlations with `placement`: `cgpa` = `0.822`, `iq` = `-0.083` (near-zero linear signal; `cgpa` vs `iq` = `-0.099`).
- Fitted `LogisticRegression` weights (on standardized features): `cgpa` coef `3.3523`, `iq` coef `-0.0636`, intercept `0.0003`.
- 5-Fold Stratified CV (`StandardScaler` + estimator inside each fold):
  - `KNN (k=5)`: `0.93` (+/- `0.0510`)
  - `SVC (RBF)`: `0.92` (+/- `0.0510`)
  - `RandomForest`: `0.92` (+/- `0.0400`)
  - `LogisticRegression`: `0.91` (+/- `0.0663`)

## Project Layout
- `train.py` — Loads data, runs 5-fold stratified CV benchmarks, fits final `Pipeline`, saves `placement_pipeline.pkl` and `decision_boundary.png`.
- `app.py` — Streamlit UI with OOD warnings, log-odds contribution bar chart, CV table, boundary plot, and CSV preview.
- `test.py` — Quick inspection script for `scaler.mean_`, `scaler.scale_`, `clf.coef_`, and `clf.intercept_`.
- `End_To_End_ML.ipynb` — Original exploratory notebook kept for reference.
- `requirements.txt` — Runtime dependencies (`streamlit`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`).

## Run Locally (`math-env`)
```bash
conda activate math-env
python train.py
python test.py
streamlit run app.py
