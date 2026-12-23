import pickle
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.plotting import plot_decision_regions
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load & drop redundant index column
df = pd.read_csv("placement.csv")
if "si_no" in df.columns:
    df = df.drop(columns=["si_no"])
else:
    df = df.iloc[:, 1:]

features = ["cgpa", "iq"]
target = "placement"
X = df[features]
y = df[target]

# Check linear correlations before modeling
print("Correlation Matrix:")
print(df.corr(numeric_only=True).round(3))
print()

# 2. Compare linear vs. nonlinear models with leakage-free pipelines
models = {
    "LogisticRegression": LogisticRegression(random_state=42),
    "SVC (RBF)": SVC(probability=True, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []

for name, estimator in models.items():
    model_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", estimator),
    ])
    scores = cross_val_score(model_pipe, X, y, cv=cv, scoring="accuracy")
    rows.append({
        "model": name,
        "cv_mean": round(float(scores.mean()), 4),
        "cv_std": round(float(scores.std()), 4),
    })

comparison_df = pd.DataFrame(rows).sort_values("cv_mean", ascending=False)
print("5-Fold Stratified CV Comparison:")
print(comparison_df.to_string(index=False))
comparison_df.to_csv("model_comparison.csv", index=False)

# 3. Holdout check on LogisticRegression (90/10 stratified split)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(random_state=42)),
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, stratify=y, random_state=42
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(f"\nLogisticRegression Holdout Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# 4. Fit final pipeline on full dataset for deployment
pipe.fit(X, y)
with open("placement_pipeline.pkl", "wb") as f:
    pickle.dump(pipe, f)

# 5. Save decision boundary plot on scaled space
X_scaled = pipe.named_steps["scaler"].transform(X)
fig, ax = plt.subplots(figsize=(7, 5))
plot_decision_regions(X_scaled, y.to_numpy(), clf=pipe.named_steps["clf"], legend=2, ax=ax)
ax.set_xlabel("cgpa (standardized)")
ax.set_ylabel("iq (standardized)")
ax.set_title("Logistic Regression Decision Boundary")
fig.tight_layout()
fig.savefig("decision_boundary.png", dpi=150)
plt.close(fig)