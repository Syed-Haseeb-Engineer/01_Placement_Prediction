import pickle
import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.plotting import plot_decision_regions
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

# 2. Build leakage-free pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(random_state=42)),
])

# 3. Honest 5-fold CV (scales inside each fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# 4. Holdout check (matching your 90/10 split ratio, now reproducible)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, stratify=y, random_state=42
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(f"Holdout Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# 5. Fit on full dataset for deployment (or keep pipe from step 4 if preferred)
pipe.fit(X, y)
with open("placement_pipeline.pkl", "wb") as f:
    pickle.dump(pipe, f)

# 6. Save decision boundary plot on scaled space for the UI
X_scaled = pipe.named_steps["scaler"].transform(X)
fig, ax = plt.subplots(figsize=(7, 5))
plot_decision_regions(X_scaled, y.to_numpy(), clf=pipe.named_steps["clf"], legend=2, ax=ax)
ax.set_xlabel("cgpa (standardized)")
ax.set_ylabel("iq (standardized)")
ax.set_title("Logistic Regression Decision Boundary")
fig.tight_layout()
fig.savefig("decision_boundary.png", dpi=150)
plt.close(fig)