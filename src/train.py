"""Preprocess, engineer features, compare models, save the best one."""
import json
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from features import add_features

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/telco_churn.csv").drop_duplicates("customerID")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
y = (df.pop("Churn") == "Yes").astype(int)
X = df.drop(columns="customerID")

sample = add_features(X)
num = sample.select_dtypes("number").columns.tolist()
cat = [c for c in sample.columns if c not in num]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)], sparse_threshold=0)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Neural Network (MLP)": MLPClassifier((32, 16), alpha=0.01, early_stopping=True,
                                          max_iter=500, random_state=42),
}
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

rows, fitted = [], {}
for name, clf in models.items():
    pipe = Pipeline([("feat", FunctionTransformer(add_features)), ("prep", prep), ("clf", clf)])
    auc_cv = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
    fitted[name] = pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    rows.append({"model": name, "cv_auc": auc_cv, "test_auc": roc_auc_score(yte, p),
                 "accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
                 "recall": recall_score(yte, pred), "f1": f1_score(yte, pred)})

res = pd.DataFrame(rows).sort_values("cv_auc", ascending=False).round(4)
best = res.iloc[0]["model"]          # chosen on CV only, not on test data
model = fitted[best]
joblib.dump(model, ROOT / "models/churn_model.joblib")
res.to_csv(ROOT / "reports/model_comparison.csv", index=False)

p = model.predict_proba(Xte)[:, 1]
out = Xte.assign(actual=yte, churn_probability=p.round(4))
out.to_csv(ROOT / "reports/test_predictions.csv", index=False)
imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=42)
top = pd.Series(imp.importances_mean, index=X.columns).nlargest(10)
json.dump({"best_model": best, "rows": len(df), "churn_rate": float(y.mean())},
          open(ROOT / "reports/summary.json", "w"), indent=2)

def save(name):
    plt.tight_layout(); plt.savefig(ROOT / f"reports/{name}.png", dpi=130); plt.close()

ax = plt.gca()
for n, m in fitted.items():
    RocCurveDisplay.from_estimator(m, Xte, yte, ax=ax, name=n)
save("roc_curves")
ConfusionMatrixDisplay.from_predictions(yte, p >= 0.5, display_labels=["Stay", "Churn"]); save("confusion_matrix")
top[::-1].plot.barh(title="Top features"); save("feature_importance")
print(res.to_string(index=False)); print("Best:", best); print(top)
