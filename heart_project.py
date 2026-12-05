"""Heart disease project. Put heart.csv in the same folder, then run:  python heart_project.py"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("heart.csv", na_values=["?", " ", ""])
df = df.apply(pd.to_numeric, errors="coerce")
print("Raw rows:", len(df), " Columns:", list(df.columns))

target = next((c for c in ["target", "num", "HeartDisease", "output", "condition"] if c in df.columns), df.columns[-1])
dups = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Duplicate rows removed:", dups, " Rows now:", len(df))
miss = df.isna().sum()
print("Missing values:", miss[miss > 0].to_dict() or "none")

# ---- check what the target means (people with heart disease have a LOWER max heart rate) ----
df[target] = (df[target] > 0).astype(int)
if "thalach" in df.columns:
    m1 = df.loc[df[target] == 1, "thalach"].mean()
    m0 = df.loc[df[target] == 0, "thalach"].mean()
    print(f"Mean max heart rate: target=1 -> {m1:.1f}, target=0 -> {m0:.1f}")
    if m1 > m0:
        df[target] = 1 - df[target]
        print(">> In this file target=1 looks like 'NO disease'. Labels were flipped so that 1 = heart disease.")
    else:
        print(">> target=1 looks like 'heart disease'. Labels kept.")

X, y = df.drop(columns=[target]), df[target]
print(f"Heart disease (1): {int((y == 1).sum())}   No disease (0): {int((y == 0).sum())}")


def pipe(model, scale=False):
    steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps, model)


models = {
    "Logistic Regression": pipe(LogisticRegression(max_iter=2000), scale=True),
    "Decision Tree": pipe(DecisionTreeClassifier(max_depth=4, random_state=42)),
    "Random Forest": pipe(RandomForestClassifier(n_estimators=200, random_state=42)),
}

# ---- 1) one 80/20 split ----
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("\nSINGLE SPLIT (test accuracy): train", len(Xtr), " test", len(Xte))
for n, m in models.items():
    m.fit(Xtr, ytr)
    print(f"  {n}: {accuracy_score(yte, m.predict(Xte)):.3f}")

# ---- 2) 5-fold cross-validation (positive class = heart disease) ----
scoring = ["accuracy", "precision", "recall", "f1"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for n, m in models.items():
    r = cross_validate(m, X, y, cv=cv, scoring=scoring)
    row = {"Model": n}
    for k in scoring:
        row[k] = r["test_" + k].mean()
        row[k + "_std"] = r["test_" + k].std()
    rows.append(row)
res = pd.DataFrame(rows).set_index("Model")
print("\n5-FOLD CROSS-VALIDATION (mean and std)")
print(res.round(3).to_string())
res.round(4).to_csv("cv_results.csv")

# ---- charts ----
plt.figure(figsize=(4, 3))
y.map({0: "No disease", 1: "Disease"}).value_counts().plot(kind="bar", color=["#1f6fbf", "#c8960c"])
plt.title("Number of patients per class"); plt.xticks(rotation=0); plt.tight_layout()
plt.savefig("chart1_class_counts.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(6, 3.2)); w = 0.2
for i, k in enumerate(scoring):
    ax.bar([j + i * w for j in range(3)], res[k], w, yerr=res[k + "_std"], label=k, capsize=2)
ax.set_xticks([j + 1.5 * w for j in range(3)]); ax.set_xticklabels(res.index)
ax.set_ylim(0.5, 1.0); ax.legend(ncol=4, fontsize=7); ax.set_title("5-fold cross-validation results")
plt.tight_layout(); plt.savefig("chart2_cv_comparison.png", dpi=200); plt.close()

rf = models["Random Forest"].fit(X, y)
imp = pd.Series(rf[-1].feature_importances_, index=X.columns).sort_values().tail(10)
plt.figure(figsize=(6, 3.5)); imp.plot(kind="barh", color="#1f6fbf")
plt.title("Feature importance (Random Forest)"); plt.tight_layout()
plt.savefig("chart3_feature_importance.png", dpi=200); plt.close()
print("\nTop features:")
print(imp.sort_values(ascending=False).round(3).to_string())
print("\nSaved: cv_results.csv, chart1_class_counts.png, chart2_cv_comparison.png, chart3_feature_importance.png")
