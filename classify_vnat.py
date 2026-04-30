"""
VNAT Traffic Classification — Tables 1 & 2 + paper-ready extras
================================================================
Usage:
    python classify_vnat.py                          # expects VNAT_Feature_Dataframe_release_1.h5
    python classify_vnat.py path/to/file.h5          # or pass the path explicitly

Outputs (all written to the same directory as the script):
    results_table1.csv          – overall accuracy / macro-F1 (Table 1)
    results_table2.csv          – per-class precision/recall/F1 for DT (Table 2)
    results_feature_importance.csv – top feature importances from DT
    results_confusion_matrix.csv   – confusion matrix for DT
    results_class_distribution.csv – samples per class (useful for paper body)
    results_summary.txt         – human-readable digest of everything above

Requirements: pandas, scikit-learn, tables (PyTables)
    pip install pandas scikit-learn tables
"""

import sys
import os
import warnings
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)

warnings.filterwarnings("ignore")

# ── 0. locate file ───────────────────────────────────────────────────────────
DEFAULT_FILE = "VNAT_Feature_Dataframe_release_1.h5"
h5_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE

if not os.path.exists(h5_path):
    sys.exit(f"ERROR: '{h5_path}' not found.\n"
             f"Download from:\n"
             f"  https://archive.ll.mit.edu/datasets/vnat/VNAT_Feature_Dataframe_release_1.h5\n"
             f"then re-run:  python classify_vnat.py <path_to_file>")

out_dir = os.path.dirname(os.path.abspath(__file__))

# ── 1. load & inspect ────────────────────────────────────────────────────────
print(f"Loading {h5_path} ...")
store = pd.HDFStore(h5_path, mode="r")
keys  = store.keys()
print(f"  HDF5 keys found: {keys}")

# try the first key; almost always there's only one
df = store[keys[0]]
store.close()

print(f"  Shape: {df.shape}")
print(f"  Columns ({len(df.columns)}): {list(df.columns)}\n")

# ── 2. identify the label column ─────────────────────────────────────────────
# The VNAT feature dataframe encodes labels in columns whose names contain
# recognisable keywords. We try a prioritised list.
LABEL_CANDIDATES = [
    "category", "app_category", "label", "class", "app",
    "traffic_category", "application", "vpn_label", "traffic_type"
]

label_col = None
for cand in LABEL_CANDIDATES:
    matches = [c for c in df.columns if cand.lower() in c.lower()]
    if matches:
        # prefer an exact match; otherwise take the first partial match
        exact = [m for m in matches if m.lower() == cand.lower()]
        label_col = (exact or matches)[0]
        break

# fallback: pick the only non-numeric column (if exactly one exists)
if label_col is None:
    non_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if len(non_num) == 1:
        label_col = non_num[0]

if label_col is None:
    # last resort: pick column with lowest cardinality that looks categorical
    cats = [(c, df[c].nunique()) for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 20]
    if cats:
        label_col = min(cats, key=lambda x: x[1])[0]

if label_col is None:
    sys.exit("Could not auto-detect label column. "
             "Please inspect the file and set label_col manually.")

print(f"  Detected label column : '{label_col}'")
print(f"  Classes               : {sorted(df[label_col].unique())}\n")

# ── 3. select feature columns ────────────────────────────────────────────────
# Drop the label column plus any obvious ID / metadata columns
SKIP_KEYWORDS = ["label", "class", "category", "app", "vpn", "source",
                 "destination", "src", "dst", "ip", "port", "proto",
                 "timestamp", "time", "id", "index", "filename", "file",
                 "capture", "connection", "flow_id"]

feature_cols = []
for c in df.columns:
    if c == label_col:
        continue
    if any(kw in c.lower() for kw in SKIP_KEYWORDS):
        continue
    if pd.api.types.is_numeric_dtype(df[c]):
        feature_cols.append(c)

print(f"  Using {len(feature_cols)} numeric feature columns.")
print(f"  First 10: {feature_cols[:10]}\n")

# ── 4. clean data ─────────────────────────────────────────────────────────────
df_clean = df[feature_cols + [label_col]].copy()
df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)

n_before = len(df_clean)
df_clean.dropna(inplace=True)
n_after  = len(df_clean)
print(f"  Rows after dropping NaN/Inf: {n_after}  (dropped {n_before - n_after})\n")

X = df_clean[feature_cols].values
y = df_clean[label_col].values

# ── 5. class distribution ────────────────────────────────────────────────────
class_counts = pd.Series(y).value_counts().sort_index()
print("Class distribution (full dataset):")
for cls, cnt in class_counts.items():
    print(f"  {cls:<30} {cnt:>6}")
print()

# ── 6. split & scale ─────────────────────────────────────────────────────────
SEED = 42
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te  = scaler.transform(X_te)

# ── 7. train models ───────────────────────────────────────────────────────────
print("Training Logistic Regression (baseline) ...")
lr = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)
lr.fit(X_tr, y_tr)

print("Training Decision Tree (proposed) ...")
dt = DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=SEED)
dt.fit(X_tr, y_tr)

# ── 8. TABLE 1 — overall performance ─────────────────────────────────────────
results_t1 = []
for name, model in [("Logistic Regression (baseline)", lr),
                    ("Decision Tree (proposed)",        dt)]:
    pred = model.predict(X_te)
    acc  = accuracy_score(y_te, pred) * 100
    f1   = f1_score(y_te, pred, average="macro")
    results_t1.append({"Model": name,
                        "Accuracy (%)": round(acc, 1),
                        "Macro F1-Score": round(f1, 2)})

t1 = pd.DataFrame(results_t1)
print("\n--- Table 1. Overall performance ---")
print(t1.to_string(index=False))

# ── 9. TABLE 2 — per-class for Decision Tree ─────────────────────────────────
pred_dt = dt.predict(X_te)
report  = classification_report(y_te, pred_dt, output_dict=True)
classes = sorted(df_clean[label_col].unique())

rows_t2 = []
for cls in classes:
    r = report.get(str(cls), report.get(cls, {}))
    if r:
        rows_t2.append({
            "Traffic Category": cls,
            "Precision": round(r["precision"], 2),
            "Recall":    round(r["recall"],    2),
            "F1-Score":  round(r["f1-score"],  2),
            "Support":   int(r["support"]),
        })
t2 = pd.DataFrame(rows_t2)

print("\n--- Table 2. Per-class results (Decision Tree) ---")
print(t2.to_string(index=False))

# ── 10. FEATURE IMPORTANCE ───────────────────────────────────────────────────
fi = pd.DataFrame({
    "Feature":   feature_cols,
    "Importance": dt.feature_importances_
}).sort_values("Importance", ascending=False).reset_index(drop=True)
fi["Importance"] = fi["Importance"].round(4)

print("\n--- Top 15 feature importances (Decision Tree) ---")
print(fi.head(15).to_string(index=False))

# ── 11. CONFUSION MATRIX ─────────────────────────────────────────────────────
cm = confusion_matrix(y_te, pred_dt, labels=classes)
cm_df = pd.DataFrame(cm, index=classes, columns=classes)
cm_df.index.name = "True \\ Predicted"

print("\n--- Confusion Matrix (Decision Tree) ---")
print(cm_df.to_string())

# ── 12. CLASS DISTRIBUTION TABLE ─────────────────────────────────────────────
dist_df = class_counts.reset_index()
dist_df.columns = ["Traffic Category", "Total Flows"]
dist_df["Train Flows"] = [int(np.sum(y_tr == c)) for c in dist_df["Traffic Category"]]
dist_df["Test Flows"]  = [int(np.sum(y_te == c)) for c in dist_df["Traffic Category"]]

# ── 13. SUMMARY TEXT ─────────────────────────────────────────────────────────
lr_acc = t1.loc[t1["Model"].str.startswith("Logistic"), "Accuracy (%)"].values[0]
lr_f1  = t1.loc[t1["Model"].str.startswith("Logistic"), "Macro F1-Score"].values[0]
dt_acc = t1.loc[t1["Model"].str.startswith("Decision"), "Accuracy (%)"].values[0]
dt_f1  = t1.loc[t1["Model"].str.startswith("Decision"), "Macro F1-Score"].values[0]
best_class = t2.loc[t2["F1-Score"].idxmax(), "Traffic Category"]
worst_class = t2.loc[t2["F1-Score"].idxmin(), "Traffic Category"]
top_feat    = fi.iloc[0]["Feature"]

summary = f"""
VNAT TRAFFIC CLASSIFICATION — RESULTS SUMMARY
==============================================
Dataset file  : {h5_path}
Total samples : {n_after}
Features used : {len(feature_cols)}
Label column  : {label_col}
Classes       : {', '.join(str(c) for c in classes)}
Train/test    : 80% / 20% (stratified, random_state={SEED})

TABLE 1 — OVERALL PERFORMANCE
  Logistic Regression (baseline) : {lr_acc}% accuracy | macro F1 = {lr_f1}
  Decision Tree (proposed)       : {dt_acc}% accuracy | macro F1 = {dt_f1}
  Improvement over baseline      : +{round(dt_acc - lr_acc, 1)}pp accuracy | +{round(dt_f1 - lr_f1, 2)} F1

TABLE 2 — PER-CLASS RESULTS (Decision Tree)
{t2.to_string(index=False)}

FEATURE IMPORTANCE
  Most important feature : {top_feat} (importance = {fi.iloc[0]['Importance']})
  Top 5 features:
{fi.head(5).to_string(index=False)}

CLASS DISTRIBUTION
{dist_df.to_string(index=False)}

PAPER NOTES
  - Best classified category  : {best_class} (F1 = {t2.loc[t2['F1-Score'].idxmax(), 'F1-Score']})
  - Worst classified category : {worst_class} (F1 = {t2.loc[t2['F1-Score'].idxmin(), 'F1-Score']})
  - Decision Tree depth limit : 8 (min_samples_leaf=5)
  - Logistic Regression       : max_iter=1000, C=1.0 (L2), one-vs-rest
  - Scaling                   : StandardScaler (fit on train only)
"""

print(summary)

# ── 14. WRITE CSV + TXT FILES ────────────────────────────────────────────────
t1.to_csv(os.path.join(out_dir, "results_table1.csv"), index=False)
t2.to_csv(os.path.join(out_dir, "results_table2.csv"), index=False)
fi.to_csv(os.path.join(out_dir, "results_feature_importance.csv"), index=False)
cm_df.to_csv(os.path.join(out_dir, "results_confusion_matrix.csv"))
dist_df.to_csv(os.path.join(out_dir, "results_class_distribution.csv"), index=False)

summary_path = os.path.join(out_dir, "results_summary.txt")
with open(summary_path, "w") as f:
    f.write(summary)

print("\nFiles written:")
for fname in ["results_table1.csv", "results_table2.csv",
              "results_feature_importance.csv",
              "results_confusion_matrix.csv",
              "results_class_distribution.csv",
              "results_summary.txt"]:
    print(f"  {os.path.join(out_dir, fname)}")
