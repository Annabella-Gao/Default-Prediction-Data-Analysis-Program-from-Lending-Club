# train_threshold_and_visualize.py
import math, os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.inspection import permutation_importance

# ------------------ Paths & config ------------------
BASE_DIR  = Path(__file__).resolve().parent
DATA_XLSX = BASE_DIR / "Data" / "filtered_loans.xlsx"
DATA_CSV  = BASE_DIR / "Data" / "filtered_loans.csv"   # optional fallback
OUT_DIR   = BASE_DIR / "Output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

READ_AS_CSV = False  # set True if you save Excel as CSV to avoid openpyxl
TARGET_COL  = "loan_status"  # 1 = bad, 0 = good
TEST_SIZE   = 0.25
RANDOM_SEED = 42
FPR_LIMIT   = 0.07
TPR_TARGET  = 0.50
TOP_K_FEATURES = 6

# ------------------ Load data ------------------
if READ_AS_CSV and DATA_CSV.exists():
    df = pd.read_csv(DATA_CSV)
else:
    # if openpyxl missing -> pip/conda install openpyxl, or set READ_AS_CSV=True
    df = pd.read_excel(DATA_XLSX)

y = df[TARGET_COL].astype(int)
X = df.drop(columns=[TARGET_COL])

# ------------------ Split ------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

# ------------------ Models ------------------
# Logistic: impute + scale + balanced LR
logit = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
    ("clf",     LogisticRegression(max_iter=2000, class_weight="balanced"))
])

# HGB:
hgb = HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_SEED)

logit.fit(X_train, y_train)
hgb.fit(X_train, y_train)

# ------------------ Validation scores & AUC ------------------
p_logit = logit.predict_proba(X_val)[:, 1]
p_hgb   = hgb.predict_proba(X_val)[:, 1]
auc_logit = roc_auc_score(y_val, p_logit)
auc_hgb   = roc_auc_score(y_val, p_hgb)

if auc_hgb >= auc_logit:
    chosen_name, y_scores, chosen_model = "HGB", p_hgb, hgb
else:
    chosen_name, y_scores, chosen_model = "Logit", p_logit, logit

# ------------------ Threshold search ------------------
fpr, tpr, thr = roc_curve(y_val, y_scores)
roc_table = pd.DataFrame({"thr": thr, "fpr": fpr, "tpr": tpr})
roc_table.to_csv(OUT_DIR / "threshold_grid.csv", index=False)

valid = roc_table[roc_table["fpr"] < FPR_LIMIT]
if not valid.empty:
    best_row = valid.sort_values(by=["tpr", "fpr"], ascending=[False, True]).iloc[0]
    status = "OK"
else:
    roc_table["viol"] = roc_table["fpr"] - FPR_LIMIT
    best_row = roc_table.sort_values(by=["viol", "tpr"], ascending=[True, False]).iloc[0]
    status = "UNMET"

best_thr, best_fpr, best_tpr = float(best_row["thr"]), float(best_row["fpr"]), float(best_row["tpr"])

# ------------------ Metrics at selected threshold ------------------
y_pred = (y_scores >= best_thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
final_tpr = tp / (tp + fn) if (tp + fn) else math.nan
final_fpr = fp / (fp + tn) if (fp + tn) else math.nan
precision = tp / (tp + fp) if (tp + fp) else math.nan

with open(OUT_DIR / "model_report.txt", "w") as f:
    f.write(f"Model: {chosen_name}\n")
    f.write(f"AUC Logit={auc_logit:.4f}, HGB={auc_hgb:.4f}\n")
    f.write(f"Threshold={best_thr:.6f}, TPR={final_tpr:.3f}, FPR={final_fpr:.3f}, Precision={precision:.3f}\n")
    f.write(f"Status={status} | Target: TPR≥{TPR_TARGET:.2f}, FPR<{FPR_LIMIT:.2f}\n")

# ------------------ ROC curve ------------------
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f'ROC {chosen_name} AUC={roc_auc_score(y_val, y_scores):.3f}')
plt.scatter([best_fpr], [best_tpr], s=64, label=f'Selected (FPR={best_fpr:.2%}, TPR={best_tpr:.2%})')
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve with Selected Point")
plt.legend(); plt.tight_layout()
plt.savefig(OUT_DIR / "roc_curve.png");
plt.show()
plt.close()

# ------------------ Feature importance (top-K) ------------------
feature_names = X.columns.tolist()

def top_features(model, model_name, k=TOP_K_FEATURES):
    if model_name == "Logit":
        # pipeline: imputer -> scaler -> clf
        coefs = np.abs(model.named_steps["clf"].coef_[0])
        order = np.argsort(coefs)[::-1]
        return [feature_names[i] for i in order[:k]]
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
        order = np.argsort(imps)[::-1]
        return [feature_names[i] for i in order[:k]]
    pi = permutation_importance(model, X_val, y_val, n_repeats=5, random_state=RANDOM_SEED)
    order = np.argsort(pi.importances_mean)[::-1]
    return [feature_names[i] for i in order[:k]]

topk = top_features(chosen_model, "Logit" if chosen_name=="Logit" else "HGB", k=TOP_K_FEATURES)

# ------------------ Distributions for top features (with legend) ------------------
val_df = X_val.copy(); val_df[TARGET_COL] = y_val.values
for feat in topk:
    if feat not in val_df.columns:
        continue
    plt.figure(figsize=(6,4))
    val_df[val_df[TARGET_COL]==0][feat].hist(bins=40, alpha=0.6, label="Good loans (0)")
    val_df[val_df[TARGET_COL]==1][feat].hist(bins=40, alpha=0.6, label="Bad loans (1)")
    plt.xlabel(feat); plt.ylabel("Count")
    plt.title(f"Distribution by Class: {feat}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"dist_{feat.replace(' ','_')}.png")
    plt.show()
    plt.close()

print("Done. Outputs saved to:", OUT_DIR)

# Generate ipynb document
import nbformat as nbf
py_file = "/Users/gaojingge/Desktop/25fall/GitHub实践项目/LendingClub Data/Lending Club Loan Analysis.py"
with open(py_file) as f:
    code = f.read()
nb = nbf.v4.new_notebook()
nb['cells'] = [nbf.v4.new_code_cell(code)]
ipynb_file = "/Users/gaojingge/Desktop/25fall/GitHub实践项目/LendingClub Data/Lending Club Loan Analysis.py.ipynb"
with open(ipynb_file, 'w') as f:
    nbf.write(nb, f)
print(f"Saved notebook as {ipynb_file}")
