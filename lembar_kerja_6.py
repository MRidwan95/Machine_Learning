import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree

# Load Dataset & Split (70/15/15)
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

print("\nShape data:")
print("Train :", X_train.shape)
print("Val   :", X_val.shape)
print("Test  :", X_test.shape)

# Preprocessing + Baseline Model
num_cols = X_train.select_dtypes(include="number").columns

pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols)
], remainder="drop")

rf = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

pipe = Pipeline([
    ("pre", pre),
    ("clf", rf)
])

pipe.fit(X_train, y_train)

y_val_pred = pipe.predict(X_val)
print("\nBaseline RF — F1(val):", f1_score(y_val, y_val_pred, average="macro"))
print(classification_report(y_val, y_val_pred, digits=3))

# Cross Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=skf,
                         scoring="f1_macro", n_jobs=-1)

print("\nCV F1-macro (train):", scores.mean(), "±", scores.std())

# Grid Search (Hyperparameter Tuning)
param = {
    "clf__max_depth": [None, 12, 20, 30],
    "clf__min_samples_split": [2, 5, 10]
}

gs = GridSearchCV(
    pipe, param_grid=param, cv=skf,
    scoring="f1_macro", n_jobs=-1, verbose=1
)
gs.fit(X_train, y_train)

best_model = gs.best_estimator_
y_val_best = best_model.predict(X_val)

print("\nBest params :", gs.best_params_)
print("Best RF — F1(val):", f1_score(y_val, y_val_best, average="macro"))

# Evaluation on Test Set
final_model = best_model
y_test_pred = final_model.predict(X_test)

print("\nTest Performance")
print("F1(test):", f1_score(y_test, y_test_pred, average="macro"))
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion Matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

# ROC & Precision-Recall Curve
if hasattr(final_model, "predict_proba"):
    y_test_proba = final_model.predict_proba(X_test)[:, 1]

    # ROC-AUC
    print("ROC-AUC(test):", roc_auc_score(y_test, y_test_proba))
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(); plt.plot(fpr, tpr, label="ROC")
    plt.plot([0,1],[0,1], 'k--', alpha=0.5)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve (test)")
    plt.legend(); plt.tight_layout(); plt.savefig("roc_test.png", dpi=120)

    # Precision-Recall curve
    prec, rec, _ = precision_recall_curve(y_test, y_test_proba)
    plt.figure(); plt.plot(rec, prec, label="PR Curve")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve (test)")
    plt.legend(); plt.tight_layout(); plt.savefig("pr_test.png", dpi=120)

# Feature Importance Visualization
try:
    importances = final_model.named_steps["clf"].feature_importances_
    fn = final_model.named_steps["pre"].get_feature_names_out()
    top = sorted(zip(fn, importances), key=lambda x: x[1], reverse=True)

    print("\nTop Feature Importance:")
    for name, val in top[:10]:
        print(f"{name}: {val:.4f}")

    # Plot Feature Importance
    plt.figure(figsize=(10,6))
    sns.barplot(x=[val for _, val in top[:10]], y=[name for name, _ in top[:10]])
    plt.title("Top 10 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout(); plt.savefig("feature_importance.png", dpi=120)
    
except Exception as e:
    print("Feature importance tidak tersedia:", e)

# Confusion Matrix Heatmap
plt.figure(figsize=(6,5))
sns.heatmap(confusion_matrix(y_test, y_test_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (test)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120)

# Visualisasi Tree
estimator = final_model.named_steps["clf"].estimators_[0]
plt.figure(figsize=(20,10))
tree.plot_tree(estimator, feature_names=fn, class_names=["Tidak Lulus", "Lulus"],
               filled=True, rounded=True, fontsize=10)
plt.title("Random Forest - Tree 1")
plt.tight_layout(); plt.savefig("tree1.png", dpi=120)

# Save Model
joblib.dump(final_model, "rf_model.pkl")
print("\nModel disimpan sebagai rf_model.pkl")

# Contoh Prediksi
sample = pd.DataFrame([{
    "IPK": 3.4,
    "Jumlah_Absensi": 4,
    "Waktu_Belajar_Jam": 7,
    "Rasio_Absensi": 4/14,
    "IPK_x_Study": 3.4 * 7
}])

mdl = joblib.load("rf_model.pkl")
print("\nPrediksi sample:", int(mdl.predict(sample)[0]))
