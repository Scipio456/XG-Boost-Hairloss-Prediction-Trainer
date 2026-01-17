"""
Baldness Prediction – XGBoost Full Pipeline (Educational / Research)

DISCLAIMER:
- This project uses a synthetic / research dataset.
- No personal, biometric, or medical data is collected from real individuals.
- This repository is intended for educational and academic purposes only.

The author is not responsible for misuse or misinterpretation of results.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, log_loss,
    mean_absolute_error, mean_squared_error, r2_score
)

from xgboost import XGBClassifier, XGBRegressor

# =====================================================
# PATH CONFIG (RELATIVE & PORTABLE)
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "realistic_baldness_dataset_v2.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
IMG_DIR = os.path.join(ART_DIR, "images")
LOG_DIR = os.path.join(ART_DIR, "logs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "evaluation_metrics.txt")

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv(DATA_PATH).fillna(0)

# =====================================================
# ENCODE CATEGORICAL FEATURES
# =====================================================
categorical_cols = [
    "Gender", "Genetics_Risk", "Family_History",
    "DHT_Level", "Hormonal_Imbalance", "Stress_Level",
    "Sleep_Quality", "Diet_Quality", "Smoking", "Alcohol",
    "Thyroid_Issue", "Autoimmune_Disorder",
    "Scalp_Condition", "Treatment_Type"
]

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.joblib"))

# =====================================================
# FEATURES & TARGETS
# =====================================================
FEATURES = [
    "Gender", "Age", "Year", "Genetic_Risk_Score",
    "Family_History", "DHT_Index", "Hormonal_Imbalance",
    "Stress_Score", "Sleep_Score", "Diet_Score",
    "Smoking", "Alcohol", "Thyroid_Issue",
    "Autoimmune_Disorder", "Scalp_Condition",
    "Treatment_Type", "Treatment_Compliance",
    "Treatment_Start_Year", "Hair_Loss_Risk_Score",
    "Hair_Density", "Miniaturization_Rate"
]

X = df[FEATURES]
y_stage = df["Baldness_Stage"]
y_prog = df["Hair_Loss_Progressed"]

# =====================================================
# TRAIN / TEST SPLIT
# =====================================================
X_train, X_test, y_stage_train, y_stage_test, y_prog_train, y_prog_test = train_test_split(
    X, y_stage, y_prog,
    test_size=0.2,
    random_state=42,
    stratify=y_prog
)

# =====================================================
# MODELS
# =====================================================
stage_model = XGBRegressor(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    random_state=42
)

progress_model = XGBClassifier(
    n_estimators=350,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    eval_metric="logloss",
    random_state=42
)

stage_model.fit(X_train, y_stage_train)
progress_model.fit(X_train, y_prog_train)

joblib.dump(stage_model, os.path.join(MODEL_DIR, "xgb_baldness_stage.joblib"))
joblib.dump(progress_model, os.path.join(MODEL_DIR, "xgb_hair_loss_progression.joblib"))

# =====================================================
# PREDICTIONS
# =====================================================
stage_preds = stage_model.predict(X_test)
prog_preds = progress_model.predict(X_test)
prog_probs = progress_model.predict_proba(X_test)[:, 1]

# =====================================================
# METRICS
# =====================================================
mae = mean_absolute_error(y_stage_test, stage_preds)
rmse = np.sqrt(mean_squared_error(y_stage_test, stage_preds))
r2 = r2_score(y_stage_test, stage_preds)
mape = np.mean(np.abs((y_stage_test - stage_preds) / (y_stage_test + 1e-5))) * 100

acc = accuracy_score(y_prog_test, prog_preds)
prec = precision_score(y_prog_test, prog_preds)
rec = recall_score(y_prog_test, prog_preds)
f1 = f1_score(y_prog_test, prog_preds)
roc_auc = roc_auc_score(y_prog_test, prog_probs)
ll = log_loss(y_prog_test, prog_probs)
cm = confusion_matrix(y_prog_test, prog_preds)

# =====================================================
# TERMINAL OUTPUT
# =====================================================
print("\n" + "="*60)
print(" BALDNESS PREDICTION – MODEL EVALUATION RESULTS ")
print("="*60)

print("\nREGRESSION (Baldness Stage)")
print(f"MAE   : {mae:.4f}")
print(f"RMSE  : {rmse:.4f}")
print(f"R²    : {r2:.4f}")
print(f"MAPE  : {mape:.2f}%")

print("\nCLASSIFICATION (Progression)")
print(f"Accuracy  : {acc*100:.2f}%")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"Log Loss  : {ll:.4f}")

print("\nConfusion Matrix:")
print(cm)
print("="*60)

# =====================================================
# LOG TO FILE
# =====================================================
with open(LOG_FILE, "w") as f:
    f.write("Baldness Prediction – Evaluation Report\n\n")
    f.write(f"MAE   : {mae:.4f}\nRMSE  : {rmse:.4f}\nR²    : {r2:.4f}\nMAPE  : {mape:.2f}%\n\n")
    f.write(f"Accuracy  : {acc*100:.2f}%\nPrecision : {prec:.4f}\n")
    f.write(f"Recall    : {rec:.4f}\nF1-score  : {f1:.4f}\n")
    f.write(f"ROC-AUC   : {roc_auc:.4f}\nLog Loss  : {ll:.4f}\n")
    f.write(f"Confusion Matrix:\n{cm}\n")

# =====================================================
# PLOTS (SAVED LOCALLY)
# =====================================================
plt.imshow(cm); plt.title("Confusion Matrix")
plt.colorbar(); plt.savefig(os.path.join(IMG_DIR, "confusion_matrix.png")); plt.close()

fpr, tpr, _ = roc_curve(y_prog_test, prog_probs)
plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--')
plt.title("ROC Curve")
plt.savefig(os.path.join(IMG_DIR, "roc_curve.png")); plt.close()

p, r, _ = precision_recall_curve(y_prog_test, prog_probs)
plt.plot(r, p); plt.title("Precision-Recall Curve")
plt.savefig(os.path.join(IMG_DIR, "precision_recall.png")); plt.close()

plt.hist(prog_probs, bins=50)
plt.title("Probability Distribution")
plt.savefig(os.path.join(IMG_DIR, "probability_distribution.png")); plt.close()

plt.scatter(y_stage_test, stage_preds, alpha=0.5)
plt.title("Actual vs Predicted Baldness Stage")
plt.savefig(os.path.join(IMG_DIR, "actual_vs_predicted.png")); plt.close()

res = y_stage_test - stage_preds
plt.hist(res, bins=40)
plt.title("Residual Distribution")
plt.savefig(os.path.join(IMG_DIR, "residuals.png")); plt.close()

stats.probplot(res, plot=plt)
plt.title("Q-Q Plot")
plt.savefig(os.path.join(IMG_DIR, "qq_plot.png")); plt.close()

print("📁 Logs and plots saved successfully")
