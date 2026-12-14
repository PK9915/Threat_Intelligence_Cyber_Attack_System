import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = Path("data/model_ready/model_dataset.csv")
MODEL_PATH = Path("data/models/behavior_profile_model.pkl")
RESULTS_DIR = Path("05_Experiments_Results")

BEHAVIORAL_FEATURES = [
    "Fwd_Bwd_Packet_Ratio",
    "Fwd_Bwd_Byte_Ratio",
    "Packet_Size_Ratio",
    "Packet_Rate_Imbalance",
    "Byte_Rate_Imbalance",
    "TCP_Flag_Count",
    "Activity_Ratio",
    "Flow_Packet_Intensity",
    "Flow_Byte_Intensity"
]

# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 70)
print("BEHAVIORAL ML PROFILE MODEL")
print("=" * 70)

df = pd.read_csv(DATASET_PATH)

print(f"\nDataset rows    : {len(df)}")
print(f"Dataset columns : {len(df.columns)}")

# Check required columns
required = ["Label"] + BEHAVIORAL_FEATURES

missing = [
    column for column in required
    if column not in df.columns
]

if missing:
    print("\nERROR: Missing columns:")
    for column in missing:
        print(f"  - {column}")
    raise SystemExit

# ==========================================
# PREPARE DATA
# ==========================================

X = df[BEHAVIORAL_FEATURES].copy()
y = df["Label"].copy()

# Replace invalid values
X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)

print(f"\nBehavioral features: {len(BEHAVIORAL_FEATURES)}")
print(f"Classes             : {y.nunique()}")

print("\nClasses:")
for label in sorted(y.unique()):
    print(f"  - {label}")

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# ==========================================
# TRAIN BEHAVIORAL MODEL
# ==========================================

print("\nTraining Random Forest behavioral model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("Training completed.")

# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# METRICS
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 70)
print("BEHAVIORAL MODEL RESULTS")
print("=" * 70)

print(f"\nAccuracy        : {accuracy:.6f}")
print(f"Macro Precision : {precision:.6f}")
print(f"Macro Recall    : {recall:.6f}")
print(f"Macro F1        : {f1:.6f}")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# ==========================================
# CONFUSION MATRIX
# ==========================================

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance_df = pd.DataFrame({
    "Feature": BEHAVIORAL_FEATURES,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print("\nBehavioral Feature Importance:")

for _, row in importance_df.iterrows():
    print(
        f"  {row['Feature']:<28} "
        f"{row['Importance']:.6f}"
    )

# ==========================================
# SAVE MODEL
# ==========================================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_PATH
)

print("\nModel saved to:")
print(MODEL_PATH)

# ==========================================
# SAVE RESULTS
# ==========================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results_file = (
    RESULTS_DIR /
    "behavior_profile_model_results.txt"
)

with open(results_file, "w", encoding="utf-8") as f:

    f.write("BEHAVIORAL ML PROFILE MODEL RESULTS\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Dataset rows: {len(df)}\n")
    f.write(f"Behavioral features: {len(BEHAVIORAL_FEATURES)}\n")
    f.write(f"Classes: {y.nunique()}\n")
    f.write(f"Training samples: {len(X_train)}\n")
    f.write(f"Testing samples: {len(X_test)}\n\n")

    f.write(f"Accuracy: {accuracy:.6f}\n")
    f.write(f"Macro Precision: {precision:.6f}\n")
    f.write(f"Macro Recall: {recall:.6f}\n")
    f.write(f"Macro F1: {f1:.6f}\n\n")

    f.write("CLASSIFICATION REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(report)

    f.write("\n\nFEATURE IMPORTANCE\n")
    f.write("=" * 60 + "\n")

    for _, row in importance_df.iterrows():
        f.write(
            f"{row['Feature']}: "
            f"{row['Importance']:.6f}\n"
        )

cm_file = (
    RESULTS_DIR /
    "behavior_profile_confusion_matrix.csv"
)

cm_df.to_csv(cm_file)

importance_file = (
    RESULTS_DIR /
    "behavior_profile_feature_importance.csv"
)

importance_df.to_csv(
    importance_file,
    index=False
)

print("\nResults saved to:")
print(results_file)
print(cm_file)
print(importance_file)

print("\nBehavioral ML profile training completed.")