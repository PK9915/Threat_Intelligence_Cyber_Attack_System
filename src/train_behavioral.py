# ============================================================
# THREAT INTELLIGENCE-BASED CYBER ATTACK DETECTION
# Behavioral Feature Model
# ============================================================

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


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_DIR / "data" / "model_ready" / "model_dataset.csv"

MODEL_DIR = PROJECT_DIR / "data" / "models"
RESULT_DIR = PROJECT_DIR / "05_Experiments_Results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. BEHAVIORAL FEATURES
# ============================================================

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


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 70)
print("BEHAVIORAL FEATURE MODEL TRAINING")
print("=" * 70)

print("\nLoading model-ready dataset...")

if not DATA_FILE.exists():
    print("\nERROR: Dataset file not found!")
    print("Expected location:")
    print(DATA_FILE)
    raise FileNotFoundError(DATA_FILE)

data = pd.read_csv(DATA_FILE)

print("\nDataset loaded successfully.")

print("Rows   :", len(data))
print("Columns:", len(data.columns))


# ============================================================
# 4. CHECK BEHAVIORAL FEATURES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING BEHAVIORAL FEATURES")
print("=" * 70)

missing_behavioral = [
    feature
    for feature in BEHAVIORAL_FEATURES
    if feature not in data.columns
]

if missing_behavioral:
    print("\nERROR: These behavioral features are missing:")

    for feature in missing_behavioral:
        print("-", feature)

    raise ValueError("Required behavioral features are missing.")

print("\nAll behavioral features are present.")

print("\nBehavioral features used:")

for feature in BEHAVIORAL_FEATURES:
    print("-", feature)


# ============================================================
# 5. CHECK LABEL
# ============================================================

if "Label" not in data.columns:
    raise ValueError("Label column not found in dataset.")

print("\nLabel column found successfully.")


# ============================================================
# 6. PREPARE FEATURES AND TARGET
# ============================================================

print("\n" + "=" * 70)
print("PREPARING FEATURES")
print("=" * 70)

X = data.drop(columns=["Label"])
y = data["Label"]


# ============================================================
# 7. REMOVE INVALID VALUES
# ============================================================

print("\nChecking invalid values...")

X = X.replace([np.inf, -np.inf], np.nan)

missing_before = X.isna().sum().sum()

if missing_before > 0:

    print(
        "Missing/invalid values found:",
        missing_before
    )

    X = X.fillna(0)

else:

    print("No missing/invalid values found.")


# ============================================================
# 8. KEEP ONLY NUMERIC FEATURES
# ============================================================

non_numeric_columns = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

if non_numeric_columns:

    print("\nRemoving non-numeric columns:")

    for column in non_numeric_columns:
        print("-", column)

    X = X.drop(columns=non_numeric_columns)


# ============================================================
# 9. DISPLAY FEATURE INFORMATION
# ============================================================

print("\nTotal usable features:", len(X.columns))

print("\nBehavioral features included in model:")

for feature in BEHAVIORAL_FEATURES:
    if feature in X.columns:
        print("✓", feature)


# ============================================================
# 10. DATASET SPLIT
# ============================================================

print("\n" + "=" * 70)
print("SPLITTING DATASET")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Testing rows :", len(X_test))


# ============================================================
# 11. TRAIN RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING BEHAVIORAL RANDOM FOREST MODEL")
print("=" * 70)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed.")


# ============================================================
# 12. PREDICTION
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)


# ============================================================
# 13. CALCULATE PERFORMANCE
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


# ============================================================
# 14. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BEHAVIORAL MODEL RESULTS")
print("=" * 70)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# ============================================================
# 15. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)


# ============================================================
# 16. CONFUSION MATRIX
# ============================================================

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(y_test, y_pred)

print("\n", cm)


# ============================================================
# 17. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("TOP FEATURE IMPORTANCE")
print("=" * 70)

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 features:\n")

print(
    feature_importance.head(20).to_string(
        index=False
    )
)


# ============================================================
# 18. SAVE MODEL
# ============================================================

MODEL_FILE = MODEL_DIR / "behavioral_random_forest.pkl"

joblib.dump(
    model,
    MODEL_FILE
)

print("\nBehavioral model saved to:")
print(MODEL_FILE)


# ============================================================
# 19. SAVE FEATURE IMPORTANCE
# ============================================================

IMPORTANCE_FILE = RESULT_DIR / "behavioral_feature_importance.csv"

feature_importance.to_csv(
    IMPORTANCE_FILE,
    index=False
)

print("\nFeature importance saved to:")
print(IMPORTANCE_FILE)


# ============================================================
# 20. SAVE EXPERIMENT RESULTS
# ============================================================

RESULT_FILE = RESULT_DIR / "behavioral_model_results.txt"

with open(RESULT_FILE, "w", encoding="utf-8") as file:

    file.write("=" * 70 + "\n")
    file.write("BEHAVIORAL FEATURE RANDOM FOREST MODEL RESULTS\n")
    file.write("=" * 70 + "\n\n")

    file.write(f"Dataset rows: {len(data)}\n")
    file.write(f"Total features used: {len(X.columns)}\n")
    file.write(f"Training rows: {len(X_train)}\n")
    file.write(f"Testing rows: {len(X_test)}\n\n")

    file.write("Behavioral features:\n")

    for feature in BEHAVIORAL_FEATURES:
        file.write(f"- {feature}\n")

    file.write("\n")

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n\n")

    file.write("=" * 70 + "\n")
    file.write("CLASSIFICATION REPORT\n")
    file.write("=" * 70 + "\n\n")

    file.write(report)

    file.write("\n\n")
    file.write("=" * 70 + "\n")
    file.write("TOP 20 FEATURES\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        feature_importance.head(20).to_string(
            index=False
        )
    )


# ============================================================
# 21. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("BEHAVIORAL MODEL TRAINING COMPLETED")
print("=" * 70)

print("\nModel saved:")
print(MODEL_FILE)

print("\nResults saved:")
print(RESULT_FILE)

print("\nFeature importance saved:")
print(IMPORTANCE_FILE)

print("\nNext stage:")
print("Compare baseline model with behavioral model.")