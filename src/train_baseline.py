import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import joblib


# ============================================================
# THREAT INTELLIGENCE-BASED CYBER ATTACK DETECTION
# BASELINE MODEL
#
# Purpose:
# Create a baseline using normal network/flow features
# WITHOUT the newly engineered behavioral features.
#
# This allows us to later measure whether behavioral features
# actually improve cyber attack detection.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "model_ready" / "model_dataset.csv"

MODEL_DIR = BASE_DIR / "data" / "models"
RESULT_DIR = BASE_DIR / "05_Experiments_Results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. BEHAVIORAL FEATURES
# ============================================================
# These features will NOT be used by the baseline model.
#
# Later, the behavioral model will use these features in
# addition to the normal network/flow features.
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
print("BASELINE MODEL TRAINING")
print("=" * 70)

print("\nLoading model-ready dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"\nDataset file not found:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded successfully.")
print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")


# ============================================================
# 4. CHECK LABEL
# ============================================================

if "Label" not in df.columns:
    raise ValueError("Label column was not found in the dataset.")

print("\nLabel distribution:")
print(df["Label"].value_counts())


# ============================================================
# 5. REMOVE INVALID VALUES
# ============================================================

print("\nChecking invalid values...")

df = df.replace([np.inf, -np.inf], np.nan)

before = len(df)

df = df.dropna()

after = len(df)

print(
    "Rows removed because of missing/invalid values:",
    before - after
)


# ============================================================
# 6. SEPARATE FEATURES AND LABEL
# ============================================================

y = df["Label"]

X = df.drop(columns=["Label"])


# ============================================================
# 7. REMOVE BEHAVIORAL FEATURES FROM BASELINE
# ============================================================

print("\n" + "=" * 70)
print("REMOVING BEHAVIORAL FEATURES FROM BASELINE")
print("=" * 70)

existing_behavioral_features = [
    feature
    for feature in BEHAVIORAL_FEATURES
    if feature in X.columns
]

print("\nBehavioral features excluded:")

for feature in existing_behavioral_features:
    print("-", feature)

X = X.drop(
    columns=existing_behavioral_features,
    errors="ignore"
)


# ============================================================
# 8. KEEP NUMERIC FEATURES ONLY
# ============================================================

numeric_columns = X.select_dtypes(
    include=["number"]
).columns

X = X[numeric_columns]

print("\nNumeric baseline features used:", len(X.columns))


# ============================================================
# 9. DISPLAY FEATURES
# ============================================================

print("\nBaseline features:")

for i, column in enumerate(X.columns, start=1):
    print(f"{i:02d}. {column}")


# ============================================================
# 10. ENCODE LABELS
# ============================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nAttack classes:")

for number, label in enumerate(label_encoder.classes_):
    print(f"{number}: {label}")


# ============================================================
# 11. TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("SPLITTING DATASET")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print(f"\nTraining rows : {len(X_train):,}")
print(f"Testing rows  : {len(X_test):,}")


# ============================================================
# 12. TRAIN RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING BASELINE RANDOM FOREST MODEL")
print("=" * 70)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed.")


# ============================================================
# 13. PREDICTION
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)


# ============================================================
# 14. EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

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
# 15. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BASELINE MODEL RESULTS")
print("=" * 70)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# ============================================================
# 16. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    zero_division=0
)

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(report)


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(cm)


# ============================================================
# 18. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n" + "=" * 70)
print("TOP 15 BASELINE FEATURES")
print("=" * 70)

print(
    importance.head(15).to_string(index=False)
)


# ============================================================
# 19. SAVE MODEL
# ============================================================

model_file = MODEL_DIR / "baseline_random_forest.pkl"

encoder_file = MODEL_DIR / "label_encoder.pkl"

features_file = MODEL_DIR / "baseline_features.txt"

joblib.dump(
    model,
    model_file
)

joblib.dump(
    label_encoder,
    encoder_file
)

with open(
    features_file,
    "w",
    encoding="utf-8"
) as file:

    for feature in X.columns:
        file.write(feature + "\n")


# ============================================================
# 20. SAVE RESULTS
# ============================================================

results_file = RESULT_DIR / "baseline_model_results.txt"

with open(
    results_file,
    "w",
    encoding="utf-8"
) as file:

    file.write("=" * 70 + "\n")
    file.write("BASELINE RANDOM FOREST MODEL RESULTS\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        f"Dataset rows: {len(df):,}\n"
    )

    file.write(
        f"Features used: {len(X.columns)}\n"
    )

    file.write(
        f"Training rows: {len(X_train):,}\n"
    )

    file.write(
        f"Testing rows: {len(X_test):,}\n\n"
    )

    file.write(
        "Behavioral features excluded:\n"
    )

    for feature in existing_behavioral_features:
        file.write(
            f"- {feature}\n"
        )

    file.write("\n")

    file.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    file.write(
        f"Precision: {precision:.4f}\n"
    )

    file.write(
        f"Recall: {recall:.4f}\n"
    )

    file.write(
        f"F1 Score: {f1:.4f}\n\n"
    )

    file.write(
        "Classification Report:\n"
    )

    file.write(report)

    file.write(
        "\n\nConfusion Matrix:\n"
    )

    file.write(str(cm))

    file.write(
        "\n\nTop 15 Baseline Features:\n"
    )

    file.write(
        importance.head(15).to_string(index=False)
    )


# ============================================================
# 21. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("BASELINE MODEL TRAINING COMPLETED")
print("=" * 70)

print("\nModel saved to:")
print(model_file)

print("\nLabel encoder saved to:")
print(encoder_file)

print("\nFeature list saved to:")
print(features_file)

print("\nResults saved to:")
print(results_file)

print("\nNext stage:")
print("Run the corrected behavioral model.")