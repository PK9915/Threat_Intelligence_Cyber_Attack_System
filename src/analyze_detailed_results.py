import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# DETAILED MODEL ANALYSIS
# ============================================================

print("=" * 70)
print("DETAILED BASELINE VS BEHAVIORAL MODEL ANALYSIS")
print("=" * 70)


# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

print("\nLoading dataset...")

data_path = "data/model_ready/model_dataset.csv"

df = pd.read_csv(data_path)

print("Dataset loaded.")
print("Rows    :", len(df))
print("Columns :", len(df))


# ------------------------------------------------------------
# 2. IDENTIFY LABEL
# ------------------------------------------------------------

label_column = "Label"

if label_column not in df.columns:
    raise ValueError("Label column not found.")

y = df[label_column]

X = df.drop(columns=[label_column])


# ------------------------------------------------------------
# 3. REMOVE NON-NUMERIC COLUMNS
# ------------------------------------------------------------

non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()

if non_numeric:
    print("\nRemoving non-numeric columns:")

    for col in non_numeric:
        print("-", col)

    X = X.drop(columns=non_numeric)


print("\nUsable features:", X.shape[1])


# ------------------------------------------------------------
# 4. CHECK BEHAVIORAL FEATURES
# ------------------------------------------------------------

behavioral_features = [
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


available_behavioral = [
    f for f in behavioral_features
    if f in X.columns
]

print("\nBehavioral features available:",
      len(available_behavioral))

for feature in available_behavioral:
    print("-", feature)


# ------------------------------------------------------------
# 5. CREATE SAME TRAIN/TEST SPLIT
# ------------------------------------------------------------

print("\nCreating train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training rows :", len(X_train))
print("Testing rows  :", len(X_test))


# ------------------------------------------------------------
# 6. BASELINE MODEL
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BASELINE MODEL")
print("=" * 70)

baseline_features = [
    col for col in X.columns
    if col not in available_behavioral
]

X_train_baseline = X_train[baseline_features]
X_test_baseline = X_test[baseline_features]


baseline_model = joblib.load(
    "data/models/baseline_random_forest.pkl"
)

baseline_pred = baseline_model.predict(
    X_test_baseline
)


print("\nBaseline Classification Report:\n")

print(
    classification_report(
        y_test,
        baseline_pred,
        zero_division=0
    )
)


# ------------------------------------------------------------
# 7. BEHAVIORAL MODEL
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("BEHAVIORAL MODEL")
print("=" * 70)

behavioral_model = joblib.load(
    "data/models/behavioral_random_forest.pkl"
)

X_test_behavioral = X_test.copy()

behavioral_pred = behavioral_model.predict(
    X_test_behavioral
)


print("\nBehavioral Classification Report:\n")

print(
    classification_report(
        y_test,
        behavioral_pred,
        zero_division=0
    )
)


# ------------------------------------------------------------
# 8. CONFUSION MATRICES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CONFUSION MATRICES")
print("=" * 70)

labels = sorted(y_test.unique())


print("\nLabels:")
print(labels)


baseline_cm = confusion_matrix(
    y_test,
    baseline_pred,
    labels=labels
)

behavioral_cm = confusion_matrix(
    y_test,
    behavioral_pred,
    labels=labels
)


print("\nBaseline Confusion Matrix:")
print(baseline_cm)


print("\nBehavioral Confusion Matrix:")
print(behavioral_cm)


# ------------------------------------------------------------
# 9. OVERALL METRIC COMPARISON
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("OVERALL COMPARISON")
print("=" * 70)


baseline_accuracy = accuracy_score(
    y_test,
    baseline_pred
)

behavioral_accuracy = accuracy_score(
    y_test,
    behavioral_pred
)


baseline_precision = precision_score(
    y_test,
    baseline_pred,
    average="weighted",
    zero_division=0
)

behavioral_precision = precision_score(
    y_test,
    behavioral_pred,
    average="weighted",
    zero_division=0
)


baseline_recall = recall_score(
    y_test,
    baseline_pred,
    average="weighted",
    zero_division=0
)

behavioral_recall = recall_score(
    y_test,
    behavioral_pred,
    average="weighted",
    zero_division=0
)


baseline_f1 = f1_score(
    y_test,
    baseline_pred,
    average="weighted",
    zero_division=0
)

behavioral_f1 = f1_score(
    y_test,
    behavioral_pred,
    average="weighted",
    zero_division=0
)


results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Baseline": [
        baseline_accuracy,
        baseline_precision,
        baseline_recall,
        baseline_f1
    ],

    "Behavioral": [
        behavioral_accuracy,
        behavioral_precision,
        behavioral_recall,
        behavioral_f1
    ]
})


results["Change"] = (
    results["Behavioral"] -
    results["Baseline"]
)


print("\n")
print(results.to_string(index=False))


# ------------------------------------------------------------
# 10. PER-CLASS COMPARISON
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("PER-CLASS PERFORMANCE COMPARISON")
print("=" * 70)


baseline_report = classification_report(
    y_test,
    baseline_pred,
    output_dict=True,
    zero_division=0
)

behavioral_report = classification_report(
    y_test,
    behavioral_pred,
    output_dict=True,
    zero_division=0
)


class_results = []


for label in labels:

    baseline_values = baseline_report[str(label)]

    behavioral_values = behavioral_report[str(label)]

    class_results.append({
        "Class": label,

        "Baseline_Precision":
            baseline_values["precision"],

        "Behavioral_Precision":
            behavioral_values["precision"],

        "Baseline_Recall":
            baseline_values["recall"],

        "Behavioral_Recall":
            behavioral_values["recall"],

        "Baseline_F1":
            baseline_values["f1-score"],

        "Behavioral_F1":
            behavioral_values["f1-score"],

        "F1_Change":
            behavioral_values["f1-score"]
            - baseline_values["f1-score"]
    })


class_df = pd.DataFrame(class_results)


print("\n")
print(
    class_df.to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 11. SAVE RESULTS
# ------------------------------------------------------------

output_file = (
    "05_Experiments_Results/"
    "detailed_model_analysis.csv"
)

class_df.to_csv(
    output_file,
    index=False
)


results.to_csv(
    "05_Experiments_Results/"
    "overall_model_comparison.csv",
    index=False
)


print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print("\nFiles saved:")

print(
    "05_Experiments_Results/detailed_model_analysis.csv"
)

print(
    "05_Experiments_Results/overall_model_comparison.csv"
)