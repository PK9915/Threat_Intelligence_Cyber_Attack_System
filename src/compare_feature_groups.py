
import os
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "model_ready",
    "model_dataset.csv"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "05_Experiments_Results"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# BEHAVIORAL FEATURES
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
# RANDOM FOREST SETTINGS
# ============================================================

RANDOM_STATE = 42

MODEL = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("FEATURE GROUP COMPARISON")
print("=" * 70)

print("\nSearching for model-ready dataset...")

if not os.path.exists(DATASET_PATH):
    print("\nERROR: Dataset not found.")
    print(DATASET_PATH)
    raise SystemExit

print("Dataset found:")
print(DATASET_PATH)

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print("Rows   :", len(df))
print("Columns:", len(df.columns))


# ============================================================
# CHECK LABEL
# ============================================================

LABEL_COLUMN = "Label"

if LABEL_COLUMN not in df.columns:
    print("\nERROR: Label column not found.")
    raise SystemExit

print("\nLabel column:", LABEL_COLUMN)


# ============================================================
# REMOVE NON-NUMERIC COLUMNS
# ============================================================

print("\nPreparing features...")

X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN]

non_numeric_columns = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

if non_numeric_columns:
    print("\nRemoving non-numeric columns:")

    for column in non_numeric_columns:
        print("-", column)

    X = X.drop(columns=non_numeric_columns)

print("\nUsable numeric features:", len(X.columns))


# ============================================================
# CHECK BEHAVIORAL FEATURES
# ============================================================

print("\nChecking behavioral features...")

available_behavioral = []
missing_behavioral = []

for feature in BEHAVIORAL_FEATURES:

    if feature in X.columns:
        available_behavioral.append(feature)
        print("FOUND :", feature)

    else:
        missing_behavioral.append(feature)
        print("MISSING:", feature)

print("\nBehavioral features available:", len(available_behavioral))

if missing_behavioral:
    print("\nWARNING: Some behavioral features are missing.")

    for feature in missing_behavioral:
        print("-", feature)


# ============================================================
# CREATE FEATURE GROUPS
# ============================================================

behavioral_columns = available_behavioral

baseline_columns = [
    column
    for column in X.columns
    if column not in behavioral_columns
]

combined_columns = list(X.columns)

print("\n" + "=" * 70)
print("FEATURE GROUPS")
print("=" * 70)

print("\nBaseline features  :", len(baseline_columns))
print("Behavioral features:", len(behavioral_columns))
print("Combined features  :", len(combined_columns))


# ============================================================
# HANDLE MISSING / INFINITE VALUES
# ============================================================

print("\nCleaning numerical values...")

X = X.replace([float("inf"), float("-inf")], pd.NA)

X = X.fillna(0)

print("Cleaning completed.")


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\nCreating common train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows :", len(X_test))


# ============================================================
# FUNCTION FOR MODEL TRAINING
# ============================================================

def evaluate_feature_group(name, feature_columns):

    print("\n")
    print("=" * 70)
    print("TRAINING:", name)
    print("=" * 70)

    print("\nNumber of features:", len(feature_columns))

    print("Training model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train[feature_columns],
        y_train
    )

    print("Training completed.")

    print("Generating predictions...")

    predictions = model.predict(
        X_test[feature_columns]
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\nResults")

    print("Accuracy :", round(accuracy, 6))
    print("Precision:", round(precision, 6))
    print("Recall   :", round(recall, 6))
    print("F1 Score :", round(f1, 6))

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print("\nClassification Report")
    print(report)

    return {
        "Model": name,
        "Feature_Count": len(feature_columns),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Predictions": predictions
    }


# ============================================================
# MODEL A — BASELINE
# ============================================================

baseline_result = evaluate_feature_group(
    "Baseline",
    baseline_columns
)


# ============================================================
# MODEL B — BEHAVIORAL ONLY
# ============================================================

behavioral_result = evaluate_feature_group(
    "Behavioral Only",
    behavioral_columns
)


# ============================================================
# MODEL C — COMBINED
# ============================================================

combined_result = evaluate_feature_group(
    "Combined",
    combined_columns
)


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("FINAL FEATURE GROUP COMPARISON")
print("=" * 70)

results = pd.DataFrame([
    {
        "Model": baseline_result["Model"],
        "Feature_Count": baseline_result["Feature_Count"],
        "Accuracy": baseline_result["Accuracy"],
        "Precision": baseline_result["Precision"],
        "Recall": baseline_result["Recall"],
        "F1_Score": baseline_result["F1_Score"]
    },
    {
        "Model": behavioral_result["Model"],
        "Feature_Count": behavioral_result["Feature_Count"],
        "Accuracy": behavioral_result["Accuracy"],
        "Precision": behavioral_result["Precision"],
        "Recall": behavioral_result["Recall"],
        "F1_Score": behavioral_result["F1_Score"]
    },
    {
        "Model": combined_result["Model"],
        "Feature_Count": combined_result["Feature_Count"],
        "Accuracy": combined_result["Accuracy"],
        "Precision": combined_result["Precision"],
        "Recall": combined_result["Recall"],
        "F1_Score": combined_result["F1_Score"]
    }
])


print("\n")
print(
    results[
        [
            "Model",
            "Feature_Count",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score"
        ]
    ].to_string(index=False)
)


# ============================================================
# CALCULATE CHANGE FROM BASELINE
# ============================================================

print("\n")
print("=" * 70)
print("CHANGE FROM BASELINE")
print("=" * 70)

baseline_metrics = results.iloc[0]

comparison = results.copy()

comparison["Accuracy_Change"] = (
    comparison["Accuracy"]
    - baseline_metrics["Accuracy"]
)

comparison["Precision_Change"] = (
    comparison["Precision"]
    - baseline_metrics["Precision"]
)

comparison["Recall_Change"] = (
    comparison["Recall"]
    - baseline_metrics["Recall"]
)

comparison["F1_Change"] = (
    comparison["F1_Score"]
    - baseline_metrics["F1_Score"]
)

print(
    comparison[
        [
            "Model",
            "Feature_Count",
            "Accuracy_Change",
            "Precision_Change",
            "Recall_Change",
            "F1_Change"
        ]
    ].to_string(index=False)
)


# ============================================================
# SAVE RESULTS
# ============================================================

summary_path = os.path.join(
    RESULTS_DIR,
    "feature_group_comparison.csv"
)

comparison_path = os.path.join(
    RESULTS_DIR,
    "feature_group_analysis.txt"
)

results.to_csv(
    summary_path,
    index=False
)


# ============================================================
# SAVE TEXT REPORT
# ============================================================

with open(
    comparison_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("FEATURE GROUP COMPARISON\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        results.to_string(index=False)
    )

    file.write("\n\n")
    file.write("=" * 70 + "\n")
    file.write("CHANGE FROM BASELINE\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        comparison[
            [
                "Model",
                "Feature_Count",
                "Accuracy_Change",
                "Precision_Change",
                "Recall_Change",
                "F1_Change"
            ]
        ].to_string(index=False)
    )


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT COMPLETED")
print("=" * 70)

print("\nResults saved to:")

print(summary_path)

print(comparison_path)

print("\nNext step:")
print("Analyze whether behavioral features provide useful information.")