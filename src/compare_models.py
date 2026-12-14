import os
import glob
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# THREAT INTELLIGENCE-BASED CYBER ATTACK DETECTION
# MODEL COMPARISON
# ============================================================

print("=" * 65)
print("BASELINE VS BEHAVIORAL MODEL COMPARISON")
print("=" * 65)


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_FOLDER = os.path.join(PROJECT_ROOT, "data")
MODEL_FOLDER = os.path.join(DATA_FOLDER, "models")
RESULT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "05_Experiments_Results"
)

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# ------------------------------------------------------------
# 2. FIND MODEL-READY DATASET
# ------------------------------------------------------------

print("\nSearching for model-ready dataset...")

possible_files = [
    os.path.join(DATA_FOLDER, "processed", "model_ready.csv"),
    os.path.join(DATA_FOLDER, "model_ready.csv"),
    os.path.join(DATA_FOLDER, "processed", "model_ready_data.csv"),
    os.path.join(DATA_FOLDER, "model_ready_data.csv")
]

dataset_path = None

for path in possible_files:
    if os.path.exists(path):
        dataset_path = path
        break


# If the normal locations are not found,
# search for CSV files inside data/
if dataset_path is None:

    csv_files = glob.glob(
        os.path.join(DATA_FOLDER, "**", "*.csv"),
        recursive=True
    )

    for file in csv_files:

        filename = os.path.basename(file).lower()

        if "model" in filename or "prepared" in filename:
            dataset_path = file
            break


if dataset_path is None:

    print("\nERROR: Model-ready dataset was not found.")

    print("\nCSV files found:")

    csv_files = glob.glob(
        os.path.join(DATA_FOLDER, "**", "*.csv"),
        recursive=True
    )

    for file in csv_files:
        print(file)

    print("\nPlease tell me the exact dataset filename.")
    raise SystemExit


print("Dataset found:")
print(dataset_path)


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully.")

print("Rows   :", len(df))
print("Columns:", len(df.columns))


# ------------------------------------------------------------
# 4. FIND LABEL COLUMN
# ------------------------------------------------------------

possible_labels = [
    "Label",
    "label",
    "Attack",
    "attack",
    "Class",
    "class"
]

label_column = None

for column in possible_labels:

    if column in df.columns:
        label_column = column
        break


if label_column is None:

    print("\nERROR: Label column not found.")

    print("\nAvailable columns:")
    print(df.columns.tolist())

    raise SystemExit


print("\nLabel column:", label_column)


# ------------------------------------------------------------
# 5. REMOVE NON-NUMERIC COLUMNS
# ------------------------------------------------------------

print("\nPreparing features...")

X = df.drop(columns=[label_column]).copy()
y = df[label_column].copy()


# Remove Source_File if present
if "Source_File" in X.columns:

    X = X.drop(columns=["Source_File"])

    print("Removed non-numeric column: Source_File")


# Keep only numeric columns
X = X.select_dtypes(include=["number"])


# Replace invalid values
X = X.replace(
    [float("inf"), float("-inf")],
    pd.NA
)

X = X.fillna(0)


print("Usable numeric features:", X.shape[1])


# ------------------------------------------------------------
# 6. DEFINE BEHAVIORAL FEATURES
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


print("\nChecking behavioral features...")

available_behavioral = []

for feature in behavioral_features:

    if feature in X.columns:

        available_behavioral.append(feature)

        print("FOUND :", feature)

    else:

        print("MISSING:", feature)


if len(available_behavioral) == 0:

    print("\nERROR: No behavioral features were found.")

    raise SystemExit


print(
    "\nBehavioral features available:",
    len(available_behavioral)
)


# ------------------------------------------------------------
# 7. CREATE BASELINE FEATURE SET
# ------------------------------------------------------------

print("\nPreparing BASELINE feature set...")

baseline_features = [
    column
    for column in X.columns
    if column not in available_behavioral
]


X_baseline = X[baseline_features].copy()

X_behavioral = X[baseline_features + available_behavioral].copy()


print("Baseline features :", X_baseline.shape[1])

print(
    "Behavioral features:",
    X_behavioral.shape[1]
)


# ------------------------------------------------------------
# 8. TRAIN / TEST SPLIT
# ------------------------------------------------------------

print("\nSplitting dataset...")

X_base_train, X_base_test, y_train, y_test = train_test_split(
    X_baseline,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


X_beh_train, X_beh_test, _, _ = train_test_split(
    X_behavioral,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training rows:", len(X_base_train))
print("Testing rows :", len(X_base_test))


# ------------------------------------------------------------
# 9. BASELINE MODEL
# ------------------------------------------------------------

print("\n")
print("=" * 65)
print("TRAINING BASELINE RANDOM FOREST")
print("=" * 65)

baseline_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


print("\nTraining baseline model...")

baseline_model.fit(
    X_base_train,
    y_train
)

print("Baseline training completed.")


print("\nGenerating baseline predictions...")

baseline_prediction = baseline_model.predict(
    X_base_test
)


# ------------------------------------------------------------
# 10. BASELINE METRICS
# ------------------------------------------------------------

baseline_accuracy = accuracy_score(
    y_test,
    baseline_prediction
)

baseline_precision = precision_score(
    y_test,
    baseline_prediction,
    average="weighted",
    zero_division=0
)

baseline_recall = recall_score(
    y_test,
    baseline_prediction,
    average="weighted",
    zero_division=0
)

baseline_f1 = f1_score(
    y_test,
    baseline_prediction,
    average="weighted",
    zero_division=0
)


print("\nBASELINE MODEL RESULTS")

print("-" * 40)

print(
    f"Accuracy  : {baseline_accuracy:.4f}"
)

print(
    f"Precision : {baseline_precision:.4f}"
)

print(
    f"Recall    : {baseline_recall:.4f}"
)

print(
    f"F1 Score  : {baseline_f1:.4f}"
)


# ------------------------------------------------------------
# 11. BEHAVIORAL MODEL
# ------------------------------------------------------------

print("\n")
print("=" * 65)
print("TRAINING BEHAVIORAL RANDOM FOREST")
print("=" * 65)

behavioral_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


print("\nTraining behavioral model...")

behavioral_model.fit(
    X_beh_train,
    y_train
)

print("Behavioral training completed.")


print("\nGenerating behavioral predictions...")

behavioral_prediction = behavioral_model.predict(
    X_beh_test
)


# ------------------------------------------------------------
# 12. BEHAVIORAL METRICS
# ------------------------------------------------------------

behavioral_accuracy = accuracy_score(
    y_test,
    behavioral_prediction
)

behavioral_precision = precision_score(
    y_test,
    behavioral_prediction,
    average="weighted",
    zero_division=0
)

behavioral_recall = recall_score(
    y_test,
    behavioral_prediction,
    average="weighted",
    zero_division=0
)

behavioral_f1 = f1_score(
    y_test,
    behavioral_prediction,
    average="weighted",
    zero_division=0
)


print("\nBEHAVIORAL MODEL RESULTS")

print("-" * 40)

print(
    f"Accuracy  : {behavioral_accuracy:.4f}"
)

print(
    f"Precision : {behavioral_precision:.4f}"
)

print(
    f"Recall    : {behavioral_recall:.4f}"
)

print(
    f"F1 Score  : {behavioral_f1:.4f}"
)


# ------------------------------------------------------------
# 13. CALCULATE IMPROVEMENT
# ------------------------------------------------------------

accuracy_change = (
    behavioral_accuracy -
    baseline_accuracy
)

precision_change = (
    behavioral_precision -
    baseline_precision
)

recall_change = (
    behavioral_recall -
    baseline_recall
)

f1_change = (
    behavioral_f1 -
    baseline_f1
)


# ------------------------------------------------------------
# 14. COMPARISON
# ------------------------------------------------------------

print("\n")
print("=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(
    f"\n{'Metric':<15}"
    f"{'Baseline':<15}"
    f"{'Behavioral':<15}"
    f"{'Change':<15}"
)

print("-" * 60)

print(
    f"{'Accuracy':<15}"
    f"{baseline_accuracy:<15.4f}"
    f"{behavioral_accuracy:<15.4f}"
    f"{accuracy_change:+.4f}"
)

print(
    f"{'Precision':<15}"
    f"{baseline_precision:<15.4f}"
    f"{behavioral_precision:<15.4f}"
    f"{precision_change:+.4f}"
)

print(
    f"{'Recall':<15}"
    f"{baseline_recall:<15.4f}"
    f"{behavioral_recall:<15.4f}"
    f"{recall_change:+.4f}"
)

print(
    f"{'F1 Score':<15}"
    f"{baseline_f1:<15.4f}"
    f"{behavioral_f1:<15.4f}"
    f"{f1_change:+.4f}"
)


# ------------------------------------------------------------
# 15. SAVE COMPARISON RESULTS
# ------------------------------------------------------------

results_file = os.path.join(
    RESULT_FOLDER,
    "model_comparison_results.txt"
)


with open(results_file, "w") as file:

    file.write(
        "BASELINE VS BEHAVIORAL MODEL COMPARISON\n"
    )

    file.write("=" * 60 + "\n\n")

    file.write(
        f"Dataset rows: {len(df)}\n"
    )

    file.write(
        f"Baseline features: {len(baseline_features)}\n"
    )

    file.write(
        f"Behavioral features added: "
        f"{len(available_behavioral)}\n"
    )

    file.write("\nBASELINE MODEL\n")

    file.write(
        f"Accuracy: {baseline_accuracy:.4f}\n"
    )

    file.write(
        f"Precision: {baseline_precision:.4f}\n"
    )

    file.write(
        f"Recall: {baseline_recall:.4f}\n"
    )

    file.write(
        f"F1 Score: {baseline_f1:.4f}\n"
    )

    file.write("\nBEHAVIORAL MODEL\n")

    file.write(
        f"Accuracy: {behavioral_accuracy:.4f}\n"
    )

    file.write(
        f"Precision: {behavioral_precision:.4f}\n"
    )

    file.write(
        f"Recall: {behavioral_recall:.4f}\n"
    )

    file.write(
        f"F1 Score: {behavioral_f1:.4f}\n"
    )

    file.write("\nIMPROVEMENT\n")

    file.write(
        f"Accuracy change: {accuracy_change:+.4f}\n"
    )

    file.write(
        f"Precision change: {precision_change:+.4f}\n"
    )

    file.write(
        f"Recall change: {recall_change:+.4f}\n"
    )

    file.write(
        f"F1 change: {f1_change:+.4f}\n"
    )


# ------------------------------------------------------------
# 16. SAVE MODELS
# ------------------------------------------------------------

baseline_model_path = os.path.join(
    MODEL_FOLDER,
    "baseline_random_forest.pkl"
)

behavioral_model_path = os.path.join(
    MODEL_FOLDER,
    "behavioral_random_forest_comparison.pkl"
)


joblib.dump(
    baseline_model,
    baseline_model_path
)

joblib.dump(
    behavioral_model,
    behavioral_model_path
)


print("\n")
print("=" * 65)
print("COMPARISON COMPLETED")
print("=" * 65)

print("\nResults saved to:")

print(results_file)

print("\nBaseline model saved to:")

print(baseline_model_path)

print("\nBehavioral comparison model saved to:")

print(behavioral_model_path)

print("\nNext step:")

print(
    "Analyze whether behavioral features provide "
    "a measurable improvement."
)

print("=" * 65)