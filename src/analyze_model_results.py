import os
import pandas as pd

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

print("=" * 65)
print("DETAILED MODEL ANALYSIS")
print("=" * 65)


# ------------------------------------------------------------
# 1. FIND DATASET
# ------------------------------------------------------------

DATASET_PATH = os.path.join(
    "data",
    "model_ready",
    "model_dataset.csv"
)

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print("Rows   :", len(df))
print("Columns:", len(df.columns))


# ------------------------------------------------------------
# 2. IDENTIFY LABEL
# ------------------------------------------------------------

LABEL_COLUMN = "Label"

if LABEL_COLUMN not in df.columns:
    print("\nERROR: Label column not found.")
    exit()

print("\nLabel column:", LABEL_COLUMN)


# ------------------------------------------------------------
# 3. PREPARE FEATURES
# ------------------------------------------------------------

print("\nPreparing features...")

X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN]


# Remove non-numeric columns

non_numeric_columns = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

if len(non_numeric_columns) > 0:

    print("\nRemoving non-numeric columns:")

    for column in non_numeric_columns:
        print("-", column)

    X = X.drop(columns=non_numeric_columns)


print("\nUsable numeric features:", len(X.columns))


# Check missing values

if X.isnull().sum().sum() > 0:

    print("\nMissing values found.")

    X = X.fillna(0)

else:

    print("No missing/invalid values found.")


# ------------------------------------------------------------
# 4. IDENTIFY BEHAVIORAL FEATURES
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


available_behavioral = []

print("\nChecking behavioral features...")

for feature in behavioral_features:

    if feature in X.columns:

        print("FOUND :", feature)

        available_behavioral.append(feature)

    else:

        print("MISSING:", feature)


print(
    "\nBehavioral features available:",
    len(available_behavioral)
)


# ------------------------------------------------------------
# 5. CREATE BASELINE AND BEHAVIORAL DATA
# ------------------------------------------------------------

baseline_features = [
    column
    for column in X.columns
    if column not in available_behavioral
]


behavioral_features_final = baseline_features + available_behavioral


X_baseline = X[baseline_features]

X_behavioral = X[behavioral_features_final]


print("\nBASELINE FEATURES :", len(X_baseline.columns))
print("BEHAVIORAL FEATURES:", len(X_behavioral.columns))


# ------------------------------------------------------------
# 6. TRAIN / TEST SPLIT
# ------------------------------------------------------------

print("\nCreating train/test split...")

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
# 7. TRAIN BASELINE MODEL
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("TRAINING BASELINE RANDOM FOREST")
print("=" * 65)

baseline_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

baseline_model.fit(
    X_base_train,
    y_train
)

print("Baseline model training completed.")


# ------------------------------------------------------------
# 8. BASELINE PREDICTION
# ------------------------------------------------------------

print("\nGenerating baseline predictions...")

baseline_prediction = baseline_model.predict(
    X_base_test
)


# ------------------------------------------------------------
# 9. TRAIN BEHAVIORAL MODEL
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("TRAINING BEHAVIORAL RANDOM FOREST")
print("=" * 65)

behavioral_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

behavioral_model.fit(
    X_beh_train,
    y_train
)

print("Behavioral model training completed.")


# ------------------------------------------------------------
# 10. BEHAVIORAL PREDICTION
# ------------------------------------------------------------

print("\nGenerating behavioral predictions...")

behavioral_prediction = behavioral_model.predict(
    X_beh_test
)


# ------------------------------------------------------------
# 11. CALCULATE METRICS
# ------------------------------------------------------------

def calculate_metrics(y_true, prediction):

    return {
        "Accuracy": accuracy_score(
            y_true,
            prediction
        ),

        "Precision": precision_score(
            y_true,
            prediction,
            average="weighted",
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            prediction,
            average="weighted",
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_true,
            prediction,
            average="weighted",
            zero_division=0
        )
    }


baseline_metrics = calculate_metrics(
    y_test,
    baseline_prediction
)


behavioral_metrics = calculate_metrics(
    y_test,
    behavioral_prediction
)


# ------------------------------------------------------------
# 12. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("BASELINE MODEL RESULTS")
print("=" * 65)

for metric, value in baseline_metrics.items():

    print(
        f"{metric:<12}: {value:.4f}"
    )


print("\n" + "=" * 65)
print("BEHAVIORAL MODEL RESULTS")
print("=" * 65)

for metric, value in behavioral_metrics.items():

    print(
        f"{metric:<12}: {value:.4f}"
    )


# ------------------------------------------------------------
# 13. CALCULATE IMPROVEMENT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("MODEL IMPROVEMENT")
print("=" * 65)

comparison = []

for metric in baseline_metrics:

    baseline_value = baseline_metrics[metric]

    behavioral_value = behavioral_metrics[metric]

    change = behavioral_value - baseline_value

    comparison.append({
        "Metric": metric,
        "Baseline": baseline_value,
        "Behavioral": behavioral_value,
        "Change": change
    })

    print(
        f"{metric:<12}: "
        f"{change:+.4f}"
    )


# ------------------------------------------------------------
# 14. CLASSIFICATION REPORT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("BASELINE CLASSIFICATION REPORT")
print("=" * 65)

print(
    classification_report(
        y_test,
        baseline_prediction,
        zero_division=0
    )
)


print("\n" + "=" * 65)
print("BEHAVIORAL CLASSIFICATION REPORT")
print("=" * 65)

print(
    classification_report(
        y_test,
        behavioral_prediction,
        zero_division=0
    )
)


# ------------------------------------------------------------
# 15. CONFUSION MATRICES
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CONFUSION MATRICES")
print("=" * 65)


baseline_cm = confusion_matrix(
    y_test,
    baseline_prediction
)


behavioral_cm = confusion_matrix(
    y_test,
    behavioral_prediction
)


print("\nBaseline Confusion Matrix:")
print(baseline_cm)


print("\nBehavioral Confusion Matrix:")
print(behavioral_cm)


# ------------------------------------------------------------
# 16. SAVE RESULTS
# ------------------------------------------------------------

RESULTS_FOLDER = "05_Experiments_Results"

os.makedirs(
    RESULTS_FOLDER,
    exist_ok=True
)


# Save comparison

comparison_df = pd.DataFrame(
    comparison
)

comparison_file = os.path.join(
    RESULTS_FOLDER,
    "detailed_model_comparison.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False
)


# Save confusion matrices

baseline_cm_file = os.path.join(
    RESULTS_FOLDER,
    "baseline_confusion_matrix.csv"
)

behavioral_cm_file = os.path.join(
    RESULTS_FOLDER,
    "behavioral_confusion_matrix.csv"
)


pd.DataFrame(
    baseline_cm
).to_csv(
    baseline_cm_file,
    index=False
)


pd.DataFrame(
    behavioral_cm
).to_csv(
    behavioral_cm_file,
    index=False
)


# ------------------------------------------------------------
# 17. FINAL MESSAGE
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("\nResults saved to:")

print(comparison_file)
print(baseline_cm_file)
print(behavioral_cm_file)