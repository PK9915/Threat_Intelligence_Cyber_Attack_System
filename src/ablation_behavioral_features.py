
import os
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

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

RANDOM_STATE = 42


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
# LOAD DATASET
# ============================================================

print("=" * 70)
print("BEHAVIORAL FEATURE ABLATION EXPERIMENT")
print("=" * 70)

print("\nDataset:")
print(DATASET_PATH)

if not os.path.exists(DATASET_PATH):
    print("\nERROR: Dataset not found.")
    raise SystemExit

df = pd.read_csv(DATASET_PATH)

print("\nDataset loaded successfully.")
print("Rows   :", len(df))
print("Columns:", len(df.columns))


# ============================================================
# PREPARE DATA
# ============================================================

LABEL_COLUMN = "Label"

if LABEL_COLUMN not in df.columns:
    print("\nERROR: Label column not found.")
    raise SystemExit

X = df.drop(columns=[LABEL_COLUMN])
y = df[LABEL_COLUMN]

# Remove non-numeric columns
non_numeric_columns = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

if non_numeric_columns:
    print("\nRemoving non-numeric columns:")

    for column in non_numeric_columns:
        print("-", column)

    X = X.drop(columns=non_numeric_columns)

# Clean infinite and missing values
X = X.replace([float("inf"), float("-inf")], pd.NA)
X = X.fillna(0)

print("\nUsable numeric features:", len(X.columns))


# ============================================================
# CHECK BEHAVIORAL FEATURES
# ============================================================

print("\nChecking behavioral features...")

for feature in BEHAVIORAL_FEATURES:

    if feature in X.columns:
        print("FOUND :", feature)
    else:
        print("MISSING:", feature)
        raise SystemExit


# ============================================================
# CREATE COMMON TRAIN / TEST SPLIT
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
# FUNCTION TO TRAIN AND EVALUATE
# ============================================================

def evaluate_model(name, feature_columns):

    print("\n" + "=" * 70)
    print("TESTING:", name)
    print("=" * 70)

    print("Features used:", len(feature_columns))

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train[feature_columns],
        y_train
    )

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

    print("\nAccuracy :", round(accuracy, 6))
    print("Precision:", round(precision, 6))
    print("Recall   :", round(recall, 6))
    print("F1 Score :", round(f1, 6))

    return {
        "Experiment": name,
        "Removed_Feature": "None",
        "Feature_Count": len(feature_columns),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    }


# ============================================================
# FULL BEHAVIORAL MODEL
# ============================================================

print("\n")
print("=" * 70)
print("FULL BEHAVIORAL MODEL")
print("=" * 70)

results = []

full_result = evaluate_model(
    "All Behavioral Features",
    BEHAVIORAL_FEATURES
)

results.append(full_result)


# ============================================================
# ONE-FEATURE-REMOVED EXPERIMENTS
# ============================================================

print("\n")
print("=" * 70)
print("ONE-FEATURE-REMOVED ABLATION TEST")
print("=" * 70)

for removed_feature in BEHAVIORAL_FEATURES:

    remaining_features = [
        feature
        for feature in BEHAVIORAL_FEATURES
        if feature != removed_feature
    ]

    result = evaluate_model(
        "Without " + removed_feature,
        remaining_features
    )

    result["Removed_Feature"] = removed_feature

    results.append(result)


# ============================================================
# CREATE RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)

full_f1 = results_df.loc[
    results_df["Experiment"] == "All Behavioral Features",
    "F1_Score"
].iloc[0]


results_df["F1_Change_From_Full"] = (
    results_df["F1_Score"] - full_f1
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("FINAL ABLATION RESULTS")
print("=" * 70)

display_columns = [
    "Experiment",
    "Removed_Feature",
    "Feature_Count",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "F1_Change_From_Full"
]

print(
    results_df[display_columns].to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

csv_path = os.path.join(
    RESULTS_DIR,
    "behavioral_feature_ablation.csv"
)

txt_path = os.path.join(
    RESULTS_DIR,
    "behavioral_feature_ablation.txt"
)

results_df.to_csv(
    csv_path,
    index=False
)

with open(
    txt_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "BEHAVIORAL FEATURE ABLATION EXPERIMENT\n"
    )

    file.write("=" * 70 + "\n\n")

    file.write(
        results_df[display_columns].to_string(
            index=False
        )
    )

    file.write("\n")


# ============================================================
# FIND MOST IMPORTANT FEATURES
# ============================================================

print("\n")
print("=" * 70)
print("ABLATION INTERPRETATION")
print("=" * 70)

ablation_results = results_df[
    results_df["Removed_Feature"] != "None"
].copy()

ablation_results = ablation_results.sort_values(
    "F1_Change_From_Full"
)

print("\nFeatures whose removal caused the largest F1 decrease:")

print(
    ablation_results[
        [
            "Removed_Feature",
            "F1_Score",
            "F1_Change_From_Full"
        ]
    ].to_string(index=False)
)


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("ABLATION EXPERIMENT COMPLETED")
print("=" * 70)

print("\nResults saved to:")
print(csv_path)

print(txt_path)