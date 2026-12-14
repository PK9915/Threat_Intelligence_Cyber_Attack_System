import os
import glob
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# ATTACK-WISE BEHAVIORAL ANALYSIS
# Threat Intelligence-Based Cyber Attack Detection
# and Behavioral Analysis System
# ============================================================

print("=" * 70)
print("ATTACK-WISE BEHAVIORAL ANALYSIS")
print("=" * 70)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_FOLDER = os.path.join(
    PROJECT_ROOT,
    "data"
)

RESULT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "05_Experiments_Results"
)

os.makedirs(RESULT_FOLDER, exist_ok=True)


# ============================================================
# 2. FIND MODEL-READY DATASET
# ============================================================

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

    print("\nERROR: Model-ready dataset not found.")

    raise SystemExit


print("\nDataset found:")
print(dataset_path)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully.")

print("Rows   :", len(df))
print("Columns:", len(df.columns))


# ============================================================
# 4. FIND LABEL COLUMN
# ============================================================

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

    raise SystemExit


print("\nLabel column:", label_column)


# ============================================================
# 5. PREPARE FEATURES
# ============================================================

X = df.drop(
    columns=[label_column]
).copy()

y = df[label_column].copy()


# Remove Source_File if present

if "Source_File" in X.columns:

    X = X.drop(
        columns=["Source_File"]
    )


# Keep numeric features only

X = X.select_dtypes(
    include=["number"]
)


# Replace invalid values

X = X.replace(
    [float("inf"), float("-inf")],
    pd.NA
)

X = X.fillna(0)


print("\nTotal usable features:", X.shape[1])


# ============================================================
# 6. BEHAVIORAL FEATURES
# ============================================================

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

for feature in behavioral_features:

    if feature in X.columns:

        available_behavioral.append(feature)


print(
    "\nBehavioral features found:",
    len(available_behavioral)
)

for feature in available_behavioral:

    print("-", feature)


# ============================================================
# 7. CREATE BASELINE FEATURE SET
# ============================================================

baseline_features = [

    column

    for column in X.columns

    if column not in available_behavioral

]


X_baseline = X[
    baseline_features
].copy()


X_behavioral = X[
    baseline_features +
    available_behavioral
].copy()


print(
    "\nBaseline features:",
    X_baseline.shape[1]
)

print(
    "Combined features:",
    X_behavioral.shape[1]
)


# ============================================================
# 8. SAME TRAIN / TEST SPLIT
# ============================================================

print("\nCreating common train/test split...")

train_index, test_index = train_test_split(
    range(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=y
)


X_base_train = X_baseline.iloc[
    train_index
]

X_base_test = X_baseline.iloc[
    test_index
]


X_beh_train = X_behavioral.iloc[
    train_index
]

X_beh_test = X_behavioral.iloc[
    test_index
]


y_train = y.iloc[
    train_index
]

y_test = y.iloc[
    test_index
]


print(
    "Training rows:",
    len(train_index)
)

print(
    "Testing rows :",
    len(test_index)
)


# ============================================================
# 9. TRAIN BASELINE MODEL
# ============================================================

print("\nTraining baseline Random Forest...")

baseline_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

baseline_model.fit(
    X_base_train,
    y_train
)


baseline_prediction = baseline_model.predict(
    X_base_test
)


# ============================================================
# 10. TRAIN BEHAVIORAL MODEL
# ============================================================

print("\nTraining behavioral/combined Random Forest...")

behavioral_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

behavioral_model.fit(
    X_beh_train,
    y_train
)


behavioral_prediction = behavioral_model.predict(
    X_beh_test
)


# ============================================================
# 11. CLASSIFICATION REPORTS
# ============================================================

print("\nGenerating attack-wise reports...")


baseline_report = classification_report(
    y_test,
    baseline_prediction,
    output_dict=True,
    zero_division=0
)


behavioral_report = classification_report(
    y_test,
    behavioral_prediction,
    output_dict=True,
    zero_division=0
)


# ============================================================
# 12. COMPARE EACH ATTACK
# ============================================================

rows = []


attack_labels = sorted(
    set(y_test)
)


for attack in attack_labels:

    base = baseline_report.get(
        attack,
        {}
    )

    beh = behavioral_report.get(
        attack,
        {}
    )


    rows.append({

        "Attack": attack,

        "Baseline_Precision":
            base.get("precision", 0),

        "Behavioral_Precision":
            beh.get("precision", 0),

        "Baseline_Recall":
            base.get("recall", 0),

        "Behavioral_Recall":
            beh.get("recall", 0),

        "Baseline_F1":
            base.get("f1-score", 0),

        "Behavioral_F1":
            beh.get("f1-score", 0),

        "F1_Change":
            beh.get("f1-score", 0)
            -
            base.get("f1-score", 0),

        "Recall_Change":
            beh.get("recall", 0)
            -
            base.get("recall", 0),

        "Support":
            base.get("support", 0)

    })


comparison = pd.DataFrame(rows)


# ============================================================
# 13. SAVE ATTACK-WISE COMPARISON
# ============================================================

comparison_file = os.path.join(
    RESULT_FOLDER,
    "attack_behavior_comparison.csv"
)


comparison.to_csv(
    comparison_file,
    index=False
)


print("\nAttack-wise comparison saved:")
print(comparison_file)


# ============================================================
# 14. DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 90)

print(
    "ATTACK-WISE BASELINE VS BEHAVIORAL COMPARISON"
)

print("=" * 90)


print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 15. FIND MOST IMPROVED ATTACK
# ============================================================

attack_only = comparison[
    comparison["Attack"].str.upper()
    != "BENIGN"
].copy()


if len(attack_only) > 0:

    best_attack = attack_only.loc[
        attack_only["F1_Change"].idxmax()
    ]

    worst_attack = attack_only.loc[
        attack_only["F1_Change"].idxmin()
    ]


    print("\n")
    print("=" * 70)
    print("MOST IMPORTANT FINDINGS")
    print("=" * 70)


    print(
        "\nMost improved attack:"
    )

    print(
        best_attack[
            [
                "Attack",
                "Baseline_F1",
                "Behavioral_F1",
                "F1_Change"
            ]
        ].to_string()
    )


    print(
        "\nAttack with largest F1 decrease:"
    )

    print(
        worst_attack[
            [
                "Attack",
                "Baseline_F1",
                "Behavioral_F1",
                "F1_Change"
            ]
        ].to_string()
    )


# ============================================================
# 16. CONFUSION MATRICES
# ============================================================

labels = sorted(
    set(y_test)
)


baseline_cm = confusion_matrix(
    y_test,
    baseline_prediction,
    labels=labels
)


behavioral_cm = confusion_matrix(
    y_test,
    behavioral_prediction,
    labels=labels
)


baseline_cm_file = os.path.join(
    RESULT_FOLDER,
    "attack_behavior_baseline_confusion_matrix.csv"
)


behavioral_cm_file = os.path.join(
    RESULT_FOLDER,
    "attack_behavior_behavioral_confusion_matrix.csv"
)


pd.DataFrame(
    baseline_cm,
    index=labels,
    columns=labels
).to_csv(
    baseline_cm_file
)


pd.DataFrame(
    behavioral_cm,
    index=labels,
    columns=labels
).to_csv(
    behavioral_cm_file
)


# ============================================================
# 17. SAVE TEXT REPORT
# ============================================================

report_file = os.path.join(
    RESULT_FOLDER,
    "attack_behavior_analysis.txt"
)


with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "ATTACK-WISE BEHAVIORAL ANALYSIS\n"
    )

    file.write(
        "=" * 70 + "\n\n"
    )

    file.write(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    file.write("\n\n")

    file.write(
        "Interpretation:\n"
    )

    file.write(
        "Positive F1_Change means behavioral features "
        "improved that attack's classification.\n"
    )

    file.write(
        "Negative F1_Change means behavioral features "
        "reduced that attack's classification performance.\n"
    )


print("\n")
print("=" * 70)

print("ATTACK-WISE ANALYSIS COMPLETED")

print("=" * 70)

print("\nFiles created:")

print(
    "- attack_behavior_comparison.csv"
)

print(
    "- attack_behavior_baseline_confusion_matrix.csv"
)

print(
    "- attack_behavior_behavioral_confusion_matrix.csv"
)

print(
    "- attack_behavior_analysis.txt"
)

print("\nNext research step:")
print(
    "Use the attack-wise results to identify "
    "where behavioral analysis provides useful information."
)