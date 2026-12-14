import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = Path("data/model_ready/model_dataset.csv")

MAIN_MODEL_PATH = Path(
    "data/models/behavioral_random_forest.pkl"
)

BEHAVIOR_MODEL_PATH = Path(
    "data/models/behavior_profile_model.pkl"
)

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


# ============================================================
# START
# ============================================================

print("=" * 70)
print("MAIN ML vs BEHAVIORAL ML AGREEMENT VALIDATION")
print("=" * 70)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(DATASET_PATH)

print(f"\nDataset rows    : {len(df)}")
print(f"Dataset columns : {len(df.columns)}")


# ============================================================
# LOAD MODELS
# ============================================================

print("\nLoading models...")

main_model = joblib.load(MAIN_MODEL_PATH)
behavior_model = joblib.load(BEHAVIOR_MODEL_PATH)

print("Main ML model       : loaded")
print("Behavioral ML model : loaded")


# ============================================================
# PREPARE FEATURES
# ============================================================

# Main model expects 87 features
main_features = list(main_model.feature_names_in_)

missing_main = [
    feature for feature in main_features
    if feature not in df.columns
]

if missing_main:

    print("\nERROR: Missing main-model features:")

    for feature in missing_main:
        print(f"  - {feature}")

    raise SystemExit


missing_behavior = [
    feature
    for feature in BEHAVIORAL_FEATURES
    if feature not in df.columns
]

if missing_behavior:

    print("\nERROR: Missing behavioral features:")

    for feature in missing_behavior:
        print(f"  - {feature}")

    raise SystemExit


X_main = df[main_features].copy()

X_behavior = df[BEHAVIORAL_FEATURES].copy()

y = df["Label"].copy()


# Clean values

X_main = X_main.replace(
    [np.inf, -np.inf],
    np.nan
).fillna(0)

X_behavior = X_behavior.replace(
    [np.inf, -np.inf],
    np.nan
).fillna(0)


# ============================================================
# SAME TEST SPLIT
# ============================================================

# Use the same split for both models.
#
# The split is generated from the labels only, ensuring
# that both models evaluate exactly the same test rows.

indices = np.arange(len(df))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_main_test = X_main.iloc[test_idx]

X_behavior_test = X_behavior.iloc[test_idx]

y_test = y.iloc[test_idx]


print("\nTest samples:", len(test_idx))


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

main_predictions = main_model.predict(
    X_main_test
)

behavior_predictions = behavior_model.predict(
    X_behavior_test
)

main_probabilities = main_model.predict_proba(
    X_main_test
)

behavior_probabilities = behavior_model.predict_proba(
    X_behavior_test
)


# ============================================================
# CONFIDENCE
# ============================================================

main_classes = list(main_model.classes_)

behavior_classes = list(
    behavior_model.classes_
)


main_confidence = np.max(
    main_probabilities,
    axis=1
)

behavior_confidence = np.max(
    behavior_probabilities,
    axis=1
)


# ============================================================
# AGREEMENT
# ============================================================

agreement = (
    main_predictions ==
    behavior_predictions
)


agreement_percentage = (
    agreement.mean() * 100
)


# ============================================================
# RESULT DATAFRAME
# ============================================================

results = pd.DataFrame({

    "Actual_Label": y_test.values,

    "Main_ML_Prediction":
        main_predictions,

    "Main_ML_Confidence":
        main_confidence,

    "Behavioral_Prediction":
        behavior_predictions,

    "Behavioral_Confidence":
        behavior_confidence,

    "Models_Agree":
        agreement
})


# ============================================================
# AGREEMENT STATS
# ============================================================

total_samples = len(results)

agree_count = int(
    results["Models_Agree"].sum()
)

disagree_count = (
    total_samples -
    agree_count
)

print("\n" + "=" * 70)
print("OVERALL AGREEMENT")
print("=" * 70)

print(
    f"\nTotal test samples : {total_samples}"
)

print(
    f"Agreement          : "
    f"{agree_count} "
    f"({agreement_percentage:.2f}%)"
)

print(
    f"Disagreement       : "
    f"{disagree_count} "
    f"({100 - agreement_percentage:.2f}%)"
)


# ============================================================
# AVERAGE CONFIDENCE
# ============================================================

print("\nAverage confidence:")

print(
    f"Main ML       : "
    f"{results['Main_ML_Confidence'].mean() * 100:.2f}%"
)

print(
    f"Behavioral ML : "
    f"{results['Behavioral_Confidence'].mean() * 100:.2f}%"
)


# ============================================================
# AGREEMENT BY ACTUAL CLASS
# ============================================================

print("\n" + "=" * 70)
print("AGREEMENT BY ATTACK CLASS")
print("=" * 70)

class_results = []

for label in sorted(results["Actual_Label"].unique()):

    class_data = results[
        results["Actual_Label"] == label
    ]

    class_total = len(class_data)

    class_agreements = int(
        class_data["Models_Agree"].sum()
    )

    class_percentage = (
        class_agreements /
        class_total *
        100
    )

    class_results.append({

        "Actual_Class": label,

        "Samples": class_total,

        "Agreements": class_agreements,

        "Disagreements":
            class_total - class_agreements,

        "Agreement_Percentage":
            class_percentage,

        "Average_Main_Confidence":
            class_data[
                "Main_ML_Confidence"
            ].mean(),

        "Average_Behavior_Confidence":
            class_data[
                "Behavioral_Confidence"
            ].mean()
    })

    print(
        f"\n{label}"
    )

    print(
        f"  Samples       : {class_total}"
    )

    print(
        f"  Agreement     : "
        f"{class_agreements} "
        f"({class_percentage:.2f}%)"
    )

    print(
        f"  Main ML conf. : "
        f"{class_data['Main_ML_Confidence'].mean() * 100:.2f}%"
    )

    print(
        f"  Behavior conf.: "
        f"{class_data['Behavioral_Confidence'].mean() * 100:.2f}%"
    )


class_results_df = pd.DataFrame(
    class_results
)


# ============================================================
# AGREEMENT + HIGH CONFIDENCE
# ============================================================

high_confidence_threshold = 0.70

strong_agreement = (
    results["Models_Agree"] &
    (results["Main_ML_Confidence"] >=
     high_confidence_threshold) &
    (results["Behavioral_Confidence"] >=
     high_confidence_threshold)
)

strong_agreement_percentage = (
    strong_agreement.mean() * 100
)

print("\n" + "=" * 70)
print("STRONG AGREEMENT")
print("=" * 70)

print(
    f"\nThreshold per model : "
    f"{high_confidence_threshold * 100:.0f}%"
)

print(
    f"Strong agreement    : "
    f"{int(strong_agreement.sum())} / "
    f"{total_samples}"
)

print(
    f"Strong agreement %  : "
    f"{strong_agreement_percentage:.2f}%"
)


# ============================================================
# SAVE RESULTS
# ============================================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


detailed_file = (
    RESULTS_DIR /
    "behavior_model_agreement_detailed.csv"
)

class_file = (
    RESULTS_DIR /
    "behavior_model_agreement_by_class.csv"
)


results.to_csv(
    detailed_file,
    index=False
)

class_results_df.to_csv(
    class_file,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_file = (
    RESULTS_DIR /
    "behavior_model_agreement_summary.txt"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "MAIN ML vs BEHAVIORAL ML AGREEMENT\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(
        f"Total test samples: "
        f"{total_samples}\n"
    )

    f.write(
        f"Agreements: "
        f"{agree_count}\n"
    )

    f.write(
        f"Disagreements: "
        f"{disagree_count}\n"
    )

    f.write(
        f"Agreement percentage: "
        f"{agreement_percentage:.2f}%\n\n"
    )

    f.write(
        f"Average Main ML confidence: "
        f"{results['Main_ML_Confidence'].mean() * 100:.2f}%\n"
    )

    f.write(
        f"Average Behavioral confidence: "
        f"{results['Behavioral_Confidence'].mean() * 100:.2f}%\n\n"
    )

    f.write(
        f"Strong agreement percentage: "
        f"{strong_agreement_percentage:.2f}%\n"
    )


print("\n" + "=" * 70)
print("RESULTS SAVED")
print("=" * 70)

print(
    f"\n{detailed_file}"
)

print(
    f"{class_file}"
)

print(
    f"{summary_file}"
)

print("\nAgreement validation completed.")