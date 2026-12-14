import pandas as pd
import joblib
from pathlib import Path

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

DATASET_PATH = Path("data/model_ready/model_dataset.csv")
MAIN_MODEL_PATH = Path("data/models/behavioral_random_forest.pkl")
BEHAVIOR_MODEL_PATH = Path("data/models/behavior_profile_model.pkl")

OUTPUT_PATH = Path(
    "05_Experiments_Results/integrated_pipeline_validation.csv"
)

# ------------------------------------------------------------
# BEHAVIORAL FEATURES
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# RISK CALCULATION
# ------------------------------------------------------------

def calculate_behavioral_evidence(
    ml_attack_detected,
    main_prediction,
    main_confidence,
    behavior_prediction,
    behavior_confidence
):

    if not ml_attack_detected:
        return "NONE", 0

    if main_prediction == behavior_prediction:

        average_confidence = (
            main_confidence + behavior_confidence
        ) / 2

        if average_confidence >= 0.90:
            return "STRONG", 20

        elif average_confidence >= 0.70:
            return "MODERATE", 10

        else:
            return "WEAK", 5

    return "DISAGREEMENT", 0


def calculate_risk(
    ml_attack_detected,
    ml_confidence,
    behavioral_score
):

    score = 0

    if ml_attack_detected:

        score += 40

        if ml_confidence >= 0.90:
            score += 10

        elif ml_confidence >= 0.70:
            score += 5

        score += behavioral_score

    if score >= 80:
        level = "CRITICAL"

    elif score >= 60:
        level = "HIGH"

    elif score >= 30:
        level = "MEDIUM"

    else:
        level = "LOW"

    return score, level


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

print("=" * 70)
print("MULTI-SAMPLE INTEGRATED PIPELINE VALIDATION")
print("=" * 70)

print("\n[1] Loading models...")

main_model = joblib.load(MAIN_MODEL_PATH)
behavior_model = joblib.load(BEHAVIOR_MODEL_PATH)

print("    Main ML model loaded.")
print("    Behavioral ML model loaded.")

print("\n[2] Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"    Dataset rows: {len(df)}")

# ------------------------------------------------------------
# PREPARE FEATURES
# ------------------------------------------------------------

X = df.drop(columns=["Label", "Source_File"], errors="ignore")
X = X.select_dtypes(include="number")

X = X.replace([float("inf"), float("-inf")], 0)
X = X.fillna(0)

y = df["Label"]

# ------------------------------------------------------------
# SELECT SAMPLES
# ------------------------------------------------------------

attack_classes = [
    "DDoS",
    "DoS Hulk",
    "DoS GoldenEye",
    "PortScan",
    "FTP-Patator",
    "SSH-Patator",
    "Web Attack – XSS"
]

selected_indices = []

# First BENIGN sample
benign_index = df[df["Label"] == "BENIGN"].index[0]
selected_indices.append(benign_index)

# One sample from each selected attack class
for attack_class in attack_classes:

    matches = df[df["Label"] == attack_class]

    if len(matches) > 0:
        selected_indices.append(matches.index[0])

# ------------------------------------------------------------
# RUN VALIDATION
# ------------------------------------------------------------

results = []

print("\n[3] Running integrated validation...\n")

for index in selected_indices:

    row = X.loc[[index]]

    actual_label = y.loc[index]

    # Main ML
    main_probabilities = main_model.predict_proba(row)[0]

    main_best_index = main_probabilities.argmax()

    main_prediction = main_model.classes_[main_best_index]

    main_confidence = main_probabilities[main_best_index]

    ml_attack_detected = main_prediction != "BENIGN"

    # Behavioral ML
    behavior_row = row[BEHAVIORAL_FEATURES]

    behavior_probabilities = (
        behavior_model.predict_proba(behavior_row)[0]
    )

    behavior_best_index = behavior_probabilities.argmax()

    behavior_prediction = (
        behavior_model.classes_[behavior_best_index]
    )

    behavior_confidence = (
        behavior_probabilities[behavior_best_index]
    )

    # Behavioral evidence
    behavioral_level, behavioral_score = (
        calculate_behavioral_evidence(
            ml_attack_detected,
            main_prediction,
            main_confidence,
            behavior_prediction,
            behavior_confidence
        )
    )

    # Risk
    risk_score, risk_level = calculate_risk(
        ml_attack_detected,
        main_confidence,
        behavioral_score
    )

    agreement = (
        main_prediction == behavior_prediction
    )

    results.append({
        "Actual_Label": actual_label,
        "Main_Prediction": main_prediction,
        "Main_Confidence": round(main_confidence, 4),
        "Behavioral_Prediction": behavior_prediction,
        "Behavioral_Confidence": round(
            behavior_confidence, 4
        ),
        "Agreement": agreement,
        "Behavioral_Evidence": behavioral_level,
        "Behavioral_Score": behavioral_score,
        "Risk_Score": risk_score,
        "Risk_Level": risk_level
    })

    print("-" * 70)
    print(f"Actual Label          : {actual_label}")
    print(f"Main Prediction       : {main_prediction}")
    print(f"Main Confidence       : {main_confidence:.2%}")
    print(f"Behavior Prediction   : {behavior_prediction}")
    print(f"Behavior Confidence   : {behavior_confidence:.2%}")
    print(f"Model Agreement       : {agreement}")
    print(f"Behavioral Evidence   : {behavioral_level}")
    print(f"Behavioral Score      : +{behavioral_score}")
    print(f"Risk Score            : {risk_score}/100")
    print(f"Risk Level            : {risk_level}")

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 70)
print("VALIDATION COMPLETE")
print("=" * 70)

print(f"\nSamples tested: {len(results_df)}")

print("\nResults:")
print(results_df.to_string(index=False))

print(f"\nResults saved to:")
print(OUTPUT_PATH)