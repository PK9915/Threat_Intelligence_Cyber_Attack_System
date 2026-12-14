
import pandas as pd
import joblib
from pathlib import Path

from behavior_profile_matcher import (
    create_behavior_profiles,
    match_behavior_profile
)


# ============================================================
# THREAT INTELLIGENCE-BASED CYBER ATTACK DETECTION
# REAL ML + BEHAVIORAL ML + BEHAVIOR PROFILE + THREATFOX
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# MODEL PATHS
# ============================================================

MAIN_MODEL_PATH = (
    BASE_DIR
    / "data"
    / "models"
    / "behavioral_random_forest.pkl"
)

BEHAVIOR_MODEL_PATH = (
    BASE_DIR
    / "data"
    / "models"
    / "behavior_profile_model.pkl"
)

DATASET_PATH = (
    BASE_DIR
    / "data"
    / "model_ready"
    / "model_dataset.csv"
)

EVENTS_PATH = (
    BASE_DIR
    / "data"
    / "threat_intelligence"
    / "test_network_events.csv"
)

IOC_PATH = (
    BASE_DIR
    / "data"
    / "threat_intelligence"
    / "ioc_database.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "threat_intelligence"
    / "real_integrated_results.csv"
)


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
# BEHAVIORAL EVIDENCE
# ============================================================

def calculate_behavioral_evidence(
    ml_attack_detected,
    main_prediction,
    main_confidence,
    behavior_prediction,
    behavior_confidence
):

    # BENIGN traffic should not receive
    # attack behavioral evidence
    if not ml_attack_detected:

        return {
            "level": "NONE",
            "score": 0,
            "agreement":
                main_prediction == behavior_prediction,
            "reason":
                "Traffic was classified as BENIGN "
                "by the main ML model."
        }

    # Both models detected the same attack class
    if main_prediction == behavior_prediction:

        average_confidence = (
            main_confidence +
            behavior_confidence
        ) / 2

        if average_confidence >= 0.90:

            return {
                "level": "STRONG",
                "score": 20,
                "agreement": True,
                "reason":
                    "Main ML and behavioral ML "
                    "strongly agree."
            }

        elif average_confidence >= 0.70:

            return {
                "level": "MODERATE",
                "score": 10,
                "agreement": True,
                "reason":
                    "Main ML and behavioral ML "
                    "moderately agree."
            }

        else:

            return {
                "level": "WEAK",
                "score": 5,
                "agreement": True,
                "reason":
                    "Main ML and behavioral ML "
                    "weakly agree."
            }

    # Models detected different classes
    return {
        "level": "DISAGREEMENT",
        "score": 0,
        "agreement": False,
        "reason":
            "Main ML and behavioral ML "
            "predicted different classes."
    }


# ============================================================
# RISK ASSESSMENT
# ============================================================

def calculate_risk(
    ml_attack_detected,
    ml_confidence,
    behavioral_score,
    behavioral_level,
    behavior_profile_score,
    behavior_profile_level,
    threatfox_match,
    threatfox_confidence
):

    score = 0
    reasons = []

    # --------------------------------------------------------
    # 1. Main ML evidence
    # --------------------------------------------------------

    if ml_attack_detected:

        score += 40

        reasons.append(
            "ML model detected attack activity."
        )

        if ml_confidence >= 0.90:

            score += 10

            reasons.append(
                "ML attack confidence is very high."
            )

        elif ml_confidence >= 0.70:

            score += 5

            reasons.append(
                "ML attack confidence is high."
            )

    else:

        reasons.append(
            "ML model classified the traffic as BENIGN."
        )

    # --------------------------------------------------------
    # 2. Behavioral ML evidence
    # --------------------------------------------------------

    if behavioral_score > 0:

        score += behavioral_score

        if behavioral_level == "STRONG":

            reasons.append(
                "Behavioral ML strongly supports "
                "the main ML prediction."
            )

        elif behavioral_level == "MODERATE":

            reasons.append(
                "Behavioral ML moderately supports "
                "the main ML prediction."
            )

        elif behavioral_level == "WEAK":

            reasons.append(
                "Behavioral ML provides weak "
                "supporting evidence."
            )

    else:

        reasons.append(
            "Behavioral ML does not provide "
            "attack supporting evidence."
        )

    # --------------------------------------------------------
    # 3. Behavior Profile Evidence
    # --------------------------------------------------------

    if ml_attack_detected:

        if behavior_profile_score >= 70:

            score += 20

            reasons.append(
                "Strong similarity to the detected "
                "attack behavior profile."
            )

        elif behavior_profile_score >= 50:

            score += 10

            reasons.append(
                "Moderate similarity to the detected "
                "attack behavior profile."
            )

        elif behavior_profile_score >= 30:

            score += 5

            reasons.append(
                "Weak similarity to the detected "
                "attack behavior profile."
            )

        else:

            reasons.append(
                "Low similarity to the detected "
                "attack behavior profile."
            )

    # --------------------------------------------------------
    # 4. ThreatFox intelligence
    # --------------------------------------------------------

    if threatfox_match:

        score += 20

        reasons.append(
            "IOC matched a known ThreatFox indicator."
        )

        if threatfox_confidence >= 90:

            score += 10

            reasons.append(
                "ThreatFox IOC confidence is very high."
            )

        elif threatfox_confidence >= 70:

            score += 5

            reasons.append(
                "ThreatFox IOC confidence is high."
            )

    # --------------------------------------------------------
    # Limit score
    # --------------------------------------------------------

    score = min(score, 100)

    # --------------------------------------------------------
    # Risk level
    # --------------------------------------------------------

    if score >= 80:

        risk_level = "CRITICAL"

    elif score >= 60:

        risk_level = "HIGH"

    elif score >= 30:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"

    return score, risk_level, reasons


# ============================================================
# START PIPELINE
# ============================================================

print("=" * 70)
print(
    "REAL ML + BEHAVIORAL ML + "
    "BEHAVIOR PROFILE + THREATFOX PIPELINE"
)
print("=" * 70)


# ============================================================
# LOAD MODELS
# ============================================================

print("\n[1] Loading trained models...")

main_model = joblib.load(
    MAIN_MODEL_PATH
)

behavior_model = joblib.load(
    BEHAVIOR_MODEL_PATH
)

print("    Main ML model loaded.")
print("    Behavioral ML model loaded.")

print(
    f"    Main ML features: "
    f"{len(main_model.feature_names_in_)}"
)

print(
    f"    Main ML classes: "
    f"{len(main_model.classes_)}"
)

print(
    f"    Behavioral features: "
    f"{len(BEHAVIORAL_FEATURES)}"
)


# ============================================================
# LOAD DATASET
# ============================================================

print("\n[2] Loading model dataset...")

dataset = pd.read_csv(
    DATASET_PATH
)

print(
    f"    Dataset rows: "
    f"{len(dataset)}"
)

print(
    f"    Dataset columns: "
    f"{len(dataset.columns)}"
)


# ============================================================
# VERIFY MAIN MODEL FEATURES
# ============================================================

missing_main_features = [
    feature
    for feature in main_model.feature_names_in_
    if feature not in dataset.columns
]

if missing_main_features:

    print(
        "\nERROR: Missing main ML features:"
    )

    print(
        missing_main_features
    )

    raise SystemExit(1)


# ============================================================
# VERIFY BEHAVIORAL FEATURES
# ============================================================

missing_behavior_features = [
    feature
    for feature in BEHAVIORAL_FEATURES
    if feature not in dataset.columns
]

if missing_behavior_features:

    print(
        "\nERROR: Missing behavioral features:"
    )

    print(
        missing_behavior_features
    )

    raise SystemExit(1)


print(
    "    All required model features are available."
)


# ============================================================
# CREATE BEHAVIOR PROFILES
# ============================================================

print(
    "\n[3] Creating attack behavior profiles..."
)

behavior_profiles = create_behavior_profiles(
    dataset
)

print(
    f"    Behavior profiles created: "
    f"{len(behavior_profiles)}"
)


# ============================================================
# LOAD THREATFOX
# ============================================================

print(
    "\n[4] Loading ThreatFox IOC database..."
)

ioc_database = pd.read_csv(
    IOC_PATH
)

print(
    f"    ThreatFox IOCs: "
    f"{len(ioc_database)}"
)


# ============================================================
# BUILD IOC LOOKUP
# ============================================================

ioc_lookup = {}

for _, ioc_row in ioc_database.iterrows():

    ioc = str(
        ioc_row["IOC"]
    ).strip().lower()

    if not ioc:
        continue

    ioc_lookup[ioc] = {

        "IOC_Type":
            ioc_row["IOC_Type"],

        "Threat_Type":
            ioc_row["Threat_Type"],

        "Malware":
            ioc_row["Malware"],

        "Confidence":
            float(
                ioc_row["Confidence"]
            )
    }


# ============================================================
# LOAD CONTROLLED NETWORK EVENTS
# ============================================================

print(
    "\n[5] Loading network events "
    "for IOC enrichment..."
)

events = pd.read_csv(
    EVENTS_PATH
)

print(
    f"    Network events: "
    f"{len(events)}"
)


# ============================================================
# THREATFOX MATCHING
# ============================================================

def find_threatfox_match(event):

    fields = [
        "Source_IP",
        "Destination_IP",
        "Domain",
        "URL"
    ]

    for field in fields:

        if field not in event:
            continue

        value = str(
            event[field]
        ).strip().lower()

        if value in [
            "",
            "nan",
            "none"
        ]:
            continue

        if value in ioc_lookup:

            return {

                "match": True,

                "field": field,

                "ioc": value,

                "ioc_type":
                    ioc_lookup[value]["IOC_Type"],

                "threat_type":
                    ioc_lookup[value]["Threat_Type"],

                "malware":
                    ioc_lookup[value]["Malware"],

                "confidence":
                    ioc_lookup[value]["Confidence"]
            }

    return {

        "match": False,
        "field": "",
        "ioc": "",
        "ioc_type": "",
        "threat_type": "",
        "malware": "",
        "confidence": 0
    }


# ============================================================
# SELECT CONTROLLED ML TEST ROWS
# ============================================================

print(
    "\n[6] Preparing REAL ML test samples..."
)

benign_row = dataset[
    dataset["Label"]
    .astype(str)
    .str.upper()
    == "BENIGN"
].iloc[0]


attack_row = dataset[
    dataset["Label"]
    .astype(str)
    .str.upper()
    != "BENIGN"
].iloc[0]


test_rows = [

    (
        "ML_TEST_BENIGN",
        benign_row
    ),

    (
        "ML_TEST_ATTACK",
        attack_row
    )
]


# ============================================================
# RUN INTEGRATION
# ============================================================

results = []

for event_id, row in test_rows:

    print(
        "\n" + "-" * 70
    )

    # --------------------------------------------------------
    # Main ML prediction
    # --------------------------------------------------------

    X_main = (
        row[
            main_model.feature_names_in_
        ]
        .to_frame()
        .T
    )

    X_main = X_main.replace(
        [float("inf"), float("-inf")],
        0
    )

    X_main = X_main.fillna(0)

    main_prediction = (
        main_model.predict(
            X_main
        )[0]
    )

    main_probabilities = (
        main_model.predict_proba(
            X_main
        )[0]
    )

    main_best_index = (
        main_probabilities.argmax()
    )

    main_confidence = float(
        main_probabilities[
            main_best_index
        ]
    )

    predicted_label = (
        main_model.classes_[
            main_best_index
        ]
    )

    actual_label = row["Label"]

    ml_attack_detected = (
        str(predicted_label).upper()
        != "BENIGN"
    )

    # --------------------------------------------------------
    # Behavioral ML prediction
    # --------------------------------------------------------

    X_behavior = (
        row[
            BEHAVIORAL_FEATURES
        ]
        .to_frame()
        .T
    )

    X_behavior = X_behavior.replace(
        [float("inf"), float("-inf")],
        0
    )

    X_behavior = X_behavior.fillna(0)

    behavior_prediction = (
        behavior_model.predict(
            X_behavior
        )[0]
    )

    behavior_probabilities = (
        behavior_model.predict_proba(
            X_behavior
        )[0]
    )

    behavior_best_index = (
        behavior_probabilities.argmax()
    )

    behavior_confidence = float(
        behavior_probabilities[
            behavior_best_index
        ]
    )

    behavior_predicted_label = (
        behavior_model.classes_[
            behavior_best_index
        ]
    )

    # --------------------------------------------------------
    # Behavioral ML evidence
    # --------------------------------------------------------

    behavioral_result = (
        calculate_behavioral_evidence(
            ml_attack_detected,
            predicted_label,
            main_confidence,
            behavior_predicted_label,
            behavior_confidence
        )
    )

    behavioral_score = (
        behavioral_result["score"]
    )

    behavioral_level = (
        behavioral_result["level"]
    )

    # --------------------------------------------------------
    # Behavior Profile
    # --------------------------------------------------------

    behavior_profile_result = (
        match_behavior_profile(
            row,
            behavior_profiles,
            predicted_label
        )
    )

    behavior_profile_score = (
        behavior_profile_result["score"]
    )

    behavior_profile_level = (
        behavior_profile_result["interpretation"]
    )

    # --------------------------------------------------------
    # ThreatFox
    # --------------------------------------------------------

    # Controlled integration test only.
    #
    # EVT001 contains kb200.org.
    #
    # This does NOT claim that the CIC-IDS2017
    # flow contacted kb200.org.

    threatfox_event = events.iloc[0]

    ti_result = find_threatfox_match(
        threatfox_event
    )

    # --------------------------------------------------------
    # Risk
    # --------------------------------------------------------

    risk_score, risk_level, reasons = (
        calculate_risk(

            ml_attack_detected,

            main_confidence,

            behavioral_score,

            behavioral_level,

            behavior_profile_score,

            behavior_profile_level,

            ti_result["match"],

            ti_result["confidence"]
        )
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print(
        f"\nEvent: {event_id}"
    )

    print(
        f"  Actual Label             : "
        f"{actual_label}"
    )

    print(
        f"  Main ML Prediction       : "
        f"{predicted_label}"
    )

    print(
        f"  Main ML Confidence       : "
        f"{main_confidence:.2%}"
    )

    print(
        f"  ML Attack Detected       : "
        f"{ml_attack_detected}"
    )

    print(
        f"  Behavioral Prediction    : "
        f"{behavior_predicted_label}"
    )

    print(
        f"  Behavioral Confidence    : "
        f"{behavior_confidence:.2%}"
    )

    print(
        f"  Behavioral Agreement     : "
        f"{behavioral_result['agreement']}"
    )

    print(
        f"  Behavioral Evidence      : "
        f"{behavioral_level}"
    )

    print(
        f"  Behavioral Score         : "
        f"+{behavioral_score}"
    )

    print(
        f"  Behavior Profile Score : "
        f"{behavior_profile_score:.2f}/100"
    )

    print(
        f"  Behavior Profile Result: "
        f"{behavior_profile_level}"
    )

    print(
        f"  ThreatFox Match        : "
        f"{ti_result['match']}"
    )

    if ti_result["match"]:

        print(
            f"  Matched IOC            : "
            f"{ti_result['ioc']}"
        )

        print(
            f"  IOC Type               : "
            f"{ti_result['ioc_type']}"
        )

        print(
            f"  Threat Type            : "
            f"{ti_result['threat_type']}"
        )

        print(
            f"  Malware                : "
            f"{ti_result['malware']}"
        )

        print(
            f"  ThreatFox Confidence   : "
            f"{ti_result['confidence']:.0f}%"
        )

    print(
        f"  Risk Score             : "
        f"{risk_score}/100"
    )

    print(
        f"  Risk Level             : "
        f"{risk_level}"
    )

    print(
        "  Reasons:"
    )

    for reason in reasons:

        print(
            f"    - {reason}"
        )

    # --------------------------------------------------------
    # Store result
    # --------------------------------------------------------

    results.append({

        "Event_ID":
            event_id,

        "Actual_Label":
            actual_label,

        "Predicted_Label":
            predicted_label,

        "ML_Confidence":
            round(
                main_confidence,
                4
            ),

        "ML_Attack_Detected":
            ml_attack_detected,

        "Behavioral_Prediction":
            behavior_predicted_label,

        "Behavioral_Confidence":
            round(
                behavior_confidence,
                4
            ),

        "Behavioral_Agreement":
            behavioral_result["agreement"],

        "Behavioral_Evidence":
            behavioral_level,

        "Behavioral_Score":
            behavioral_score,

        "Behavior_Profile_Score":
            round(
                behavior_profile_score,
                2
            ),

        "Behavior_Profile_Result":
            behavior_profile_level,

        "ThreatFox_Match":
            ti_result["match"],

        "Matched_IOC":
            ti_result["ioc"],

        "IOC_Type":
            ti_result["ioc_type"],

        "Threat_Type":
            ti_result["threat_type"],

        "Malware":
            ti_result["malware"],

        "ThreatFox_Confidence":
            ti_result["confidence"],

        "Risk_Score":
            risk_score,

        "Risk_Level":
            risk_level,

        "Reasons":
            " | ".join(reasons)
    })


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "REAL INTEGRATION TEST COMPLETE"
)

print(
    "=" * 70
)

print(
    "\nResults saved to:"
)

print(
    OUTPUT_PATH
)

print(
    "\nFinal Summary:"
)

print(
    results_df[
        [
            "Event_ID",
            "Actual_Label",
            "Predicted_Label",
            "ML_Confidence",
            "Behavioral_Prediction",
            "Behavioral_Confidence",
            "Behavioral_Evidence",
            "Behavioral_Score",
            "Behavior_Profile_Score",
            "Behavior_Profile_Result",
            "ThreatFox_Match",
            "Risk_Score",
            "Risk_Level"
        ]
    ].to_string(
        index=False
    )
)

print(
    "\n" + "=" * 70
)