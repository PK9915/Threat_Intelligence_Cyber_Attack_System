import os
import sys
import joblib
import pandas as pd
from datetime import datetime

from live_flow_adapter import (
    adapt_cicflowmeter,
    add_behavioral_features
)

from threat_intelligence_matcher import match_ioc

from behavior_profile_matcher import (
    create_behavior_profiles,
    match_behavior_profile
)


# ============================================================
# THREAT INTELLIGENCE-BASED CYBER ATTACK DETECTION
# LIVE DETECTION PIPELINE
#
# CICFlowMeter
#     ↓
# Main ML
#     ↓
# Behavioral ML
#     ↓
# Behavioral Evidence
#     ↓
# Behavior Profile
#     ↓
# ThreatFox
#     ↓
# Risk Assessment
#     ↓
# CSV Results
# ============================================================


# ============================================================
# PROJECT BASE PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# MODEL AND DATA PATHS
# ============================================================

MAIN_MODEL_PATH = os.path.join(
    BASE_DIR,
    "data",
    "models",
    "behavioral_random_forest.pkl"
)

BEHAVIOR_MODEL_PATH = os.path.join(
    BASE_DIR,
    "data",
    "models",
    "behavior_profile_model.pkl"
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "data",
    "model_ready",
    "model_dataset.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "threat_intelligence",
    "live_detection_results.csv"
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
# ARGUMENT CHECK
# ============================================================

if len(sys.argv) < 2:

    print(
        "ERROR: Flow CSV path was not provided."
    )

    print(
        "Usage: python live_ml_prediction.py <flow_csv>"
    )

    sys.exit(1)


cic_path = sys.argv[1]


if not os.path.exists(cic_path):

    print(
        "ERROR: Flow CSV not found:"
    )

    print(cic_path)

    sys.exit(1)


print(
    f"Using Flow CSV: {cic_path}"
)


# ============================================================
# LOAD MODELS
# ============================================================

print(
    "\nLoading ML models..."
)


model = joblib.load(
    MAIN_MODEL_PATH,
    mmap_mode="r"
)


behavior_model = joblib.load(
    BEHAVIOR_MODEL_PATH,
    mmap_mode="r"
)


print(
    "Main ML model loaded."
)

print(
    "Behavioral ML model loaded."
)


# ============================================================
# LOAD DATASET FOR BEHAVIOR PROFILES
# ============================================================

print(
    "\nLoading behavior profile dataset..."
)


if not os.path.exists(DATASET_PATH):

    print(
        "ERROR: Model dataset not found:"
    )

    print(DATASET_PATH)

    sys.exit(1)


profile_dataset = pd.read_csv(
    DATASET_PATH
)


print(
    f"Profile dataset rows: "
    f"{len(profile_dataset)}"
)


# ============================================================
# CREATE BEHAVIOR PROFILES
# ============================================================

print(
    "\nCreating attack behavior profiles..."
)


behavior_profiles = create_behavior_profiles(
    profile_dataset
)


print(
    f"Behavior profiles created: "
    f"{len(behavior_profiles)}"
)


# ============================================================
# LOAD CICFLOWMETER DATA
# ============================================================

print(
    "\nLoading CICFlowMeter data..."
)


df = pd.read_csv(
    cic_path
)


print(
    f"Flows loaded: {len(df)}"
)


# ============================================================
# ADAPT CICFLOWMETER FEATURES
# ============================================================

print(
    "\nPreparing live flow features..."
)


df = adapt_cicflowmeter(
    df
)


df = add_behavioral_features(
    df
)


# ============================================================
# MAIN ML FEATURES
# ============================================================

model_features = list(
    model.feature_names_in_
)


missing_features = [

    feature

    for feature in model_features

    if feature not in df.columns

]


if missing_features:

    print(
        "\nERROR: Required ML features are missing:"
    )

    for feature in missing_features:

        print(
            f"  - {feature}"
        )

    sys.exit(1)


X = df[
    model_features
].apply(
    pd.to_numeric,
    errors="coerce"
)


X = X.replace(
    [float("inf"), float("-inf")],
    0
).fillna(0)


# ============================================================
# BEHAVIORAL ML FEATURES
# ============================================================

missing_behavior_features = [

    feature

    for feature in BEHAVIORAL_FEATURES

    if feature not in df.columns

]


if missing_behavior_features:

    print(
        "\nERROR: Behavioral features are missing:"
    )

    for feature in missing_behavior_features:

        print(
            f"  - {feature}"
        )

    sys.exit(1)


X_behavior = df[
    BEHAVIORAL_FEATURES
].apply(
    pd.to_numeric,
    errors="coerce"
)


X_behavior = X_behavior.replace(
    [float("inf"), float("-inf")],
    0
).fillna(0)


# ============================================================
# MAIN ML PREDICTION
# ============================================================

print(
    "\nRunning main ML prediction..."
)


predictions = model.predict(
    X
)


probabilities = model.predict_proba(
    X
)


confidence = probabilities.max(
    axis=1
)


# ============================================================
# BEHAVIORAL ML PREDICTION
# ============================================================

print(
    "Running behavioral ML prediction..."
)


behavior_predictions = behavior_model.predict(
    X_behavior
)


behavior_probabilities = (
    behavior_model.predict_proba(
        X_behavior
    )
)


behavior_confidence = (
    behavior_probabilities.max(
        axis=1
    )
)


# ============================================================
# LIVE DETECTION
# ============================================================

print(
    "\n========== LIVE ML + BEHAVIORAL + PROFILE + THREATFOX DETECTION ==========\n"
)


results = []


# ============================================================
# PROCESS EVERY FLOW
# ============================================================

for i in range(len(df)):

    # --------------------------------------------------------
    # BASIC FLOW INFORMATION
    # --------------------------------------------------------

    source_ip = str(
        df.iloc[i].get(
            "Src IP",
            ""
        )
    )

    destination_ip = str(
        df.iloc[i].get(
            "Dst IP",
            ""
        )
    )

    destination_port = df.iloc[i].get(
        "Destination Port",
        ""
    )


    # --------------------------------------------------------
    # MAIN PREDICTION
    # --------------------------------------------------------

    main_prediction = str(
        predictions[i]
    )

    main_confidence = float(
        confidence[i]
    )


    # --------------------------------------------------------
    # BEHAVIORAL PREDICTION
    # --------------------------------------------------------

    behavior_prediction = str(
        behavior_predictions[i]
    )

    behavior_conf = float(
        behavior_confidence[i]
    )


    # --------------------------------------------------------
    # ATTACK STATUS
    # --------------------------------------------------------

    ml_attack_detected = (
        main_prediction != "BENIGN"
    )


    # --------------------------------------------------------
    # MODEL AGREEMENT
    # --------------------------------------------------------

    if (
        main_prediction
        ==
        behavior_prediction
    ):

        agreement = "AGREE"

    else:

        agreement = "DISAGREE"


    # --------------------------------------------------------
    # BEHAVIORAL EVIDENCE
    # --------------------------------------------------------

    if not ml_attack_detected:

        behavioral_evidence = "NONE"

        behavioral_score = 0

        behavioral_reason = (
            "Main ML classified traffic as BENIGN."
        )

    elif agreement == "AGREE":

        average_confidence = (

            main_confidence
            +
            behavior_conf

        ) / 2


        if average_confidence >= 0.90:

            behavioral_evidence = "STRONG"

            behavioral_score = 20

            behavioral_reason = (
                "Behavioral ML strongly supports "
                "the main ML prediction."
            )


        elif average_confidence >= 0.70:

            behavioral_evidence = "MODERATE"

            behavioral_score = 10

            behavioral_reason = (
                "Behavioral ML moderately supports "
                "the main ML prediction."
            )


        else:

            behavioral_evidence = "WEAK"

            behavioral_score = 5

            behavioral_reason = (
                "Behavioral ML provides weak "
                "supporting evidence."
            )

    else:

        behavioral_evidence = (
            "DISAGREEMENT"
        )

        behavioral_score = 0

        behavioral_reason = (
            "Main ML and behavioral ML "
            "predicted different classes."
        )


    # --------------------------------------------------------
    # BEHAVIOR PROFILE
    # --------------------------------------------------------

    behavior_profile_result = (
        match_behavior_profile(

            df.iloc[i],

            behavior_profiles,

            main_prediction

        )
    )


    behavior_profile_score = float(
        behavior_profile_result.get(
            "score",
            0
        )
    )


    behavior_profile_level = str(
        behavior_profile_result.get(
            "interpretation",
            "PROFILE_NOT_FOUND"
        )
    )


    # --------------------------------------------------------
    # THREATFOX LOOKUP
    # --------------------------------------------------------
    #
    # The live flow's destination IP is checked
    # against the local ThreatFox IOC database.
    #
    # This is a real IOC lookup for the live flow.
    # --------------------------------------------------------

    threat_match = match_ioc(
        destination_ip
    )


    threatfox_match = False

    matched_ioc = ""

    ioc_type = ""

    threat_type = ""

    malware = ""

    ti_confidence = 0.0


    if (
        threat_match is not None
        and not threat_match.empty
    ):

        threatfox_match = True


        matched_ioc = str(
            threat_match.iloc[0].get(
                "IOC",
                ""
            )
        )


        ioc_type = str(
            threat_match.iloc[0].get(
                "IOC_Type",
                ""
            )
        )


        threat_type = str(
            threat_match.iloc[0].get(
                "Threat_Type",
                ""
            )
        )


        malware = str(
            threat_match.iloc[0].get(
                "Malware",
                ""
            )
        )


        try:

            ti_confidence = float(
                threat_match.iloc[0].get(
                    "Confidence",
                    0
                )
            )

        except:

            ti_confidence = 0.0


    # --------------------------------------------------------
    # RISK ASSESSMENT
    # --------------------------------------------------------

    risk_score = 0

    reasons = []


    # --------------------------------------------------------
    # MAIN ML RISK
    # --------------------------------------------------------

    if ml_attack_detected:

        risk_score += 40

        reasons.append(
            "ML model detected attack activity."
        )


        if main_confidence >= 0.90:

            risk_score += 10

            reasons.append(
                "ML attack confidence is very high."
            )


        elif main_confidence >= 0.70:

            risk_score += 5

            reasons.append(
                "ML attack confidence is high."
            )

    else:

        reasons.append(
            "ML model classified the traffic as BENIGN."
        )


    # --------------------------------------------------------
    # BEHAVIORAL RISK
    # --------------------------------------------------------

    if ml_attack_detected:

        risk_score += behavioral_score


        if behavioral_score > 0:

            reasons.append(
                behavioral_reason
            )


    # --------------------------------------------------------
    # BEHAVIOR PROFILE RISK
    # --------------------------------------------------------

    if ml_attack_detected:

        if behavior_profile_score >= 70:

            risk_score += 20

            reasons.append(
                "Strong similarity to the detected "
                "attack behavior profile."
            )


        elif behavior_profile_score >= 50:

            risk_score += 10

            reasons.append(
                "Moderate similarity to the detected "
                "attack behavior profile."
            )


        elif behavior_profile_score >= 30:

            risk_score += 5

            reasons.append(
                "Weak similarity to the detected "
                "attack behavior profile."
            )


    # --------------------------------------------------------
    # THREATFOX RISK
    # --------------------------------------------------------

    if threatfox_match:

        risk_score += 20

        reasons.append(
            "Destination IP matched a known "
            "ThreatFox indicator."
        )


        if ti_confidence >= 90:

            risk_score += 10

            reasons.append(
                "ThreatFox IOC confidence is very high."
            )


        elif ti_confidence >= 70:

            risk_score += 5

            reasons.append(
                "ThreatFox IOC confidence is high."
            )


    # --------------------------------------------------------
    # LIMIT SCORE
    # --------------------------------------------------------

    risk_score = min(
        risk_score,
        100
    )


    # --------------------------------------------------------
    # RISK LEVEL
    # --------------------------------------------------------

    if risk_score >= 80:

        risk_level = "CRITICAL"


    elif risk_score >= 60:

        risk_level = "HIGH"


    elif risk_score >= 30:

        risk_level = "MEDIUM"


    else:

        risk_level = "LOW"


    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    print(
        f"Flow {i + 1}"
    )

    print(
        f"Source              : "
        f"{source_ip}"
    )

    print(
        f"Destination         : "
        f"{destination_ip}"
    )

    print(
        f"Port                : "
        f"{destination_port}"
    )

    print(
        f"Main ML             : "
        f"{main_prediction}"
    )

    print(
        f"ML Confidence       : "
        f"{main_confidence * 100:.2f}%"
    )

    print(
        f"Behavior ML         : "
        f"{behavior_prediction}"
    )

    print(
        f"Behavior Confidence : "
        f"{behavior_conf * 100:.2f}%"
    )

    print(
        f"Model Agreement     : "
        f"{agreement}"
    )

    print(
        f"Behavioral Evidence : "
        f"{behavioral_evidence}"
    )

    print(
        f"Behavioral Score    : "
        f"+{behavioral_score}"
    )

    print(
        f"Behavior Profile    : "
        f"{behavior_profile_score:.2f}/100"
    )

    print(
        f"Profile Result      : "
        f"{behavior_profile_level}"
    )


    # --------------------------------------------------------
    # THREATFOX DISPLAY
    # --------------------------------------------------------

    if threatfox_match:

        print(
            "ThreatFox Match     : YES"
        )

        print(
            f"Matched IOC         : "
            f"{matched_ioc}"
        )

        print(
            f"IOC Type            : "
            f"{ioc_type}"
        )

        print(
            f"Threat Type         : "
            f"{threat_type}"
        )

        print(
            f"Malware             : "
            f"{malware}"
        )

        print(
            f"TI Confidence       : "
            f"{ti_confidence:.0f}%"
        )

    else:

        print(
            "ThreatFox Match     : NO"
        )


    # --------------------------------------------------------
    # RISK DISPLAY
    # --------------------------------------------------------

    print(
        f"Risk Score          : "
        f"{risk_score}/100"
    )

    print(
        f"Risk Level          : "
        f"{risk_level}"
    )


    print(
        "Reasons:"
    )


    for reason in reasons:

        print(
            f"  - {reason}"
        )


    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    results.append({

        "Timestamp":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "Flow":
            i + 1,

        "Source_IP":
            source_ip,

        "Destination_IP":
            destination_ip,

        "Destination_Port":
            destination_port,

        "ML_Prediction":
            main_prediction,

        "ML_Confidence":
            round(
                main_confidence * 100,
                2
            ),

        "ML_Attack_Detected":
            ml_attack_detected,

        "Behavior_Prediction":
            behavior_prediction,

        "Behavior_Confidence":
            round(
                behavior_conf * 100,
                2
            ),

        "Model_Agreement":
            agreement,

        "Behavioral_Evidence":
            behavioral_evidence,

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
            "YES"
            if threatfox_match
            else "NO",

        "Matched_IOC":
            matched_ioc,

        "IOC_Type":
            ioc_type,

        "Threat_Type":
            threat_type,

        "Malware":
            malware,

        "TI_Confidence":
            ti_confidence,

        "Risk_Score":
            risk_score,

        "Risk_Level":
            risk_level,

        "Risk_Reasons":
            " | ".join(
                reasons
            )
    })


    print(
        "-" * 55
    )


# ============================================================
# SAVE ALL LIVE RESULTS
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
    "LIVE DETECTION RESULTS SAVED"
)

print(
    "=" * 70
)

print(
    OUTPUT_PATH
)

print(
    f"\nTotal flows processed: "
    f"{len(results_df)}"
)


# ------------------------------------------------------------
# SUMMARY COUNTS
# ------------------------------------------------------------

if not results_df.empty:

    print(
        "\nRisk Summary:"
    )

    print(
        results_df[
            "Risk_Level"
        ].value_counts().to_string()
    )


    print(
        "\nThreatFox Matches:"
    )

    print(
        (
            results_df[
                "ThreatFox_Match"
            ] == "YES"
        ).sum()
    )


    print(
        "\nAttack Predictions:"
    )

    print(
        (
            results_df[
                "ML_Attack_Detected"
            ]
            == True
        ).sum()
    )


    print(
        "\nHigh/Critical Alerts:"
    )

    high_critical = (

        results_df[
            "Risk_Level"
        ].isin(
            [
                "HIGH",
                "CRITICAL"
            ]
        )

    ).sum()


    print(
        high_critical
    )


print(
    "\n" + "=" * 70
)

print(
    "LIVE PIPELINE COMPLETED"
)

print(
    "=" * 70
)