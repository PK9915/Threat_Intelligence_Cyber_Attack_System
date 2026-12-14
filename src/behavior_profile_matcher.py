import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# ATTACK BEHAVIOR PROFILE MATCHER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR
    / "data"
    / "model_ready"
    / "model_dataset.csv"
)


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
# Create behavior profiles
# ------------------------------------------------------------

def create_behavior_profiles(dataset):
    """
    Create statistical behavioral profiles for each class.
    """

    dataset = dataset.copy()

    dataset[BEHAVIORAL_FEATURES] = (
        dataset[BEHAVIORAL_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    profiles = {}

    for label in sorted(dataset["Label"].unique()):

        class_data = dataset[
            dataset["Label"] == label
        ]

        profiles[label] = {
            "mean": class_data[
                BEHAVIORAL_FEATURES
            ].mean(),

            "std": class_data[
                BEHAVIORAL_FEATURES
            ].std()
        }

    return profiles


# ------------------------------------------------------------
# Calculate behavioral distance
# ------------------------------------------------------------

def calculate_profile_distance(
    row,
    profile_mean,
    profile_std
):
    """
    Calculate normalized behavioral distance
    between a flow and one behavior profile.
    """

    distances = []

    for feature in BEHAVIORAL_FEATURES:

        value = float(row[feature])
        mean = float(profile_mean[feature])
        std = float(profile_std[feature])

        if not np.isfinite(value):
            value = 0.0

        if not np.isfinite(mean):
            mean = 0.0

        if std <= 0 or not np.isfinite(std):
            std = 1.0

        distance = abs(
            (value - mean) / std
        )

        # Prevent one extreme feature from
        # dominating the complete score.
        distance = min(distance, 10.0)

        distances.append(distance)

    return float(np.mean(distances))


# ------------------------------------------------------------
# Convert distance to similarity
# ------------------------------------------------------------

def distance_to_score(distance):
    """
    Convert normalized distance into a 0-100
    behavioral similarity score.
    """

    score = 100 / (1 + distance)

    return round(
        max(0, min(100, score)),
        2
    )


# ------------------------------------------------------------
# Match flow against selected attack profile
# ------------------------------------------------------------

def match_behavior_profile(
    row,
    profiles,
    detected_class
):
    """
    Compare a detected attack flow only against
    the behavioral profile of the detected class.

    Returns:
        score
        distance
        interpretation
    """

    if detected_class == "BENIGN":

        return {
            "profile_class": "BENIGN",
            "distance": None,
            "score": 0.0,
            "interpretation": "NO_ATTACK_PROFILE"
        }

    if detected_class not in profiles:

        return {
            "profile_class": detected_class,
            "distance": None,
            "score": 0.0,
            "interpretation": "PROFILE_NOT_FOUND"
        }

    profile = profiles[detected_class]

    distance = calculate_profile_distance(
        row,
        profile["mean"],
        profile["std"]
    )

    score = distance_to_score(distance)

    # --------------------------------------------------------
    # Behavioral interpretation
    # --------------------------------------------------------

    if score >= 70:

        interpretation = "STRONG_PROFILE_MATCH"

    elif score >= 50:

        interpretation = "MODERATE_PROFILE_MATCH"

    elif score >= 30:

        interpretation = "WEAK_PROFILE_MATCH"

    else:

        interpretation = "LOW_PROFILE_MATCH"

    return {
        "profile_class": detected_class,
        "distance": round(distance, 4),
        "score": score,
        "interpretation": interpretation
    }


# ------------------------------------------------------------
# Find closest profile
# ------------------------------------------------------------

def find_closest_profile(
    row,
    profiles
):
    """
    Diagnostic function.

    Finds the closest profile among all classes.
    This is NOT used as the primary attack classifier.
    """

    results = []

    for label in profiles:

        distance = calculate_profile_distance(
            row,
            profiles[label]["mean"],
            profiles[label]["std"]
        )

        score = distance_to_score(distance)

        results.append({
            "class": label,
            "distance": distance,
            "score": score
        })

    results.sort(
        key=lambda x: x["distance"]
    )

    return results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("ATTACK BEHAVIOR PROFILE MATCHER")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataset = pd.read_csv(DATASET_PATH)

    print(f"\nDataset rows: {len(dataset)}")

    # --------------------------------------------------------
    # Create profiles
    # --------------------------------------------------------

    profiles = create_behavior_profiles(
        dataset
    )

    print(
        f"Behavior profiles created: "
        f"{len(profiles)}"
    )

    # --------------------------------------------------------
    # Select one attack sample
    # --------------------------------------------------------

    attack_data = dataset[
        dataset["Label"].astype(str).str.upper()
        != "BENIGN"
    ]

    attack_row = attack_data.iloc[0]

    detected_class = attack_row["Label"]

    # --------------------------------------------------------
    # Match detected attack against
    # its own behavioral profile
    # --------------------------------------------------------

    result = match_behavior_profile(
        attack_row,
        profiles,
        detected_class
    )

    print("\n" + "-" * 70)
    print("DETECTED ATTACK BEHAVIOR PROFILE")
    print("-" * 70)

    print(
        f"Actual Class              : "
        f"{attack_row['Label']}"
    )

    print(
        f"Profile Compared          : "
        f"{result['profile_class']}"
    )

    print(
        f"Behavior Distance         : "
        f"{result['distance']}"
    )

    print(
        f"Behavior Similarity       : "
        f"{result['score']:.2f}/100"
    )

    print(
        f"Profile Interpretation    : "
        f"{result['interpretation']}"
    )

    # --------------------------------------------------------
    # Diagnostic closest profiles
    # --------------------------------------------------------

    closest = find_closest_profile(
        attack_row,
        profiles
    )

    print("\nClosest profiles for diagnosis:")

    for item in closest[:5]:

        print(
            f"{item['class']:<30}"
            f" Score: {item['score']:.2f}"
            f"  Distance: {item['distance']:.2f}"
        )

    print("\n" + "=" * 70)
    print("BEHAVIOR PROFILE ANALYSIS COMPLETE")
    print("=" * 70)