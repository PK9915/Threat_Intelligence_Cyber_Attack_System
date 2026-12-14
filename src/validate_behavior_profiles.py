import pandas as pd
import numpy as np
from pathlib import Path

# ==============================
# CONFIGURATION
# ==============================

DATASET_PATH = Path("data/model_ready/model_dataset.csv")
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

# ==============================
# LOAD DATASET
# ==============================

print("=" * 70)
print("BEHAVIOR PROFILE VALIDATION")
print("=" * 70)

df = pd.read_csv(DATASET_PATH)

print(f"\nDataset rows: {len(df)}")
print(f"Dataset columns: {len(df.columns)}")

# Keep only required columns
required_columns = ["Label"] + BEHAVIORAL_FEATURES

missing = [c for c in required_columns if c not in df.columns]

if missing:
    print("\nERROR: Missing columns:")
    for column in missing:
        print(f"  - {column}")
    raise SystemExit

df = df[required_columns].copy()

# Clean data
df[BEHAVIORAL_FEATURES] = (
    df[BEHAVIORAL_FEATURES]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

# ==============================
# CREATE BEHAVIOR PROFILES
# ==============================

print("\nCreating behavior profiles...")

profiles = {}

for label in sorted(df["Label"].unique()):

    class_data = df[df["Label"] == label][BEHAVIORAL_FEATURES]

    profiles[label] = {
        "mean": class_data.mean(),
        "std": class_data.std().replace(0, 1)
    }

print(f"Profiles created: {len(profiles)}")

# ==============================
# PROFILE MATCHING FUNCTION
# ==============================

def calculate_profile_distance(row, profile):

    distance_values = []

    for feature in BEHAVIORAL_FEATURES:

        value = row[feature]

        mean = profile["mean"][feature]
        std = profile["std"][feature]

        z = abs((value - mean) / std)

        distance_values.append(z)

    return np.mean(distance_values)


def calculate_profile_score(distance):

    return 100 / (1 + distance)


# ==============================
# VALIDATE EACH CLASS
# ==============================

results = []

print("\nTesting behavior profiles...\n")

for label in sorted(df["Label"].unique()):

    class_data = df[df["Label"] == label]

    # Use up to 100 samples from each class
    sample_count = min(100, len(class_data))

    samples = class_data.sample(
        n=sample_count,
        random_state=42
    )

    correct = 0

    scores = []
    margins = []

    for _, row in samples.iterrows():

        profile_distances = {}

        for profile_label, profile in profiles.items():

            distance = calculate_profile_distance(
                row,
                profile
            )

            profile_distances[profile_label] = distance

        # Smallest distance = closest profile
        sorted_profiles = sorted(
            profile_distances.items(),
            key=lambda x: x[1]
        )

        predicted_profile = sorted_profiles[0][0]

        best_distance = sorted_profiles[0][1]

        best_score = calculate_profile_score(
            best_distance
        )

        # Difference between first and second profile
        if len(sorted_profiles) > 1:

            second_distance = sorted_profiles[1][1]

            margin = second_distance - best_distance

        else:

            margin = 0

        if predicted_profile == label:
            correct += 1

        scores.append(best_score)
        margins.append(margin)

    accuracy = correct / sample_count

    results.append({
        "Actual_Class": label,
        "Samples_Tested": sample_count,
        "Correct_Profile_Matches": correct,
        "Profile_Accuracy": accuracy,
        "Average_Best_Profile_Score": np.mean(scores),
        "Average_Profile_Margin": np.mean(margins)
    })

    print(f"{label}")
    print(f"  Samples tested : {sample_count}")
    print(f"  Correct        : {correct}")
    print(f"  Accuracy       : {accuracy * 100:.2f}%")
    print(f"  Avg score      : {np.mean(scores):.2f}")
    print(f"  Avg margin     : {np.mean(margins):.3f}")
    print()

# ==============================
# OVERALL RESULTS
# ==============================

results_df = pd.DataFrame(results)

overall_accuracy = (
    results_df["Correct_Profile_Matches"].sum()
    / results_df["Samples_Tested"].sum()
)

macro_accuracy = results_df["Profile_Accuracy"].mean()

print("=" * 70)
print("FINAL BEHAVIOR PROFILE VALIDATION")
print("=" * 70)

print(
    f"\nOverall Profile Accuracy : "
    f"{overall_accuracy * 100:.2f}%"
)

print(
    f"Macro Class Accuracy     : "
    f"{macro_accuracy * 100:.2f}%"
)

print("\nClass-wise results:")

print(
    results_df[
        [
            "Actual_Class",
            "Samples_Tested",
            "Correct_Profile_Matches",
            "Profile_Accuracy",
            "Average_Best_Profile_Score",
            "Average_Profile_Margin"
        ]
    ].to_string(index=False)
)

# ==============================
# SAVE RESULTS
# ==============================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    RESULTS_DIR /
    "behavior_profile_validation.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print("\nResults saved to:")
print(output_file)

print("\nValidation completed.")