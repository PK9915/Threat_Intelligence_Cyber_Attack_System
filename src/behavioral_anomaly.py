import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# BEHAVIORAL ANOMALY ANALYSIS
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


def calculate_behavioral_anomaly(row, benign_mean, benign_std):

    z_scores = []

    for feature in BEHAVIORAL_FEATURES:

        value = float(row[feature])
        mean = float(benign_mean[feature])
        std = float(benign_std[feature])

        # Avoid division by zero
        if std == 0 or np.isnan(std):
            z_score = 0.0
        else:
            z_score = abs((value - mean) / std)

        z_scores.append(z_score)

    z_scores = np.array(z_scores)

    # Number of behavioral features that are
    # at least 2 standard deviations away
    anomalous_features = int(
        np.sum(z_scores >= 2.0)
    )

    # Average standardized deviation
    average_deviation = float(
        np.mean(z_scores)
    )

    # Behavioral score from 0-100
    behavioral_score = min(
        average_deviation * 20,
        100
    )

    # Evidence threshold
    behavioral_evidence = (
        anomalous_features >= 2
        or behavioral_score >= 40
    )

    return (
        behavioral_score,
        anomalous_features,
        average_deviation,
        behavioral_evidence,
        z_scores
    )


# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

print("=" * 65)
print("BEHAVIORAL ANOMALY ANALYSIS")
print("=" * 65)

dataset = pd.read_csv(DATASET_PATH)

print(f"\nDataset rows: {len(dataset)}")


# ------------------------------------------------------------
# Calculate BENIGN behavioral baseline
# ------------------------------------------------------------

benign_data = dataset[
    dataset["Label"].astype(str).str.upper() == "BENIGN"
].copy()

print(f"BENIGN rows: {len(benign_data)}")


benign_mean = benign_data[
    BEHAVIORAL_FEATURES
].mean()

benign_std = benign_data[
    BEHAVIORAL_FEATURES
].std()


# ------------------------------------------------------------
# Test one BENIGN row
# ------------------------------------------------------------

benign_row = benign_data.iloc[0]


(
    benign_score,
    benign_anomalous_features,
    benign_average_deviation,
    benign_evidence,
    benign_z_scores
) = calculate_behavioral_anomaly(
    benign_row,
    benign_mean,
    benign_std
)


# ------------------------------------------------------------
# Test one ATTACK row
# ------------------------------------------------------------

attack_data = dataset[
    dataset["Label"].astype(str).str.upper() != "BENIGN"
].copy()

attack_row = attack_data.iloc[0]


(
    attack_score,
    attack_anomalous_features,
    attack_average_deviation,
    attack_evidence,
    attack_z_scores
) = calculate_behavioral_anomaly(
    attack_row,
    benign_mean,
    benign_std
)


# ------------------------------------------------------------
# Display BENIGN result
# ------------------------------------------------------------

print("\n" + "-" * 65)
print("BENIGN TEST")
print("-" * 65)

print(f"Actual Label              : {benign_row['Label']}")
print(f"Behavioral Score          : {benign_score:.2f}/100")
print(f"Anomalous Features        : {benign_anomalous_features}/9")
print(f"Average Deviation         : {benign_average_deviation:.2f}")
print(f"Behavioral Evidence       : {benign_evidence}")


# ------------------------------------------------------------
# Display ATTACK result
# ------------------------------------------------------------

print("\n" + "-" * 65)
print("ATTACK TEST")
print("-" * 65)

print(f"Actual Label              : {attack_row['Label']}")
print(f"Behavioral Score          : {attack_score:.2f}/100")
print(f"Anomalous Features        : {attack_anomalous_features}/9")
print(f"Average Deviation         : {attack_average_deviation:.2f}")
print(f"Behavioral Evidence       : {attack_evidence}")


# ------------------------------------------------------------
# Display feature-level deviations
# ------------------------------------------------------------

print("\n" + "-" * 65)
print("ATTACK FEATURE DEVIATIONS")
print("-" * 65)

for feature, z_score in zip(
    BEHAVIORAL_FEATURES,
    attack_z_scores
):

    print(
        f"{feature:<28} "
        f"deviation = {z_score:.2f}"
    )


print("\n" + "=" * 65)
print("BEHAVIORAL ANALYSIS COMPLETE")
print("=" * 65)