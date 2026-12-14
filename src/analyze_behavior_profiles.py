import pandas as pd
import os

print("=" * 70)
print("ATTACK BEHAVIOR PROFILE ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Locate dataset
# --------------------------------------------------

dataset_path = "data/model_ready/model_dataset.csv"

if not os.path.exists(dataset_path):
    print("Dataset not found!")
    print(dataset_path)
    exit()

print("\nLoading dataset...")
df = pd.read_csv(dataset_path)

print("Dataset loaded successfully.")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# --------------------------------------------------
# 2. Define behavioral features
# --------------------------------------------------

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

# Keep only features that actually exist
available_features = [
    feature for feature in behavioral_features
    if feature in df.columns
]

print("\nBehavioral features found:", len(available_features))

for feature in available_features:
    print("-", feature)

# --------------------------------------------------
# 3. Check label
# --------------------------------------------------

if "Label" not in df.columns:
    print("\nLabel column not found!")
    exit()

# --------------------------------------------------
# 4. Calculate attack-wise behavioral statistics
# --------------------------------------------------

print("\nGenerating attack behavior profiles...")

profile = df.groupby("Label")[available_features].mean()

profile = profile.reset_index()

# --------------------------------------------------
# 5. Save complete behavioral profile
# --------------------------------------------------

output_dir = "05_Experiments_Results"

os.makedirs(output_dir, exist_ok=True)

profile_path = os.path.join(
    output_dir,
    "attack_behavior_profiles.csv"
)

profile.to_csv(profile_path, index=False)

print("\nSaved:")
print(profile_path)

# --------------------------------------------------
# 6. Calculate median profiles
# --------------------------------------------------

median_profile = df.groupby("Label")[available_features].median()

median_profile = median_profile.reset_index()

median_path = os.path.join(
    output_dir,
    "attack_behavior_median_profiles.csv"
)

median_profile.to_csv(median_path, index=False)

print("Saved:")
print(median_path)

# --------------------------------------------------
# 7. Calculate standard deviation
# --------------------------------------------------

std_profile = df.groupby("Label")[available_features].std()

std_profile = std_profile.reset_index()

std_path = os.path.join(
    output_dir,
    "attack_behavior_std_profiles.csv"
)

std_profile.to_csv(std_path, index=False)

print("Saved:")
print(std_path)

# --------------------------------------------------
# 8. Create readable text report
# --------------------------------------------------

report_path = os.path.join(
    output_dir,
    "attack_behavior_profiles.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("ATTACK BEHAVIOR PROFILES\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        "The following profiles represent the average behavioral "
        "characteristics of each traffic class.\n\n"
    )

    for _, row in profile.iterrows():

        attack = row["Label"]

        file.write("\n")
        file.write("-" * 70 + "\n")
        file.write(f"ATTACK / CLASS: {attack}\n")
        file.write("-" * 70 + "\n")

        for feature in available_features:

            value = row[feature]

            file.write(
                f"{feature}: {value:.6f}\n"
            )

print("Saved:")
print(report_path)

# --------------------------------------------------
# 9. Display profiles
# --------------------------------------------------

print("\n")
print("=" * 70)
print("ATTACK BEHAVIOR PROFILES")
print("=" * 70)

print(profile.to_string(index=False))

print("\n")
print("=" * 70)
print("BEHAVIOR PROFILE ANALYSIS COMPLETED")
print("=" * 70)