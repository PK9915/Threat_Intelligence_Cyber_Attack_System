from pathlib import Path
import pandas as pd

# Paths
FEATURES_DIR = Path("data/features")

print("=" * 70)
print("BEHAVIORAL FEATURE VALIDATION")
print("=" * 70)

files = list(FEATURES_DIR.glob("*.csv"))

print(f"\nFeature files found: {len(files)}")

for file in files:

    print("\n" + "-" * 70)
    print("File:", file.name)
    print("-" * 70)

    # Read only a sample for quick validation
    df = pd.read_csv(file, nrows=10000)

    print("Rows checked:", len(df))
    print("Columns:", len(df.columns))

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

    print("\nBehavioral Feature Statistics:")

    for feature in behavioral_features:

        if feature in df.columns:

            values = pd.to_numeric(
                df[feature],
                errors="coerce"
            )

            print(
                f"{feature:25} "
                f"Missing={values.isna().sum():5} | "
                f"Min={values.min():.4f} | "
                f"Max={values.max():.4f} | "
                f"Mean={values.mean():.4f}"
            )

        else:
            print(f"{feature:25} NOT FOUND")

print("\n" + "=" * 70)
print("VALIDATION COMPLETED")
print("=" * 70)