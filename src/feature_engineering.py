from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROCESSED_DIR = Path("data/processed")
FEATURE_DIR = Path("data/features")

FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_divide(a, b):
    """
    Safely divide two columns.
    Prevents division-by-zero errors.
    """
    return np.where(
        (b != 0) & (~pd.isna(b)),
        a / b,
        0
    )


def add_behavioral_features(df):
    """
    Create behavioral features from network-flow features.
    """

    # --------------------------------------------------------
    # Forward / Backward packet ratio
    # --------------------------------------------------------

    if "Total Fwd Packets" in df.columns and \
       "Total Backward Packets" in df.columns:

        df["Fwd_Bwd_Packet_Ratio"] = safe_divide(
            df["Total Fwd Packets"],
            df["Total Backward Packets"]
        )

    # --------------------------------------------------------
    # Forward / Backward byte ratio
    # --------------------------------------------------------

    if "Total Length of Fwd Packets" in df.columns and \
       "Total Length of Bwd Packets" in df.columns:

        df["Fwd_Bwd_Byte_Ratio"] = safe_divide(
            df["Total Length of Fwd Packets"],
            df["Total Length of Bwd Packets"]
        )

    # --------------------------------------------------------
    # Packet size ratio
    # --------------------------------------------------------

    if "Total Length of Fwd Packets" in df.columns and \
       "Total Length of Bwd Packets" in df.columns and \
       "Total Fwd Packets" in df.columns and \
       "Total Backward Packets" in df.columns:

        fwd_avg = safe_divide(
            df["Total Length of Fwd Packets"],
            df["Total Fwd Packets"]
        )

        bwd_avg = safe_divide(
            df["Total Length of Bwd Packets"],
            df["Total Backward Packets"]
        )

        df["Packet_Size_Ratio"] = safe_divide(
            fwd_avg,
            bwd_avg
        )

    # --------------------------------------------------------
    # Packet rate imbalance
    # --------------------------------------------------------

    if "Fwd Packets/s" in df.columns and \
       "Bwd Packets/s" in df.columns:

        df["Packet_Rate_Imbalance"] = (
            df["Fwd Packets/s"] -
            df["Bwd Packets/s"]
        )

    # --------------------------------------------------------
    # Byte rate imbalance
    # --------------------------------------------------------

    if "Flow Bytes/s" in df.columns and \
       "Total Length of Fwd Packets" in df.columns and \
       "Total Length of Bwd Packets" in df.columns:

        total_bytes = (
            df["Total Length of Fwd Packets"] +
            df["Total Length of Bwd Packets"]
        )

        df["Byte_Rate_Imbalance"] = safe_divide(
            df["Total Length of Fwd Packets"] -
            df["Total Length of Bwd Packets"],
            total_bytes
        )

    # --------------------------------------------------------
    # TCP flag activity
    # --------------------------------------------------------

    flag_columns = [
        "FIN Flag Count",
        "SYN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "ACK Flag Count",
        "URG Flag Count",
        "CWE Flag Count",
        "ECE Flag Count"
    ]

    available_flags = [
        col for col in flag_columns
        if col in df.columns
    ]

    if available_flags:
        df["TCP_Flag_Count"] = df[available_flags].sum(axis=1)

    # --------------------------------------------------------
    # Activity ratio
    # --------------------------------------------------------

    if "Active Mean" in df.columns and \
       "Idle Mean" in df.columns:

        df["Activity_Ratio"] = safe_divide(
            df["Active Mean"],
            df["Idle Mean"]
        )

    # --------------------------------------------------------
    # Flow packet intensity
    # --------------------------------------------------------

    if "Total Fwd Packets" in df.columns and \
       "Total Backward Packets" in df.columns and \
       "Flow Duration" in df.columns:

        total_packets = (
            df["Total Fwd Packets"] +
            df["Total Backward Packets"]
        )

        df["Flow_Packet_Intensity"] = safe_divide(
            total_packets,
            df["Flow Duration"]
        )

    # --------------------------------------------------------
    # Flow byte intensity
    # --------------------------------------------------------

    if "Total Length of Fwd Packets" in df.columns and \
       "Total Length of Bwd Packets" in df.columns and \
       "Flow Duration" in df.columns:

        total_bytes = (
            df["Total Length of Fwd Packets"] +
            df["Total Length of Bwd Packets"]
        )

        df["Flow_Byte_Intensity"] = safe_divide(
            total_bytes,
            df["Flow Duration"]
        )

    return df


# ============================================================
# MAIN PROCESS
# ============================================================

print("=" * 70)
print("BEHAVIORAL FEATURE ENGINEERING")
print("=" * 70)

files = list(PROCESSED_DIR.glob("*.csv"))

print(f"\nProcessed CSV files found: {len(files)}")

for file in files:

    print("\n" + "-" * 70)
    print("Processing:", file.name)
    print("-" * 70)

    try:

        df = pd.read_csv(file)

        print("Original rows:", len(df))
        print("Original columns:", len(df.columns))

        # Create behavioral features
        df = add_behavioral_features(df)

        print("New columns created:")

        behavioral_columns = [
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

        for column in behavioral_columns:
            if column in df.columns:
                print("  +", column)

        # ----------------------------------------------------
        # Replace invalid numeric values
        # ----------------------------------------------------

        numeric_columns = df.select_dtypes(
            include=[np.number]
        ).columns

        df[numeric_columns] = df[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan
        )

        df[numeric_columns] = df[numeric_columns].fillna(0)

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        output_file = FEATURE_DIR / file.name

        df.to_csv(
            output_file,
            index=False
        )

        print("\nFinal rows:", len(df))
        print("Final columns:", len(df.columns))
        print("Saved to:", output_file)

    except Exception as e:

        print("\nERROR:")
        print(e)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("BEHAVIORAL FEATURE ENGINEERING COMPLETED")
print("=" * 70)

print("\nFeature files saved in:")
print(FEATURE_DIR.resolve())