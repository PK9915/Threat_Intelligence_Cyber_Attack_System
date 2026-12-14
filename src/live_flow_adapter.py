import pandas as pd


def adapt_cicflowmeter(df):
    """
    Convert CICFlowMeter column names to the names
    expected by the trained ML model.
    """

    column_mapping = {
        "Dst Port": "Destination Port",
        "Total Fwd Packet": "Total Fwd Packets",
        "Total Bwd packets": "Total Backward Packets",
        "Total Length of Fwd Packet": "Total Length of Fwd Packets",
        "Total Length of Bwd Packet": "Total Length of Bwd Packets",
        "Packet Length Min": "Min Packet Length",
        "Packet Length Max": "Max Packet Length",
        "CWR Flag Count": "CWE Flag Count",
        "Fwd Segment Size Avg": "Avg Fwd Segment Size",
        "Bwd Segment Size Avg": "Avg Bwd Segment Size",
        "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
        "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
        "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
        "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
        "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
        "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
        "FWD Init Win Bytes": "Init_Win_bytes_forward",
        "Bwd Init Win Bytes": "Init_Win_bytes_backward",
        "Fwd Act Data Pkts": "act_data_pkt_fwd",
        "Fwd Seg Size Min": "min_seg_size_forward",
    }

    df = df.rename(columns=column_mapping)

    # CICFlowMeter provides Fwd Header Length only once.
    # The trained model expects the duplicate .1 feature.
    if "Fwd Header Length.1" not in df.columns:
        df["Fwd Header Length.1"] = df["Fwd Header Length"]

    return df
def add_behavioral_features(df):
    """Calculate behavioral features exactly as used during model training."""

    eps = 1e-9

    # --------------------------------------------------------
    # Forward / Backward packet ratio
    # --------------------------------------------------------

    df["Fwd_Bwd_Packet_Ratio"] = (
        df["Total Fwd Packets"] /
        (df["Total Backward Packets"] + eps)
    )

    # --------------------------------------------------------
    # Forward / Backward byte ratio
    # --------------------------------------------------------

    df["Fwd_Bwd_Byte_Ratio"] = (
        df["Total Length of Fwd Packets"] /
        (df["Total Length of Bwd Packets"] + eps)
    )

    # --------------------------------------------------------
    # Packet size ratio
    # Same calculation used during training
    # --------------------------------------------------------

    fwd_avg = (
        df["Total Length of Fwd Packets"] /
        (df["Total Fwd Packets"] + eps)
    )

    bwd_avg = (
        df["Total Length of Bwd Packets"] /
        (df["Total Backward Packets"] + eps)
    )

    df["Packet_Size_Ratio"] = (
        fwd_avg /
        (bwd_avg + eps)
    )

    # --------------------------------------------------------
    # Packet rate imbalance
    # Same calculation used during training
    # --------------------------------------------------------

    df["Packet_Rate_Imbalance"] = (
        df["Fwd Packets/s"] -
        df["Bwd Packets/s"]
    )

    # --------------------------------------------------------
    # Byte rate imbalance
    # Same calculation used during training
    # --------------------------------------------------------

    total_bytes = (
        df["Total Length of Fwd Packets"] +
        df["Total Length of Bwd Packets"]
    )

    df["Byte_Rate_Imbalance"] = (
        (
            df["Total Length of Fwd Packets"] -
            df["Total Length of Bwd Packets"]
        ) /
        (total_bytes + eps)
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

    df["TCP_Flag_Count"] = df[flag_columns].sum(axis=1)

    # --------------------------------------------------------
    # Activity ratio
    # Same calculation used during training
    # --------------------------------------------------------

    df["Activity_Ratio"] = (
        df["Active Mean"] /
        (df["Idle Mean"] + eps)
    )

    # --------------------------------------------------------
    # Flow packet intensity
    # --------------------------------------------------------

    total_packets = (
        df["Total Fwd Packets"] +
        df["Total Backward Packets"]
    )

    df["Flow_Packet_Intensity"] = (
        total_packets /
        (df["Flow Duration"] + eps)
    )

    # --------------------------------------------------------
    # Flow byte intensity
    # --------------------------------------------------------

    df["Flow_Byte_Intensity"] = (
        total_bytes /
        (df["Flow Duration"] + eps)
    )

    return df
    """Calculate behavioral features exactly as used during model training."""

    eps = 1e-9

    # --------------------------------------------------------
    # Forward / Backward packet ratio
    # --------------------------------------------------------

    df["Fwd_Bwd_Packet_Ratio"] = (
        df["Total Fwd Packets"] /
        (df["Total Backward Packets"] + eps)
    )

    # --------------------------------------------------------
    # Forward / Backward byte ratio
    # --------------------------------------------------------

    df["Fwd_Bwd_Byte_Ratio"] = (
        df["Total Length of Fwd Packets"] /
        (df["Total Length of Bwd Packets"] + eps)
    )

    # --------------------------------------------------------
    # Packet size ratio
    # Same calculation used during training
    # --------------------------------------------------------

    fwd_avg = (
        df["Total Length of Fwd Packets"] /
        (df["Total Fwd Packets"] + eps)
    )

    bwd_avg = (
        df["Total Length of Bwd Packets"] /
        (df["Total Backward Packets"] + eps)
    )

    df["Packet_Size_Ratio"] = (
        fwd_avg /
        (bwd_avg + eps)
    )

    # --------------------------------------------------------
    # Packet rate imbalance
    # Same calculation used during training
    # --------------------------------------------------------

    df["Packet_Rate_Imbalance"] = (
        df["Fwd Packets/s"] -
        df["Bwd Packets/s"]
    )

    # --------------------------------------------------------
    # Byte rate imbalance
    # Same calculation used during training
    # --------------------------------------------------------

    total_bytes = (
        df["Total Length of Fwd Packets"] +
        df["Total Length of Bwd Packets"]
    )

    df["Byte_Rate_Imbalance"] = (
        (
            df["Total Length of Fwd Packets"] -
            df["Total Length of Bwd Packets"]
        ) /
        (total_bytes + eps)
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

    df["TCP_Flag_Count"] = df[flag_columns].sum(axis=1)

    # --------------------------------------------------------
    # Activity ratio
    # Same calculation used during training
    # --------------------------------------------------------

    df["Activity_Ratio"] = (
        df["Active Mean"] /
        (df["Idle Mean"] + eps)
    )

    # --------------------------------------------------------
    # Flow packet intensity
    # --------------------------------------------------------

    total_packets = (
        df["Total Fwd Packets"] +
        df["Total Backward Packets"]
    )

    df["Flow_Packet_Intensity"] = (
        total_packets /
        (df["Flow Duration"] + eps)
    )

    # --------------------------------------------------------
    # Flow byte intensity
    # --------------------------------------------------------

    df["Flow_Byte_Intensity"] = (
        total_bytes /
        (df["Flow Duration"] + eps)
    )

    return df
    """Calculate the 9 behavioral features used by the model."""

    # Avoid division by zero
    eps = 1e-9

    df["Fwd_Bwd_Packet_Ratio"] = (
        df["Total Fwd Packets"] /
        (df["Total Backward Packets"] + eps)
    )

    df["Fwd_Bwd_Byte_Ratio"] = (
        df["Total Length of Fwd Packets"] /
        (df["Total Length of Bwd Packets"] + eps)
    )

    df["Packet_Size_Ratio"] = (
        df["Fwd Packet Length Mean"] /
        (df["Bwd Packet Length Mean"] + eps)
    )

    df["Packet_Rate_Imbalance"] = (
        abs(df["Fwd Packets/s"] - df["Bwd Packets/s"]) /
        (df["Fwd Packets/s"] + df["Bwd Packets/s"] + eps)
    )

    df["Byte_Rate_Imbalance"] = (
        abs(
            df["Total Length of Fwd Packets"] -
            df["Total Length of Bwd Packets"]
        ) /
        (
            df["Total Length of Fwd Packets"] +
            df["Total Length of Bwd Packets"] +
            eps
        )
    )

    df["TCP_Flag_Count"] = (
        df["FIN Flag Count"] +
        df["SYN Flag Count"] +
        df["RST Flag Count"] +
        df["PSH Flag Count"] +
        df["ACK Flag Count"] +
        df["URG Flag Count"] +
        df["CWE Flag Count"] +
        df["ECE Flag Count"]
    )

    df["Activity_Ratio"] = (
        df["Active Mean"] /
        (
            df["Active Mean"] +
            df["Idle Mean"] +
            eps
        )
    )

    df["Flow_Packet_Intensity"] = (
        df["Total Fwd Packets"] +
        df["Total Backward Packets"]
    ) / (df["Flow Duration"] + eps)

    df["Flow_Byte_Intensity"] = (
        df["Total Length of Fwd Packets"] +
        df["Total Length of Bwd Packets"]
    ) / (df["Flow Duration"] + eps)

    return df