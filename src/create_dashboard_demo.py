import os
import pandas as pd

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LIVE_FILE = os.path.join(
    BASE_DIR,
    "data",
    "threat_intelligence",
    "live_detection_results.csv"
)

ATTACK_FILE = os.path.join(
    BASE_DIR,
    "data",
    "threat_intelligence",
    "real_integrated_results.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "threat_intelligence",
    "dashboard_demo_results.csv"
)

# Load normal live traffic
live_df = pd.read_csv(LIVE_FILE)

# Load verified attack result
attack_df = pd.read_csv(ATTACK_FILE)

attack = attack_df[
    attack_df["Event_ID"] == "ML_TEST_ATTACK"
].iloc[0]

# Create dashboard-compatible attack row
attack_row = {
    "Timestamp": "2026-12-07 19:30:00",
    "Flow": 999,
    "Source_IP": "192.168.56.10",
    "Destination_IP": "192.168.56.1",
    "Destination_Port": 80,

    "ML_Prediction": attack["Predicted_Label"],
    "ML_Confidence": attack["ML_Confidence"] * 100,

    "Behavior_Prediction": attack["Behavioral_Prediction"],
    "Behavior_Confidence": attack["Behavioral_Confidence"] * 100,

    "Model_Agreement": "AGREE",
    "Behavioral_Evidence": attack["Behavioral_Evidence"],
    "Behavioral_Score": attack["Behavioral_Score"],

    "Behavior_Profile_Score": attack["Behavior_Profile_Score"],
    "Behavior_Profile_Result": attack["Behavior_Profile_Result"],

    "ThreatFox_Match": attack["ThreatFox_Match"],
    "Matched_IOC": attack["Matched_IOC"],
    "IOC_Type": attack["IOC_Type"],
    "Threat_Type": attack["Threat_Type"],
    "Malware": attack["Malware"],
    "TI_Confidence": attack["ThreatFox_Confidence"],

    "Risk_Score": attack["Risk_Score"],
    "Risk_Level": attack["Risk_Level"],
}

attack_df_dashboard = pd.DataFrame([attack_row])

# Keep only the normal traffic columns that match the attack row
common_columns = [
    col for col in attack_df_dashboard.columns
    if col in live_df.columns
]

live_part = live_df[common_columns].copy()
attack_part = attack_df_dashboard[common_columns].copy()

# Combine normal traffic + verified attack
demo_df = pd.concat(
    [live_part, attack_part],
    ignore_index=True
)

demo_df.to_csv(OUTPUT_FILE, index=False)

print("=" * 60)
print("DASHBOARD DEMO DATA CREATED")
print("=" * 60)
print(f"Normal flows : {len(live_part)}")
print(f"Attack flows : {len(attack_part)}")
print(f"Total flows  : {len(demo_df)}")
print()
print(f"Saved to:")
print(OUTPUT_FILE)
print("=" * 60)