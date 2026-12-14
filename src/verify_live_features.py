import os
import joblib
import pandas as pd

from live_flow_adapter import adapt_cicflowmeter, add_behavioral_features


# Main project location
base = os.path.join(
    os.environ["USERPROFILE"],
    "OneDrive - galgotiasuniversity.edu.in",
    "Scans",
    "Desktop",
    "Threat_Intelligence_Cyber_Attack_System"
)

# Load trained model
model_path = os.path.join(
    base,
    "data",
    "models",
    "behavioral_random_forest.pkl"
)

model = joblib.load(model_path, mmap_mode="r")

# CICFlowMeter live output
cic_path = os.path.join(
    os.environ["USERPROFILE"],
    "Downloads",
    "CICFlowMeter-master",
    "CICFlowMeter-master",
    "kali_http_output",
    "kali_http_live.pcap_Flow.csv"
)

df = pd.read_csv(cic_path)

print("Original CICFlowMeter columns:", len(df.columns))

# Convert CICFlowMeter columns
df = adapt_cicflowmeter(df)

# Add our behavioral features
df = add_behavioral_features(df)

# Model features
model_features = list(model.feature_names_in_)

missing = [c for c in model_features if c not in df.columns]
extra = [c for c in df.columns if c not in model_features]

print("After adapter columns:", len(df.columns))
print("Model expects:", len(model_features))
print("Missing features:", len(missing))
print("Extra columns:", len(extra))

if missing:
    print("\nMISSING:")
    print(*missing, sep="\n")

if extra:
    print("\nEXTRA:")
    print(*extra, sep="\n")

if not missing:
    print("\nSUCCESS: All 87 model features are available.")

    X = df[model_features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], 0).fillna(0)

    print("Final ML input shape:", X.shape)
    print("READY FOR LIVE ML PREDICTION")
else:
    print("\nNOT READY: Some model features are still missing.")