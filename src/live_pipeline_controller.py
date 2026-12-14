import os
import subprocess
import sys
import glob


# ============================================================
# PROJECT PATHS
# ============================================================

BASE = os.path.join(
    os.environ["USERPROFILE"],
    "OneDrive - galgotiasuniversity.edu.in",
    "Scans",
    "Desktop",
    "Threat_Intelligence_Cyber_Attack_System"
)

CICFLOWMETER_DIR = os.path.join(
    os.environ["USERPROFILE"],
    "Downloads",
    "CICFlowMeter-master",
    "CICFlowMeter-master"
)

if len(sys.argv) < 2:
    print("ERROR: PCAP file path was not provided.")
    print("Usage: python src\\live_pipeline_controller.py <pcap_file>")
    sys.exit(1)

INPUT_PCAP = sys.argv[1]

if not os.path.exists(INPUT_PCAP):
    print("ERROR: PCAP file not found:")
    print(INPUT_PCAP)
    sys.exit(1)

OUTPUT_DIR = os.path.join(
    CICFLOWMETER_DIR,
    "automatic_flow_output"
)

LIVE_ML_SCRIPT = os.path.join(
    BASE,
    "src",
    "live_ml_prediction.py"
)


# ============================================================
# CHECK FILES
# ============================================================

print("\n==============================================")
print(" THREAT INTELLIGENCE LIVE PIPELINE")
print("==============================================\n")

if not os.path.exists(INPUT_PCAP):
    print("ERROR: Input PCAP not found:")
    print(INPUT_PCAP)
    sys.exit(1)

if not os.path.exists(LIVE_ML_SCRIPT):
    print("ERROR: ML prediction script not found:")
    print(LIVE_ML_SCRIPT)
    sys.exit(1)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# STEP 1: RUN CICFLOWMETER
# ============================================================

print("[1/2] Running CICFlowMeter...")
print()

env = os.environ.copy()

# Required for jNetPcap / Npcap
env["Path"] = (
    r"C:\Windows\System32\Npcap;"
    + env.get("Path", "")
)

pcap_argument = INPUT_PCAP + ";" + OUTPUT_DIR

command = [
    os.path.join(CICFLOWMETER_DIR, "gradlew.bat"),
    "exeCMD",
    "-Ppcap=" + pcap_argument
]

result = subprocess.run(
    command,
    cwd=CICFLOWMETER_DIR,
    env=env
)

if result.returncode != 0:
    print("\nERROR: CICFlowMeter failed.")
    sys.exit(1)

print("\nCICFlowMeter completed successfully.")


# ============================================================
# STEP 2: FIND GENERATED FLOW CSV
# ============================================================

flow_files = glob.glob(
    os.path.join(OUTPUT_DIR, "*_Flow.csv")
)

if not flow_files:
    print("\nERROR: No Flow CSV generated.")
    sys.exit(1)

flow_file = max(
    flow_files,
    key=os.path.getmtime
)

print("\nGenerated Flow CSV:")
print(flow_file)


# ============================================================
# STEP 3: RUN ML DETECTION
# ============================================================

print("\n[2/2] Running ML + Behavioral Detection...")
print()

# live_ml_prediction.py currently expects
# the Kali HTTP flow CSV. We will update it
# after confirming this controller works.

result = subprocess.run(
    [
        sys.executable,
        LIVE_ML_SCRIPT,
        flow_file
    ],
    cwd=os.path.join(BASE, "src")
)

if result.returncode != 0:
    print("\nERROR: ML detection failed.")
    sys.exit(1)


# ============================================================
# COMPLETE
# ============================================================

print("\n==============================================")
print(" LIVE PIPELINE COMPLETED")
print("==============================================")
print("\nPCAP:")
print(INPUT_PCAP)

print("\nFlow CSV:")
print(flow_file)

print("\nML Detection: COMPLETED")
print("Behavioral Analysis: COMPLETED")
print("==============================================\n")