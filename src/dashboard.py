import os
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Cyber Attack Detection",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "threat_intelligence",
    "dashboard_demo_results.csv"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

if not os.path.exists(RESULT_FILE):
    st.error("Live detection result file not found.")
    st.stop()

df = pd.read_csv(RESULT_FILE)

if df.empty:
    st.warning("No network traffic has been analyzed yet.")
    st.stop()

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🛡️ Cyber Attack Detection Dashboard")

st.write(
    "This system analyzes network traffic, detects possible attacks, "
    "checks attacker behavior, uses Threat Intelligence, and calculates risk."
)

st.divider()

# --------------------------------------------------
# HOW SYSTEM WORKS
# --------------------------------------------------

st.header("🔄 How the System Works")

cols = st.columns(5)

steps = [
    ("1️⃣", "Network Traffic"),
    ("2️⃣", "AI Detection"),
    ("3️⃣", "Behavior Check"),
    ("4️⃣", "Threat Intelligence"),
    ("5️⃣", "Risk Score")
]

for col, (number, text) in zip(cols, steps):
    with col:
        st.info(f"{number}\n\n{text}")

st.divider()

# --------------------------------------------------
# BASIC CALCULATIONS
# --------------------------------------------------

total_flows = len(df)

benign_count = 0
attack_count = 0

if "ML_Prediction" in df.columns:
    benign_count = (df["ML_Prediction"] == "BENIGN").sum()
    attack_count = total_flows - benign_count

threat_matches = 0

if "ThreatFox_Match" in df.columns:
    threat_matches = (
        df["ThreatFox_Match"]
        .astype(str)
        .str.upper()
        .isin(["YES", "TRUE", "1"])
        .sum()
    )

critical_count = 0
high_count = 0
medium_count = 0
low_count = 0

if "Risk_Level" in df.columns:
    risk = df["Risk_Level"].astype(str).str.upper()

    critical_count = (risk == "CRITICAL").sum()
    high_count = (risk == "HIGH").sum()
    medium_count = (risk == "MEDIUM").sum()
    low_count = (risk == "LOW").sum()

highest_risk = 0

if "Risk_Score" in df.columns:
    highest_risk = pd.to_numeric(
        df["Risk_Score"],
        errors="coerce"
    ).fillna(0).max()

# --------------------------------------------------
# SECURITY SUMMARY
# --------------------------------------------------

st.header("📊 Security Summary")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Network Flows", total_flows)
c2.metric("Attacks Detected", attack_count)
c3.metric("Threat Matches", threat_matches)
c4.metric("Critical Events", critical_count)
c5.metric("Highest Risk", f"{highest_risk:.0f}/100")

st.divider()

# --------------------------------------------------
# RISK SUMMARY
# --------------------------------------------------

st.header("🚦 Risk Summary")

r1, r2, r3, r4 = st.columns(4)

r1.metric("🔴 Critical", critical_count)
r2.metric("🟠 High", high_count)
r3.metric("🟡 Medium", medium_count)
r4.metric("🟢 Low", low_count)

if critical_count > 0:
    st.error("⚠️ Critical security events detected.")

elif high_count > 0:
    st.warning("⚠️ High-risk network activity detected.")

elif attack_count > 0:
    st.warning("⚠️ Possible attack traffic detected.")

else:
    st.success("✅ No attack traffic detected in the analyzed flows.")

st.divider()

# --------------------------------------------------
# AI ATTACK DETECTION
# --------------------------------------------------

st.header("🤖 AI Attack Detection")

st.write(
    "The main Machine Learning model examines network traffic "
    "and predicts whether the traffic is normal or represents an attack."
)

if "ML_Prediction" in df.columns:

    prediction_counts = df["ML_Prediction"].value_counts()

    st.bar_chart(prediction_counts)

    if attack_count == 0:
        st.success("✅ The AI model classified all analyzed flows as normal.")
    else:
        st.warning(
            f"⚠️ The AI model detected {attack_count} possible attack flows."
        )

st.divider()

# --------------------------------------------------
# BEHAVIORAL ANALYSIS
# --------------------------------------------------

st.header("🧠 Behavioral Analysis")

st.write(
    "A second ML model checks the behavior of the traffic. "
    "It examines packet ratios, byte ratios, packet intensity, "
    "TCP flags and other behavioral characteristics."
)

if "Model_Agreement" in df.columns:

    agreement = (
        df["Model_Agreement"]
        .astype(str)
        .str.upper()
        .eq("AGREE")
        .mean()
        * 100
    )

    st.metric(
        "AI Model Agreement",
        f"{agreement:.2f}%"
    )

    st.info(
        "Higher agreement means both ML models reached the same conclusion."
    )

# --------------------------------------------------
# BEHAVIOR PROFILE
# --------------------------------------------------

st.header("🔍 Attack Behavior Profile")

st.write(
    "For detected attacks, the system compares the observed behavior "
    "with the known behavioral profile of that attack."
)

if "Behavior_Profile_Score" in df.columns:

    profile_scores = pd.to_numeric(
        df["Behavior_Profile_Score"],
        errors="coerce"
    ).fillna(0)

    attack_profiles = profile_scores[profile_scores > 0]

    if len(attack_profiles) > 0:

        average_profile = attack_profiles.mean()

        st.metric(
            "Average Attack Behavior Similarity",
            f"{average_profile:.2f}/100"
        )

    else:
        st.info(
            "No attack behavior profile is available because "
            "no attack was detected in the current traffic."
        )

st.divider()

# --------------------------------------------------
# THREAT INTELLIGENCE
# --------------------------------------------------

st.header("🌐 Threat Intelligence")

st.write(
    "Threat Intelligence checks network indicators against "
    "known malicious indicators collected from ThreatFox."
)

if threat_matches > 0:

    st.error(
        f"🚨 {threat_matches} network indicator(s) matched known threats."
    )

    ti_columns = [
        "Source_IP",
        "Destination_IP",
        "ThreatFox_Match",
        "Matched_IOC",
        "IOC_Type",
        "Threat_Type",
        "Malware",
        "TI_Confidence"
    ]

    available = [c for c in ti_columns if c in df.columns]

    matched = df[
        df["ThreatFox_Match"]
        .astype(str)
        .str.upper()
        .isin(["YES", "TRUE", "1"])
    ]

    if not matched.empty:
        st.dataframe(
            matched[available],
            use_container_width=True
        )

else:

    st.success(
        "✅ No known malicious indicators were found in the current traffic."
    )

st.divider()

# --------------------------------------------------
# DETECTED ATTACKS
# --------------------------------------------------

st.header("🚨 Detected Attack Events")

if attack_count > 0:

    attack_df = df[df["ML_Prediction"] != "BENIGN"]

    columns = [
        "Timestamp",
        "Flow",
        "Source_IP",
        "Destination_IP",
        "Destination_Port",
        "ML_Prediction",
        "ML_Confidence",
        "Behavior_Prediction",
        "Behavioral_Evidence",
        "Behavior_Profile_Score",
        "Risk_Score",
        "Risk_Level"
    ]

    available = [c for c in columns if c in attack_df.columns]

    st.dataframe(
        attack_df[available],
        use_container_width=True
    )

else:

    st.success("✅ No attacks detected.")

st.divider()

# --------------------------------------------------
# NETWORK TRAFFIC
# --------------------------------------------------

st.header("📡 Network Traffic")

st.write(
    "This table contains the network flows analyzed by the system."
)

display_columns = [
    "Timestamp",
    "Flow",
    "Source_IP",
    "Destination_IP",
    "Destination_Port",
    "ML_Prediction",
    "ML_Confidence",
    "Behavior_Prediction",
    "Behavior_Confidence",
    "Model_Agreement",
    "Behavioral_Evidence",
    "Behavioral_Score",
    "Behavior_Profile_Score",
    "Behavior_Profile_Result",
    "ThreatFox_Match",
    "Risk_Score",
    "Risk_Level"
]

available = [c for c in display_columns if c in df.columns]

st.dataframe(
    df[available],
    use_container_width=True,
    height=400
)

st.divider()

# --------------------------------------------------
# INVESTIGATE A FLOW
# --------------------------------------------------

st.header("🔎 Investigate a Flow")

if "Flow" in df.columns:

    flow_numbers = df["Flow"].tolist()

    selected_flow = st.selectbox(
        "Select a flow",
        flow_numbers
    )

    selected = df[df["Flow"] == selected_flow]

    if not selected.empty:

        row = selected.iloc[0]

        st.subheader("Selected Flow")

        a, b, c = st.columns(3)

        with a:
            st.write("### 🌐 Network Information")
            st.write(
                f"**Source IP:** {row.get('Source_IP', 'N/A')}"
            )
            st.write(
                f"**Destination IP:** {row.get('Destination_IP', 'N/A')}"
            )
            st.write(
                f"**Destination Port:** {row.get('Destination_Port', 'N/A')}"
            )

        with b:
            st.write("### 🤖 AI Detection")
            st.write(
                f"**Prediction:** {row.get('ML_Prediction', 'N/A')}"
            )
            st.write(
                f"**Confidence:** {row.get('ML_Confidence', 'N/A')}%"
            )
            st.write(
                f"**Behavior:** {row.get('Behavior_Prediction', 'N/A')}"
            )

        with c:
            st.write("### 🚦 Risk Information")
            st.write(
                f"**Risk Score:** {row.get('Risk_Score', 'N/A')}/100"
            )
            st.write(
                f"**Risk Level:** {row.get('Risk_Level', 'N/A')}"
            )
            st.write(
                f"**Threat Match:** {row.get('ThreatFox_Match', 'N/A')}"
            )

st.divider()

# --------------------------------------------------
# SIMPLE EXPLANATION
# --------------------------------------------------

st.header("💡 What Does the Result Mean?")

st.write(
    "**BENIGN:** The traffic appears normal."
)

st.write(
    "**Attack Detected:** The Machine Learning model identified "
    "characteristics similar to known attack traffic."
)

st.write(
    "**Behavioral Analysis:** A second model checks whether "
    "the traffic behavior supports the first prediction."
)

st.write(
    "**Behavior Profile:** The system measures how closely "
    "detected traffic resembles the behavior of the detected attack."
)

st.write(
    "**Threat Intelligence:** The system checks whether a network "
    "indicator is already known to be malicious."
)

st.write(
    "**Risk Score:** The system combines attack detection, "
    "behavioral evidence, behavior similarity and Threat Intelligence "
    "to calculate the final risk."
)

st.divider()

st.caption(
    "Threat Intelligence-Based Cyber Attack Detection and Behavioral Analysis System"
)

st.caption(
    "Network Traffic → ML Detection → Behavioral Analysis → "
    "Threat Intelligence → Risk Assessment"
)