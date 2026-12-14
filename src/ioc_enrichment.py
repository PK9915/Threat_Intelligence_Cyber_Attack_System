import os
import pandas as pd


IOC_DATABASE = "data/threat_intelligence/ioc_database.csv"
EVENT_FILE = "data/threat_intelligence/test_network_events.csv"
OUTPUT_FILE = "data/threat_intelligence/enriched_network_events.csv"


def load_ioc_database():
    """Load ThreatFox IOC database."""
    df = pd.read_csv(IOC_DATABASE)

    df["IOC"] = df["IOC"].astype(str).str.strip().str.lower()

    return df


def check_ioc(value, ioc_database):
    """Check one value against the ThreatFox IOC database."""

    if pd.isna(value) or str(value).strip() == "":
        return None

    value = str(value).strip().lower()

    matches = ioc_database[ioc_database["IOC"] == value]

    if matches.empty:
        return None

    return matches.iloc[0]


def enrich_events():
    """Match network events with ThreatFox IOCs."""

    print("=" * 60)
    print("THREAT INTELLIGENCE IOC ENRICHMENT")
    print("=" * 60)

    ioc_database = load_ioc_database()
    events = pd.read_csv(EVENT_FILE)

    print(f"ThreatFox IOCs loaded : {len(ioc_database)}")
    print(f"Network events loaded  : {len(events)}")

    results = []

    columns_to_check = [
        "Source_IP",
        "Destination_IP",
        "Domain",
        "URL"
    ]

    for _, event in events.iterrows():

        matched = False
        match_details = None

        for column in columns_to_check:

            if column not in events.columns:
                continue

            value = event[column]

            match = check_ioc(value, ioc_database)

            if match is not None:

                matched = True

                match_details = {
                    "Matched_Field": column,
                    "Matched_IOC": match["IOC"],
                    "IOC_Type": match["IOC_Type"],
                    "Threat_Type": match["Threat_Type"],
                    "Malware": match["Malware"],
                    "Confidence": match["Confidence"]
                }

                break

        result = event.to_dict()

        if matched:
            result.update({
                "ThreatFox_Match": "YES",
                "Matched_Field": match_details["Matched_Field"],
                "Matched_IOC": match_details["Matched_IOC"],
                "IOC_Type": match_details["IOC_Type"],
                "Threat_Type": match_details["Threat_Type"],
                "Malware": match_details["Malware"],
                "ThreatFox_Confidence": match_details["Confidence"]
            })

        else:
            result.update({
                "ThreatFox_Match": "NO",
                "Matched_Field": "",
                "Matched_IOC": "",
                "IOC_Type": "",
                "Threat_Type": "",
                "Malware": "",
                "ThreatFox_Confidence": ""
            })

        results.append(result)

    enriched = pd.DataFrame(results)

    enriched.to_csv(OUTPUT_FILE, index=False)

    print()
    print("Enrichment completed.")
    print(f"Output file: {OUTPUT_FILE}")
    print()

    print("IOC Match Summary")
    print("-" * 30)
    print(enriched["ThreatFox_Match"].value_counts())

    print()
    print("Enriched Results")
    print("-" * 30)
    print(enriched.to_string(index=False))


if __name__ == "__main__":
    enrich_events()