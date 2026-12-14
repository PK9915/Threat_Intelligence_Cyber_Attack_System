import os
import requests
import pandas as pd


API_URL = "https://threatfox-api.abuse.ch/api/v1/"
OUTPUT_FILE = "data/threat_intelligence/ioc_database.csv"


def fetch_threatfox_iocs(days=1):

    auth_key = os.getenv("THREATFOX_AUTH_KEY")

    if not auth_key:
        print("ERROR: THREATFOX_AUTH_KEY is not set.")
        return None

    headers = {
        "Auth-Key": auth_key
    }

    payload = {
        "query": "get_iocs",
        "days": days
    }

    response = requests.post(
        API_URL,
        headers=headers,
        json=payload,
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    if result.get("query_status") != "ok":
        print("ThreatFox API request failed.")
        print(result)
        return None

    return result.get("data", [])


def save_iocs(iocs):

    records = []

    for item in iocs:

        records.append({
            "IOC": item.get("ioc"),
            "IOC_Type": item.get("ioc_type"),
            "Threat_Type": item.get("threat_type"),
            "Malware": item.get("malware"),
            "Confidence": item.get("confidence_level"),
            "First_Seen": item.get("first_seen"),
            "Last_Seen": item.get("last_seen")
        })

    df = pd.DataFrame(records)

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    return df


def main():

    print("=" * 60)
    print("ThreatFox IOC Downloader")
    print("=" * 60)

    print("\nFetching ThreatFox IOCs...")

    iocs = fetch_threatfox_iocs(days=1)

    if iocs is None:
        return

    print(f"IOCs received: {len(iocs)}")

    df = save_iocs(iocs)

    print(f"IOCs saved: {len(df)}")
    print(f"File: {OUTPUT_FILE}")

    print("\nIOC Type Distribution:")
    print(df["IOC_Type"].value_counts())

    print("\nThreat Type Distribution:")
    print(df["Threat_Type"].value_counts().head(10))

    print("\nThreatFox IOC download completed.")


if __name__ == "__main__":
    main()