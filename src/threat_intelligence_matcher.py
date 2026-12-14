import os
import re
import pandas as pd
from urllib.parse import urlparse


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

IOC_DATABASE = os.path.join(
    BASE_DIR,
    "data",
    "threat_intelligence",
    "ioc_database.csv"
)


def load_ioc_database():
    """Load the ThreatFox IOC database."""

    if not os.path.exists(IOC_DATABASE):
        print("ERROR: IOC database not found.")
        return None

    df = pd.read_csv(IOC_DATABASE)

    # Remove empty IOC values
    df = df.dropna(subset=["IOC"])

    # Normalize IOC values
    df["IOC_Normalized"] = (
        df["IOC"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return df


def normalize_input(ioc):
    """Normalize user input and extract useful IOC values."""

    value = str(ioc).strip().lower()

    result = {
        "original": value,
        "exact": value,
        "hostname": None,
        "ip": None
    }

    # URL
    if value.startswith("http://") or value.startswith("https://"):

        parsed = urlparse(value)

        hostname = parsed.hostname

        if hostname:
            result["hostname"] = hostname.lower()

        return result

    # IP address or IP:Port
    ip_pattern = r"^\d{1,3}(?:\.\d{1,3}){3}$"
    ip_port_pattern = r"^(\d{1,3}(?:\.\d{1,3}){3}):\d+$"

    if re.match(ip_pattern, value):
        result["ip"] = value
        return result

    ip_port_match = re.match(ip_port_pattern, value)

    if ip_port_match:
        result["ip"] = ip_port_match.group(1)
        return result

    # Domain / hostname
    result["hostname"] = value

    return result


def match_ioc(ioc):
    """Search ThreatFox using exact IOC and normalized hostname/IP."""

    df = load_ioc_database()

    if df is None:
        return None

    normalized = normalize_input(ioc)

    exact_value = normalized["exact"]
    hostname = normalized["hostname"]
    ip = normalized["ip"]

    # --------------------------------------------------
    # 1. Exact IOC match
    # --------------------------------------------------

    matches = df[
        df["IOC_Normalized"] == exact_value
    ]

    if not matches.empty:
        return matches.drop(
            columns=["IOC_Normalized"]
        )

    # --------------------------------------------------
    # 2. Hostname/domain match
    # --------------------------------------------------

    if hostname:

        matches = df[
            (df["IOC_Normalized"] == hostname) &
            (df["IOC_Type"].str.lower() == "domain")
        ]

        if not matches.empty:
            return matches.drop(
                columns=["IOC_Normalized"]
            )

    # --------------------------------------------------
    # 3. IP match
    # --------------------------------------------------

    if ip:

        # Exact IP IOC
        matches = df[
            (df["IOC_Normalized"] == ip) &
            (df["IOC_Type"].str.lower().isin(["ip", "ip:port"]))
        ]

        if not matches.empty:
            return matches.drop(
                columns=["IOC_Normalized"]
            )

        # IP contained inside IP:PORT IOC
        matches = df[
            (
                df["IOC_Normalized"].str.startswith(
                    ip + ":"
                )
            ) &
            (
                df["IOC_Type"].str.lower() == "ip:port"
            )
        ]

        if not matches.empty:
            return matches.drop(
                columns=["IOC_Normalized"]
            )

    return None


def display_match(ioc):

    print("\n" + "=" * 60)
    print("THREAT INTELLIGENCE LOOKUP")
    print("=" * 60)

    print(f"\nInput IOC: {ioc}")

    result = match_ioc(ioc)

    if result is None:

        print("\nResult: NO MATCH FOUND")

        print(
            "Threat Intelligence: "
            "No known ThreatFox IOC match."
        )

        return

    print("\nResult: MATCH FOUND")
    print(f"Matches: {len(result)}")

    print("\nThreat Intelligence Details:")

    for _, row in result.iterrows():

        print("\n------------------------------")

        print(f"IOC           : {row['IOC']}")
        print(f"IOC Type      : {row['IOC_Type']}")
        print(f"Threat Type   : {row['Threat_Type']}")
        print(f"Malware       : {row['Malware']}")
        print(f"Confidence    : {row['Confidence']}")
        print(f"First Seen    : {row['First_Seen']}")
        print(f"Last Seen     : {row['Last_Seen']}")


def main():

    test_ioc = input(
        "Enter an IP, domain, URL or hash to check: "
    )

    display_match(test_ioc)


if __name__ == "__main__":
    main()