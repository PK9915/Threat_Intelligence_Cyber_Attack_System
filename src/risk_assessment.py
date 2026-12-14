import pandas as pd


def calculate_risk(
    ml_attack_detected,
    ml_confidence,
    behavioral_evidence,
    threatfox_match,
    threatfox_confidence
):
    """
    Calculate a transparent risk score using
    ML, behavioral, and threat-intelligence evidence.
    """

    score = 0
    reasons = []

    # --------------------------------------------------
    # 1. ML Detection Evidence
    # --------------------------------------------------

    if ml_attack_detected:

        score += 40
        reasons.append("ML model detected attack activity.")

        if ml_confidence >= 0.90:
            score += 10
            reasons.append("ML confidence is very high.")

        elif ml_confidence >= 0.70:
            score += 5
            reasons.append("ML confidence is high.")

    # --------------------------------------------------
    # 2. Behavioral Evidence
    # --------------------------------------------------

    if behavioral_evidence:

        score += 20
        reasons.append(
            "Suspicious network behavior was observed."
        )

    # --------------------------------------------------
    # 3. Threat Intelligence Evidence
    # --------------------------------------------------

    if threatfox_match:

        score += 20
        reasons.append(
            "IOC matched a known ThreatFox indicator."
        )

        if threatfox_confidence >= 90:
            score += 10
            reasons.append(
                "ThreatFox IOC confidence is very high."
            )

        elif threatfox_confidence >= 70:
            score += 5
            reasons.append(
                "ThreatFox IOC confidence is high."
            )

    # --------------------------------------------------
    # Limit score
    # --------------------------------------------------

    score = min(score, 100)

    # --------------------------------------------------
    # Risk level
    # --------------------------------------------------

    if score >= 80:
        risk_level = "CRITICAL"

    elif score >= 60:
        risk_level = "HIGH"

    elif score >= 30:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    return score, risk_level, reasons


def display_assessment(
    ml_attack_detected,
    ml_confidence,
    behavioral_evidence,
    threatfox_match,
    threatfox_confidence
):

    score, risk_level, reasons = calculate_risk(
        ml_attack_detected,
        ml_confidence,
        behavioral_evidence,
        threatfox_match,
        threatfox_confidence
    )

    print("\n" + "=" * 60)
    print("FINAL CYBER ATTACK RISK ASSESSMENT")
    print("=" * 60)

    print(f"\nML Attack Detected : {ml_attack_detected}")
    print(f"ML Confidence      : {ml_confidence:.2%}")

    print(
        f"Behavioral Evidence: "
        f"{behavioral_evidence}"
    )

    print(
        f"ThreatFox Match    : "
        f"{threatfox_match}"
    )

    print(
        f"ThreatFox Confidence: "
        f"{threatfox_confidence}%"
    )

    print("\nRisk Score          :", score, "/ 100")
    print("Risk Level          :", risk_level)

    print("\nReasons:")

    for reason in reasons:
        print(f"- {reason}")


if __name__ == "__main__":

    # Controlled integration test
    display_assessment(
        ml_attack_detected=True,
        ml_confidence=0.94,
        behavioral_evidence=True,
        threatfox_match=True,
        threatfox_confidence=100
    )