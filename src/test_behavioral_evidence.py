# ============================================================
# BEHAVIORAL EVIDENCE SCORING TEST
# ============================================================

def calculate_behavioral_evidence(
    main_prediction,
    main_confidence,
    behavior_prediction,
    behavior_confidence
):
    """
    Calculate behavioral evidence from agreement
    between the main ML detector and behavioral ML model.
    """

    # Normalize confidence to 0-1
    main_confidence = main_confidence / 100
    behavior_confidence = behavior_confidence / 100

    # --------------------------------------------------------
    # Case 1: Both models predict the same class
    # --------------------------------------------------------

    if main_prediction == behavior_prediction:

        average_confidence = (
            main_confidence +
            behavior_confidence
        ) / 2

        if average_confidence >= 0.90:

            return {
                "level": "STRONG",
                "score": 20,
                "agreement": True,
                "reason": (
                    "Main ML and behavioral ML "
                    "strongly agree."
                )
            }

        elif average_confidence >= 0.70:

            return {
                "level": "MODERATE",
                "score": 10,
                "agreement": True,
                "reason": (
                    "Main ML and behavioral ML "
                    "agree with moderate confidence."
                )
            }

        else:

            return {
                "level": "WEAK",
                "score": 5,
                "agreement": True,
                "reason": (
                    "Main ML and behavioral ML "
                    "agree but confidence is low."
                )
            }

    # --------------------------------------------------------
    # Case 2: Models disagree
    # --------------------------------------------------------

    else:

        return {
            "level": "DISAGREEMENT",
            "score": 0,
            "agreement": False,
            "reason": (
                "Main ML and behavioral ML "
                "predict different classes."
            )
        }


# ============================================================
# TEST CASES
# ============================================================

print("=" * 70)
print("BEHAVIORAL EVIDENCE SCORING TEST")
print("=" * 70)


test_cases = [

    {
        "name": "Strong Agreement",
        "main_prediction": "DDoS",
        "main_confidence": 99,
        "behavior_prediction": "DDoS",
        "behavior_confidence": 98
    },

    {
        "name": "Moderate Agreement",
        "main_prediction": "DDoS",
        "main_confidence": 75,
        "behavior_prediction": "DDoS",
        "behavior_confidence": 72
    },

    {
        "name": "Weak Agreement",
        "main_prediction": "DDoS",
        "main_confidence": 60,
        "behavior_prediction": "DDoS",
        "behavior_confidence": 55
    },

    {
        "name": "Disagreement",
        "main_prediction": "DDoS",
        "main_confidence": 99,
        "behavior_prediction": "DoS Hulk",
        "behavior_confidence": 55
    },

    {
        "name": "Both Low Confidence",
        "main_prediction": "DDoS",
        "main_confidence": 51,
        "behavior_prediction": "DDoS",
        "behavior_confidence": 50
    }
]


# ============================================================
# RUN TESTS
# ============================================================

for case in test_cases:

    result = calculate_behavioral_evidence(
        main_prediction=case["main_prediction"],
        main_confidence=case["main_confidence"],
        behavior_prediction=case["behavior_prediction"],
        behavior_confidence=case["behavior_confidence"]
    )

    print("\n" + "-" * 70)

    print(
        f"Test Case          : {case['name']}"
    )

    print(
        f"Main ML            : "
        f"{case['main_prediction']} "
        f"({case['main_confidence']}%)"
    )

    print(
        f"Behavioral ML      : "
        f"{case['behavior_prediction']} "
        f"({case['behavior_confidence']}%)"
    )

    print(
        f"Agreement          : "
        f"{result['agreement']}"
    )

    print(
        f"Evidence Level     : "
        f"{result['level']}"
    )

    print(
        f"Behavior Score     : "
        f"+{result['score']}"
    )

    print(
        f"Reason             : "
        f"{result['reason']}"
    )


print("\n" + "=" * 70)
print("BEHAVIORAL EVIDENCE TEST COMPLETED")
print("=" * 70)