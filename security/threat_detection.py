import os
import csv


# ============================================================
# VOICED THREAT DETECTION ENGINE
# STAGE 16
# ============================================================


SECURITY_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    SECURITY_DIR
)

SECURITY_LOG_FILE = os.path.join(
    PROJECT_DIR,
    "security_events.csv"
)


# ============================================================
# LOAD SECURITY EVENTS
# ============================================================


def load_events():

    if not os.path.exists(
        SECURITY_LOG_FILE
    ):

        return []

    events = []

    try:

        with open(
            SECURITY_LOG_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(
                file
            )

            for row in reader:

                events.append(row)

    except Exception as error:

        print(
            "ERROR READING SECURITY LOG:"
        )

        print(error)

    return events


# ============================================================
# CONVERT CONFIDENCE
# ============================================================


def get_confidence(event):

    try:

        return float(
            event.get(
                "confidence",
                0
            )
        )

    except (
        ValueError,
        TypeError
    ):

        return 0.0


# ============================================================
# COUNT SYNTHETIC EVENTS
# ============================================================


def count_synthetic(events):

    return sum(
        1
        for event in events
        if event.get(
            "prediction",
            ""
        ).upper() == "SYNTHETIC"
    )


# ============================================================
# COUNT HIGH-CONFIDENCE SYNTHETIC EVENTS
# ============================================================


def count_high_confidence_synthetic(
    events
):

    return sum(
        1
        for event in events
        if (
            event.get(
                "prediction",
                ""
            ).upper()
            == "SYNTHETIC"
            and
            get_confidence(event)
            >= 90
        )
    )


# ============================================================
# COUNT CRITICAL EVENTS
# ============================================================


def count_critical(events):

    return sum(
        1
        for event in events
        if event.get(
            "risk_level",
            ""
        ).upper() == "CRITICAL"
    )


# ============================================================
# ANALYZE RECENT EVENTS
# ============================================================


def recent_synthetic_count(
    events,
    window=3
):

    recent_events = events[
        -window:
    ]

    return sum(
        1
        for event in recent_events
        if event.get(
            "prediction",
            ""
        ).upper()
        == "SYNTHETIC"
    )


# ============================================================
# DETERMINE THREAT STATUS
# ============================================================


def determine_status(events):

    if len(events) == 0:

        return (
            "NO DATA",
            "No security events available."
        )


    latest = events[-1]

    latest_prediction = latest.get(
        "prediction",
        ""
    ).upper()

    latest_confidence = get_confidence(
        latest
    )

    latest_risk = latest.get(
        "risk_level",
        ""
    ).upper()


    synthetic_total = count_synthetic(
        events
    )

    high_confidence_total = (
        count_high_confidence_synthetic(
            events
        )
    )

    critical_total = count_critical(
        events
    )

    recent_synthetic = (
        recent_synthetic_count(
            events,
            3
        )
    )


    # --------------------------------------------------------
    # CRITICAL CONDITION
    # --------------------------------------------------------

    if (
        latest_prediction == "SYNTHETIC"
        and latest_confidence >= 90
        and latest_risk == "CRITICAL"
    ):

        return (
            "CRITICAL",
            "High-confidence synthetic voice "
            "detected in the latest event."
        )


    # --------------------------------------------------------
    # HIGH CONDITION
    # --------------------------------------------------------

    if (
        recent_synthetic >= 2
        and high_confidence_total >= 2
    ):

        return (
            "HIGH",
            "Repeated high-confidence synthetic "
            "voice detections observed."
        )


    # --------------------------------------------------------
    # MEDIUM CONDITION
    # --------------------------------------------------------

    if (
        synthetic_total > 0
        and (
            high_confidence_total == 0
            or recent_synthetic == 1
        )
    ):

        return (
            "MEDIUM",
            "Synthetic voice activity detected; "
            "additional verification is recommended."
        )


    # --------------------------------------------------------
    # NORMAL CONDITION
    # --------------------------------------------------------

    return (
        "NORMAL",
        "No immediate synthetic voice security "
        "pattern detected."
    )


# ============================================================
# GENERATE RECOMMENDATION
# ============================================================


def generate_recommendation(
    status
):

    if status == "CRITICAL":

        return (
            "Verify the voice source and identity "
            "using an independent authentication method."
        )


    if status == "HIGH":

        return (
            "Investigate repeated synthetic detections "
            "and perform additional identity verification."
        )


    if status == "MEDIUM":

        return (
            "Monitor the event and consider additional "
            "verification before trusting the voice."
        )


    if status == "NORMAL":

        return (
            "Continue normal monitoring."
        )


    return (
        "Collect additional security events."
    )


# ============================================================
# DISPLAY EVENT STATISTICS
# ============================================================


def display_statistics(events):

    total = len(events)

    real = sum(
        1
        for event in events
        if event.get(
            "prediction",
            ""
        ).upper() == "REAL"
    )

    synthetic = count_synthetic(
        events
    )

    high_confidence = (
        count_high_confidence_synthetic(
            events
        )
    )

    critical = count_critical(
        events
    )

    recent = recent_synthetic_count(
        events,
        3
    )


    print()
    print(
        "EVENT STATISTICS"
    )

    print(
        "-" * 70
    )

    print(
        f"Total Events                    : "
        f"{total}"
    )

    print(
        f"REAL Events                     : "
        f"{real}"
    )

    print(
        f"SYNTHETIC Events                : "
        f"{synthetic}"
    )

    print(
        f"High-Confidence AI Events       : "
        f"{high_confidence}"
    )

    print(
        f"Critical Security Events        : "
        f"{critical}"
    )

    print(
        f"Synthetic Events in Last 3      : "
        f"{recent}"
    )


# ============================================================
# DISPLAY LATEST EVENT
# ============================================================


def display_latest_event(events):

    print()

    print(
        "LATEST EVENT"
    )

    print(
        "-" * 70
    )


    if len(events) == 0:

        print(
            "No events available."
        )

        return


    latest = events[-1]


    print(
        f"Event ID       : "
        f"{latest.get('event_id', '--')}"
    )

    print(
        f"Date           : "
        f"{latest.get('date', '--')}"
    )

    print(
        f"Time           : "
        f"{latest.get('time', '--')}"
    )

    print(
        f"Prediction     : "
        f"{latest.get('prediction', '--')}"
    )

    print(
        f"Confidence     : "
        f"{latest.get('confidence', '--')}%"
    )

    print(
        f"Risk Level     : "
        f"{latest.get('risk_level', '--')}"
    )


# ============================================================
# DISPLAY THREAT ASSESSMENT
# ============================================================


def display_threat_assessment(
    events
):

    status, explanation = (
        determine_status(
            events
        )
    )

    recommendation = (
        generate_recommendation(
            status
        )
    )


    print()

    print(
        "=" * 70
    )

    print(
        "                 THREAT ASSESSMENT"
    )

    print(
        "=" * 70
    )

    print()

    print(
        f"Security Status     : {status}"
    )

    print()

    print(
        "Assessment:"
    )

    print(
        explanation
    )

    print()

    print(
        "Recommended Action:"
    )

    print(
        recommendation
    )

    print()

    print(
        "=" * 70
    )


# ============================================================
# DISPLAY SECURITY EVENTS
# ============================================================


def display_event_table(events):

    print()

    print(
        "SECURITY EVENT LOG"
    )

    print(
        "-" * 100
    )


    if len(events) == 0:

        print(
            "No security events available."
        )

        return


    print(
        f"{'EVENT ID':<15}"
        f"{'DATE':<13}"
        f"{'TIME':<10}"
        f"{'PREDICTION':<13}"
        f"{'CONFIDENCE':<13}"
        f"{'RISK':<12}"
    )

    print(
        "-" * 100
    )


    for event in events:

        event_id = event.get(
            "event_id",
            "--"
        )

        date = event.get(
            "date",
            "--"
        )

        time = event.get(
            "time",
            "--"
        )

        prediction = event.get(
            "prediction",
            "--"
        )

        confidence = event.get(
            "confidence",
            "--"
        )

        risk = event.get(
            "risk_level",
            "--"
        )


        print(
            f"{event_id:<15}"
            f"{date:<13}"
            f"{time:<10}"
            f"{prediction:<13}"
            f"{str(confidence) + '%':<13}"
            f"{risk:<12}"
        )


# ============================================================
# MAIN
# ============================================================


def main():

    print()

    print(
        "=" * 70
    )

    print(
        "             VOICED THREAT DETECTION ENGINE"
    )

    print(
        "                         STAGE 16"
    )

    print(
        "=" * 70
    )


    events = load_events()


    if len(events) == 0:

        print()

        print(
            "No security events found."
        )

        print()

        print(
            "Run the VOICED dashboard or "
            "security engine first."
        )

        return


    display_statistics(
        events
    )


    display_latest_event(
        events
    )


    display_threat_assessment(
        events
    )


    display_event_table(
        events
    )


    print()

    print(
        "=" * 70
    )

    print(
        "Threat detection analysis completed."
    )

    print("=" * 70)


# ============================================================
# PROGRAM START
# ============================================================


if __name__ == "__main__":

    main()