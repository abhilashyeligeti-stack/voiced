import os
import csv


# ============================================================
# VOICED SECURITY EVENT MONITOR
# STAGE 15.3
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

            reader = csv.DictReader(file)

            for row in reader:

                events.append(row)

    except Exception as error:

        print()
        print(
            "ERROR READING SECURITY LOG:"
        )

        print(error)

    return events


# ============================================================
# CALCULATE SECURITY STATISTICS
# ============================================================


def calculate_statistics(events):

    total = len(events)

    real = 0
    synthetic = 0

    medium = 0
    high = 0
    critical = 0

    total_confidence = 0.0

    synthetic_confidence = 0.0

    synthetic_count_for_average = 0


    for event in events:

        prediction = event.get(
            "prediction",
            ""
        ).upper()

        risk = event.get(
            "risk_level",
            ""
        ).upper()

        try:

            confidence = float(
                event.get(
                    "confidence",
                    0
                )
            )

        except ValueError:

            confidence = 0.0


        total_confidence += confidence


        # ----------------------------------------------------
        # PREDICTION COUNT
        # ----------------------------------------------------

        if prediction == "REAL":

            real += 1

        elif prediction == "SYNTHETIC":

            synthetic += 1

            synthetic_confidence += confidence

            synthetic_count_for_average += 1


        # ----------------------------------------------------
        # RISK COUNT
        # ----------------------------------------------------

        if risk == "MEDIUM":

            medium += 1

        elif risk == "HIGH":

            high += 1

        elif risk == "CRITICAL":

            critical += 1


    # --------------------------------------------------------
    # PERCENTAGES
    # --------------------------------------------------------

    if total > 0:

        real_percentage = (
            real / total
        ) * 100

        synthetic_percentage = (
            synthetic / total
        ) * 100

        average_confidence = (
            total_confidence / total
        )

    else:

        real_percentage = 0

        synthetic_percentage = 0

        average_confidence = 0


    if synthetic_count_for_average > 0:

        average_synthetic_confidence = (
            synthetic_confidence
            / synthetic_count_for_average
        )

    else:

        average_synthetic_confidence = 0


    return {

        "total": total,

        "real": real,

        "synthetic": synthetic,

        "real_percentage":
            real_percentage,

        "synthetic_percentage":
            synthetic_percentage,

        "medium": medium,

        "high": high,

        "critical": critical,

        "average_confidence":
            average_confidence,

        "average_synthetic_confidence":
            average_synthetic_confidence
    }


# ============================================================
# DISPLAY SECURITY DASHBOARD
# ============================================================


def display_security_summary(
    statistics
):

    print()
    print("=" * 70)

    print(
        "              VOICED SECURITY MONITOR"
    )

    print("=" * 70)

    print()

    print(
        "SECURITY EVENT SUMMARY"
    )

    print("-" * 70)

    print(
        f"Total Events              : "
        f"{statistics['total']}"
    )

    print(
        f"REAL Voice Events         : "
        f"{statistics['real']}"
    )

    print(
        f"SYNTHETIC Voice Events   : "
        f"{statistics['synthetic']}"
    )

    print()

    print(
        f"REAL Percentage           : "
        f"{statistics['real_percentage']:.2f}%"
    )

    print(
        f"SYNTHETIC Percentage     : "
        f"{statistics['synthetic_percentage']:.2f}%"
    )

    print()

    print(
        f"Average Confidence       : "
        f"{statistics['average_confidence']:.2f}%"
    )

    print(
        f"Average AI Confidence    : "
        f"{statistics['average_synthetic_confidence']:.2f}%"
    )

    print()

    print(
        "RISK DISTRIBUTION"
    )

    print("-" * 70)

    print(
        f"MEDIUM Risk              : "
        f"{statistics['medium']}"
    )

    print(
        f"HIGH Risk                : "
        f"{statistics['high']}"
    )

    print(
        f"CRITICAL Risk            : "
        f"{statistics['critical']}"
    )

    print()


# ============================================================
# DISPLAY LATEST EVENT
# ============================================================


def display_latest_event(events):

    print(
        "LATEST SECURITY EVENT"
    )

    print("-" * 70)


    if len(events) == 0:

        print(
            "No security events recorded."
        )

        return


    event = events[-1]


    print(
        f"Event ID       : "
        f"{event.get('event_id', '--')}"
    )

    print(
        f"Date           : "
        f"{event.get('date', '--')}"
    )

    print(
        f"Time           : "
        f"{event.get('time', '--')}"
    )

    print(
        f"Prediction     : "
        f"{event.get('prediction', '--')}"
    )

    print(
        f"Confidence     : "
        f"{event.get('confidence', '--')}%"
    )

    print(
        f"Risk Level     : "
        f"{event.get('risk_level', '--')}"
    )

    print()


# ============================================================
# DISPLAY EVENT TABLE
# ============================================================


def display_event_table(events):

    print(
        "SECURITY EVENT HISTORY"
    )

    print("-" * 100)

    if len(events) == 0:

        print(
            "No security events available."
        )

        return


    print(
        f"{'ID':<15}"
        f"{'DATE':<13}"
        f"{'TIME':<10}"
        f"{'PREDICTION':<13}"
        f"{'CONFIDENCE':<13}"
        f"{'RISK':<12}"
    )

    print("-" * 100)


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
            f"{confidence + '%':<13}"
            f"{risk:<12}"
        )


# ============================================================
# SECURITY ALERT CHECK
# ============================================================


def display_alert_status(events):

    print()

    print(
        "SECURITY STATUS"
    )

    print("-" * 70)


    if len(events) == 0:

        print(
            "STATUS: NO EVENTS"
        )

        return


    latest = events[-1]

    prediction = latest.get(
        "prediction",
        ""
    ).upper()

    risk = latest.get(
        "risk_level",
        ""
    ).upper()

    confidence = latest.get(
        "confidence",
        "0"
    )


    if (
        prediction == "SYNTHETIC"
        and risk == "CRITICAL"
    ):

        print(
            "⚠ CRITICAL SECURITY ALERT"
        )

        print()

        print(
            "Potential AI-generated voice "
            "detected."
        )

        print(
            f"Confidence: {confidence}%"
        )


    elif (
        prediction == "SYNTHETIC"
        and risk == "HIGH"
    ):

        print(
            "⚠ HIGH SECURITY ALERT"
        )

        print()

        print(
            "Potential AI-generated voice "
            "detected."
        )

        print(
            f"Confidence: {confidence}%"
        )


    elif (
        prediction == "SYNTHETIC"
    ):

        print(
            "⚠ SYNTHETIC VOICE DETECTED"
        )

        print(
            f"Confidence: {confidence}%"
        )


    else:

        print(
            "✓ SECURITY STATUS: NORMAL"
        )

        print(
            "Latest voice classified as REAL."
        )


# ============================================================
# MAIN
# ============================================================


def main():

    events = load_events()


    statistics = calculate_statistics(
        events
    )


    display_security_summary(
        statistics
    )


    display_alert_status(
        events
    )


    print()

    display_latest_event(
        events
    )


    print()

    display_event_table(
        events
    )


    print()

    print("=" * 70)

    print(
        "Security log:"
    )

    print(
        SECURITY_LOG_FILE
    )

    print("=" * 70)


# ============================================================
# PROGRAM START
# ============================================================


if __name__ == "__main__":

    main()