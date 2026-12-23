import os
import csv
from datetime import datetime


# ==========================================
# VOICED SECURITY ENGINE
# ==========================================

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


def get_next_event_id():

    event_number = 1

    if os.path.exists(SECURITY_LOG_FILE):

        try:

            with open(
                SECURITY_LOG_FILE,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                reader = csv.DictReader(file)

                rows = list(reader)

                event_number = len(rows) + 1

        except Exception:

            event_number = 1

    return f"VOICED-{event_number:04d}"


def calculate_risk(prediction, confidence):

    prediction = prediction.upper()

    confidence = float(confidence)

    # --------------------------------------
    # REAL VOICE
    # --------------------------------------

    if prediction == "REAL":

        return "LOW"

    # --------------------------------------
    # SYNTHETIC / AI VOICE
    # --------------------------------------

    if prediction == "SYNTHETIC":

        if confidence < 70:

            return "MEDIUM"

        elif confidence < 90:

            return "HIGH"

        else:

            return "CRITICAL"

    return "MEDIUM"


def create_security_event(
    prediction,
    confidence
):

    now = datetime.now()

    event_id = get_next_event_id()

    risk_level = calculate_risk(
        prediction,
        confidence
    )

    event = {

        "event_id": event_id,

        "date": now.strftime(
            "%Y-%m-%d"
        ),

        "time": now.strftime(
            "%H:%M:%S"
        ),

        "prediction": prediction,

        "confidence": round(
            float(confidence),
            2
        ),

        "risk_level": risk_level
    }

    save_security_event(event)

    return event


def save_security_event(event):

    file_exists = os.path.exists(
        SECURITY_LOG_FILE
    )

    with open(
        SECURITY_LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [

            "event_id",
            "date",
            "time",
            "prediction",
            "confidence",
            "risk_level"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if not file_exists:

            writer.writeheader()

        writer.writerow(event)


def get_security_events():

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

        print(
            "Error reading security log:"
        )

        print(error)

    return events


if __name__ == "__main__":

    print("========================================")
    print("       VOICED SECURITY ENGINE")
    print("========================================")

    print()

    # Test event
    test_event = create_security_event(
        "SYNTHETIC",
        98.92
    )

    print("SECURITY EVENT CREATED")
    print()

    print(
        "Event ID   :",
        test_event["event_id"]
    )

    print(
        "Date       :",
        test_event["date"]
    )

    print(
        "Time       :",
        test_event["time"]
    )

    print(
        "Prediction  :",
        test_event["prediction"]
    )

    print(
        "Confidence  :",
        f'{test_event["confidence"]:.2f}%'
    )

    print(
        "Risk Level  :",
        test_event["risk_level"]
    )

    print()

    print(
        "Security log saved to:"
    )

    print(
        SECURITY_LOG_FILE
    )

    print()

    print("========================================")