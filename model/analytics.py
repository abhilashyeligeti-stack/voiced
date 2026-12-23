import os
import csv


# ==========================================
# PROJECT PATHS
# ==========================================

MODEL_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    MODEL_DIR
)

HISTORY_PATH = os.path.join(
    PROJECT_DIR,
    "detection_history.csv"
)


# ==========================================
# LOAD DETECTION HISTORY
# ==========================================

def load_history():

    if not os.path.exists(
        HISTORY_PATH
    ):

        print()
        print("ERROR:")
        print(
            "Detection history file not found:"
        )
        print(HISTORY_PATH)

        return []

    detections = []

    try:

        with open(
            HISTORY_PATH,
            "r",
            newline="",
            encoding="utf-8"
        ) as history_file:

            reader = csv.DictReader(
                history_file
            )

            for row in reader:

                prediction = row[
                    "Prediction"
                ].strip().upper()

                confidence_text = row[
                    "Confidence"
                ].strip().replace(
                    "%",
                    ""
                )

                try:

                    confidence = float(
                        confidence_text
                    )

                except ValueError:

                    continue

                detections.append(
                    {
                        "date": row["Date"],
                        "time": row["Time"],
                        "recording": row["Recording"],
                        "prediction": prediction,
                        "confidence": confidence
                    }
                )

    except Exception as error:

        print()
        print(
            "ERROR while reading history:"
        )
        print(error)

        return []

    return detections


# ==========================================
# CALCULATE ANALYTICS
# ==========================================

def calculate_analytics(
    detections
):

    total = len(
        detections
    )

    real_detections = [
        detection
        for detection in detections
        if detection["prediction"] == "REAL"
    ]

    synthetic_detections = [
        detection
        for detection in detections
        if detection["prediction"] == "SYNTHETIC"
    ]

    real_count = len(
        real_detections
    )

    synthetic_count = len(
        synthetic_detections
    )

    if total > 0:

        real_percentage = (
            real_count
            / total
            * 100
        )

        synthetic_percentage = (
            synthetic_count
            / total
            * 100
        )

    else:

        real_percentage = 0

        synthetic_percentage = 0


    # --------------------------------------
    # Average REAL confidence
    # --------------------------------------

    if real_count > 0:

        average_real_confidence = (
            sum(
                detection["confidence"]
                for detection in real_detections
            )
            / real_count
        )

    else:

        average_real_confidence = 0


    # --------------------------------------
    # Average SYNTHETIC confidence
    # --------------------------------------

    if synthetic_count > 0:

        average_synthetic_confidence = (
            sum(
                detection["confidence"]
                for detection in synthetic_detections
            )
            / synthetic_count
        )

    else:

        average_synthetic_confidence = 0


    # --------------------------------------
    # Overall confidence
    # --------------------------------------

    if total > 0:

        average_confidence = (
            sum(
                detection["confidence"]
                for detection in detections
            )
            / total
        )

    else:

        average_confidence = 0


    return {
        "total": total,
        "real_count": real_count,
        "synthetic_count": synthetic_count,
        "real_percentage": real_percentage,
        "synthetic_percentage": synthetic_percentage,
        "average_real_confidence": average_real_confidence,
        "average_synthetic_confidence": average_synthetic_confidence,
        "average_confidence": average_confidence
    }


# ==========================================
# DISPLAY LATEST DETECTION
# ==========================================

def display_latest_detection(
    detections
):

    if len(detections) == 0:

        return

    latest = detections[-1]

    print()
    print("========================================")
    print("          LATEST DETECTION")
    print("========================================")

    print()

    print(
        "Date       :",
        latest["date"]
    )

    print(
        "Time       :",
        latest["time"]
    )

    print(
        "Recording  :",
        latest["recording"]
    )

    print(
        "Prediction :",
        latest["prediction"]
    )

    print(
        f"Confidence : "
        f"{latest['confidence']:.2f}%"
    )


# ==========================================
# DISPLAY ANALYTICS
# ==========================================

def display_analytics(
    analytics
):

    print()
    print("========================================")
    print("       VOICED DETECTION ANALYTICS")
    print("========================================")

    print()

    print(
        "Total detections       :",
        analytics["total"]
    )

    print(
        "REAL detections        :",
        analytics["real_count"]
    )

    print(
        "SYNTHETIC detections   :",
        analytics["synthetic_count"]
    )

    print()

    print(
        f"REAL percentage        : "
        f"{analytics['real_percentage']:.2f}%"
    )

    print(
        f"SYNTHETIC percentage   : "
        f"{analytics['synthetic_percentage']:.2f}%"
    )

    print()

    print(
        f"Average REAL confidence      : "
        f"{analytics['average_real_confidence']:.2f}%"
    )

    print(
        f"Average SYNTHETIC confidence : "
        f"{analytics['average_synthetic_confidence']:.2f}%"
    )

    print(
        f"Overall average confidence   : "
        f"{analytics['average_confidence']:.2f}%"
    )

    print()
    print("========================================")


# ==========================================
# DISPLAY DETECTION TABLE
# ==========================================

def display_detection_table(
    detections
):

    if len(detections) == 0:

        return

    print()
    print("========================================")
    print("          DETECTION HISTORY")
    print("========================================")

    print()

    print(
        f"{'No.':<5}"
        f"{'Date':<13}"
        f"{'Time':<10}"
        f"{'Prediction':<14}"
        f"{'Confidence':<12}"
    )

    print("-" * 54)

    for index, detection in enumerate(
        detections,
        start=1
    ):

        print(
            f"{index:<5}"
            f"{detection['date']:<13}"
            f"{detection['time']:<10}"
            f"{detection['prediction']:<14}"
            f"{detection['confidence']:.2f}%"
        )

    print()


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("       VOICED ANALYTICS SYSTEM")
    print("              STAGE 13")
    print("========================================")

    print()
    print(
        "History file:"
    )

    print(
        HISTORY_PATH
    )

    # --------------------------------------
    # Load history
    # --------------------------------------

    detections = load_history()

    if len(detections) == 0:

        print()
        print(
            "No detection records found."
        )

        print()
        print(
            "Run live_detector.py first."
        )

        raise SystemExit

    # --------------------------------------
    # Calculate analytics
    # --------------------------------------

    analytics = calculate_analytics(
        detections
    )

    # --------------------------------------
    # Display analytics
    # --------------------------------------

    display_analytics(
        analytics
    )

    # --------------------------------------
    # Display latest detection
    # --------------------------------------

    display_latest_detection(
        detections
    )

    # --------------------------------------
    # Display complete history
    # --------------------------------------

    display_detection_table(
        detections
    )

    # --------------------------------------
    # Final status
    # --------------------------------------

    print("========================================")
    print("       ANALYTICS COMPLETE")
    print("========================================")

    print()