import os
import sys
import json
import csv
import threading
from datetime import datetime
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)
from urllib.parse import urlparse

import numpy as np
import torch
import sounddevice as sd
import soundfile as sf

from model.classifier import VoiceClassifier
from model.feature_extraction import extract_features

from security.security_engine import (
    create_security_event,
    get_security_events
)


# ============================================================
# VOICED SERVER CONFIGURATION
# ============================================================

HOST = "127.0.0.1"
PORT = 8000


# ============================================================
# PATH CONFIGURATION
# ============================================================

if getattr(sys, "frozen", False):

    BASE_DIR = os.path.dirname(
        os.path.abspath(sys.executable)
    )

    RESOURCE_DIR = getattr(
        sys,
        "_MEIPASS",
        BASE_DIR
    )

else:

    BASE_DIR = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    RESOURCE_DIR = BASE_DIR


FRONTEND_DIR = os.path.join(
    RESOURCE_DIR,
    "frontend"
)

MODEL_PATH = os.path.join(
    RESOURCE_DIR,
    "model",
    "voice_model.pth"
)

LIVE_AUDIO_PATH = os.path.join(
    BASE_DIR,
    "live_voice.wav"
)

DETECTION_HISTORY_FILE = os.path.join(
    BASE_DIR,
    "detection_history.csv"
)

SECURITY_LOG_FILE = os.path.join(
    BASE_DIR,
    "security_events.csv"
)

ATTACK_REPORT_FILE = os.path.join(
    BASE_DIR,
    "security",
    "attack_resistance_report.csv"
)


# ============================================================
# GLOBAL SETTINGS
# ============================================================

SAMPLE_RATE = 16000
RECORD_SECONDS = 5

detection_lock = threading.Lock()


# ============================================================
# LOAD MODEL
# ============================================================

device = torch.device("cpu")

model = VoiceClassifier()

try:

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

except TypeError:

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

model.to(device)

model.eval()


# ============================================================
# RECORD AUDIO
# ============================================================

def record_audio():

    print()
    print("========================================")
    print("       VOICED LIVE VOICE DETECTION")
    print("========================================")
    print()

    print(
        f"Recording for {RECORD_SECONDS} seconds..."
    )

    audio = sd.rec(
        int(
            RECORD_SECONDS
            * SAMPLE_RATE
        ),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    audio = np.squeeze(audio)

    sf.write(
        LIVE_AUDIO_PATH,
        audio,
        SAMPLE_RATE
    )

    print(
        "Audio saved:"
    )

    print(
        LIVE_AUDIO_PATH
    )

    return LIVE_AUDIO_PATH


# ============================================================
# RUN AI DETECTION
# ============================================================

def detect_voice(file_path):

    audio, sample_rate = sf.read(
        file_path,
        dtype="float32"
    )
    if audio.size == 0:
        raise ValueError("The recording contains no audio")

    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms < 0.01:
        raise ValueError("The recording is too quiet or silent")

    features = extract_features(
        file_path
    )

    tensor = torch.tensor(
        features,
        dtype=torch.float32
    )

    tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(device)

    with torch.no_grad():

        output = model(
            tensor
        )

        probability = torch.sigmoid(
            output
        ).item()

    synthetic_probability = (
        probability * 100
    )

    real_probability = (
        100
        - synthetic_probability
    )

    if probability >= 0.55:
        prediction = "SYNTHETIC"
        confidence = synthetic_probability
    elif probability <= 0.45:
        prediction = "REAL"
        confidence = real_probability
    else:
        prediction = "UNCERTAIN"
        confidence = max(
            synthetic_probability,
            real_probability
        )

    return (
        prediction,
        confidence
    )


# ============================================================
# SAVE DETECTION HISTORY
# ============================================================

def save_detection_history(
    prediction,
    confidence,
    risk_level
):

    file_exists = os.path.exists(
        DETECTION_HISTORY_FILE
    )

    with open(
        DETECTION_HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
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

        now = datetime.now()

        writer.writerow(
            {
                "date":
                    now.strftime(
                        "%Y-%m-%d"
                    ),

                "time":
                    now.strftime(
                        "%H:%M:%S"
                    ),

                "prediction":
                    prediction,

                "confidence":
                    round(
                        confidence,
                        2
                    ),

                "risk_level":
                    risk_level
            }
        )


# ============================================================
# READ ATTACK RESISTANCE
# ============================================================

def get_attack_resistance():

    result = {
        "resistance": 0,
        "passed": 0,
        "total": 0
    }

    if not os.path.exists(
        ATTACK_REPORT_FILE
    ):

        return result

    try:

        with open(
            ATTACK_REPORT_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(
                file
            )

            rows = list(reader)

            total = len(rows)

            passed = 0

            for row in rows:

                status = str(
                    row.get(
                        "status",
                        ""
                    )
                ).upper()

                if status in [
                    "PASS",
                    "PASSED",
                    "SUCCESS"
                ]:

                    passed += 1

            if total > 0:

                resistance = (
                    passed
                    / total
                    * 100
                )

            else:

                resistance = 0

            result = {
                "resistance":
                    round(
                        resistance,
                        2
                    ),

                "passed":
                    passed,

                "total":
                    total
            }

    except Exception as error:

        print(
            "Error reading attack report:"
        )

        print(error)

    return result


# ============================================================
# BUILD DASHBOARD DATA
# ============================================================

def get_dashboard_data():

    events = get_security_events()

    total_events = len(
        events
    )

    real_events = 0
    synthetic_events = 0

    critical_events = 0
    high_events = 0
    medium_events = 0

    confidence_values = []

    high_confidence_ai = 0

    recent_synthetic = 0

    for event in events:

        prediction = str(
            event.get(
                "prediction",
                ""
            )
        ).upper()

        risk_level = str(
            event.get(
                "risk_level",
                ""
            )
        ).upper()

        try:

            confidence = float(
                event.get(
                    "confidence",
                    0
                )
            )

            confidence_values.append(
                confidence
            )

        except Exception:

            confidence = 0

        if prediction == "REAL":

            real_events += 1

        elif prediction == "SYNTHETIC":

            synthetic_events += 1

        if risk_level == "CRITICAL":

            critical_events += 1

        elif risk_level == "HIGH":

            high_events += 1

        elif risk_level == "MEDIUM":

            medium_events += 1

        if (
            prediction == "SYNTHETIC"
            and confidence >= 90
        ):

            high_confidence_ai += 1

    recent_events = events[-3:]

    for event in recent_events:

        if str(
            event.get(
                "prediction",
                ""
            )
        ).upper() == "SYNTHETIC":

            recent_synthetic += 1

    if total_events > 0:

        average_confidence = (
            sum(
                confidence_values
            )
            / len(
                confidence_values
            )
        )

        synthetic_percentage = (
            synthetic_events
            / total_events
            * 100
        )

        real_percentage = (
            real_events
            / total_events
            * 100
        )

    else:

        average_confidence = 0

        synthetic_percentage = 0

        real_percentage = 0


    # --------------------------------------------------------
    # THREAT STATUS
    # --------------------------------------------------------

    if critical_events > 0:

        threat_status = "CRITICAL"

        recommendation = (
            "Immediate investigation recommended."
        )

    elif high_events > 0:

        threat_status = "HIGH"

        recommendation = (
            "Investigate high-risk synthetic voice activity."
        )

    elif medium_events > 0:

        threat_status = "MEDIUM"

        recommendation = (
            "Monitor suspicious voice activity."
        )

    else:

        threat_status = "NORMAL"

        recommendation = (
            "No major voice security threats detected."
        )


    # --------------------------------------------------------
    # LATEST EVENT
    # --------------------------------------------------------

    latest_event = None

    if len(events) > 0:

        latest_event = events[-1]


    # --------------------------------------------------------
    # ATTACK RESISTANCE
    # --------------------------------------------------------

    attack_resistance = (
        get_attack_resistance()
    )


    return {

        "total_events":
            total_events,

        "real_events":
            real_events,

        "synthetic_events":
            synthetic_events,

        "average_confidence":
            round(
                average_confidence,
                2
            ),

        "latest_event":
            latest_event,

        "critical_events":
            critical_events,

        "high_events":
            high_events,

        "medium_events":
            medium_events,

        "synthetic_percentage":
            round(
                synthetic_percentage,
                2
            ),

        "real_percentage":
            round(
                real_percentage,
                2
            ),

        "threat_status":
            threat_status,

        "recommendation":
            recommendation,

        "high_confidence_ai":
            high_confidence_ai,

        "recent_synthetic":
            recent_synthetic,

        "attack_resistance":
            attack_resistance,

        "events":
            events
    }


# ============================================================
# HTML FILE READER
# ============================================================

def read_frontend_file(
    file_path
):

    try:

        with open(
            file_path,
            "rb"
        ) as file:

            return file.read()

    except Exception:

        return None


# ============================================================
# HTTP REQUEST HANDLER
# ============================================================

class VOICEDRequestHandler(
    BaseHTTPRequestHandler
):


    def send_json(
        self,
        data,
        status_code=200
    ):

        response = json.dumps(
            data
        ).encode(
            "utf-8"
        )

        self.send_response(
            status_code
        )

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(
                len(response)
            )
        )

        self.send_header(
            "Access-Control-Allow-Origin",
            "*"
        )

        self.end_headers()

        self.wfile.write(
            response
        )


    # --------------------------------------------------------
    # GET
    # --------------------------------------------------------

    def do_GET(self):

        parsed_url = urlparse(
            self.path
        )

        path = parsed_url.path


        # ----------------------------------------------------
        # DASHBOARD API
        # ----------------------------------------------------

        if path == "/api/dashboard":

            try:

                data = (
                    get_dashboard_data()
                )

                self.send_json(
                    data
                )

            except Exception as error:

                self.send_json(
                    {
                        "error":
                            str(error)
                    },
                    500
                )

            return


        # ----------------------------------------------------
        # HEALTH API
        # ----------------------------------------------------

        if path == "/api/health":

            self.send_json(
                {
                    "status":
                        "online",

                    "service":
                        "VOICED",

                    "host":
                        HOST,

                    "port":
                        PORT
                }
            )

            return


        # ----------------------------------------------------
        # FRONTEND
        # ----------------------------------------------------

        if path == "/":

            path = "/index.html"


        # Prevent path traversal

        requested_file = (
            path.lstrip("/")
        )

        full_path = os.path.abspath(
            os.path.join(
                FRONTEND_DIR,
                requested_file
            )
        )

        frontend_root = os.path.abspath(
            FRONTEND_DIR
        )


        if not full_path.startswith(
            frontend_root
        ):

            self.send_error(
                403,
                "Forbidden"
            )

            return


        if not os.path.isfile(
            full_path
        ):

            self.send_error(
                404,
                "File not found"
            )

            return


        content = (
            read_frontend_file(
                full_path
            )
        )


        if content is None:

            self.send_error(
                500,
                "Unable to read file"
            )

            return


        extension = os.path.splitext(
            full_path
        )[1].lower()


        content_types = {

            ".html":
                "text/html; charset=utf-8",

            ".css":
                "text/css; charset=utf-8",

            ".js":
                "application/javascript; charset=utf-8",

            ".json":
                "application/json; charset=utf-8",

            ".png":
                "image/png",

            ".jpg":
                "image/jpeg",

            ".jpeg":
                "image/jpeg",

            ".svg":
                "image/svg+xml",

            ".ico":
                "image/x-icon"
        }


        content_type = (
            content_types.get(
                extension,
                "application/octet-stream"
            )
        )


        self.send_response(
            200
        )

        self.send_header(
            "Content-Type",
            content_type
        )

        self.send_header(
            "Content-Length",
            str(
                len(content)
            )
        )

        self.end_headers()

        self.wfile.write(
            content
        )


    # --------------------------------------------------------
    # POST
    # --------------------------------------------------------

    def do_POST(self):

        parsed_url = urlparse(
            self.path
        )

        path = parsed_url.path


        if path != "/api/detect":

            self.send_json(
                {
                    "error":
                        "Endpoint not found"
                },
                404
            )

            return


        # ----------------------------------------------------
        # PREVENT TWO DETECTIONS AT ONCE
        # ----------------------------------------------------

        if not detection_lock.acquire(
            blocking=False
        ):

            self.send_json(
                {
                    "success":
                        False,

                    "error":
                        "Detection already running."
                },
                409
            )

            return


        try:

            print()
            print(
                "========================================"
            )

            print(
                "        NEW VOICED DETECTION"
            )

            print(
                "========================================"
            )

            print()


            # ------------------------------------------------
            # RECORD
            # ------------------------------------------------

            audio_file = (
                record_audio()
            )


            # ------------------------------------------------
            # DETECT
            # ------------------------------------------------

            prediction, confidence = (
                detect_voice(
                    audio_file
                )
            )


            # ------------------------------------------------
            # SECURITY EVENT
            # ------------------------------------------------

            event = (
                create_security_event(
                    prediction,
                    confidence
                )
            )


            risk_level = (
                event[
                    "risk_level"
                ]
            )


            # ------------------------------------------------
            # HISTORY
            # ------------------------------------------------

            save_detection_history(
                prediction,
                confidence,
                risk_level
            )


            print()

            print(
                "Prediction :",
                prediction
            )

            print(
                "Confidence :",
                f"{confidence:.2f}%"
            )

            print(
                "Risk Level :",
                risk_level
            )

            print()

            print(
                "Detection completed."
            )

            print()


            # ------------------------------------------------
            # RESPONSE
            # ------------------------------------------------

            self.send_json(
                {

                    "success":
                        True,

                    "prediction":
                        prediction,

                    "confidence":
                        round(
                            confidence,
                            2
                        ),

                    "risk_level":
                        risk_level,

                    "event":
                        event
                }
            )


        except Exception as error:

            print()
            print(
                "Detection error:"
            )

            print(error)

            print()


            self.send_json(
                {

                    "success":
                        False,

                    "error":
                        str(error)
                },
                500
            )


        finally:

            detection_lock.release()


    # --------------------------------------------------------
    # DISABLE DEFAULT LOGGING
    # --------------------------------------------------------

    def log_message(
        self,
        format,
        *args
    ):

        print(
            f"[VOICED SERVER] {args[0]}"
        )


# ============================================================
# START SERVER
# ============================================================

def start_server():

    server = ThreadingHTTPServer(
        (
            HOST,
            PORT
        ),
        VOICEDRequestHandler
    )


    print()
    print(
        "========================================"
    )

    print(
        "          VOICED AI SECURITY"
    )

    print(
        "========================================"
    )

    print()

    print(
        "VOICED server started."
    )

    print()

    print(
        "Local access:"
    )

    print(
        "http://127.0.0.1:8000"
    )

    print()

    print(
        "Server listening on:"
    )

    print(
        f"{HOST}:{PORT}"
    )

    print()

    print(
        "========================================"
    )

    print()


    server.serve_forever()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    start_server()