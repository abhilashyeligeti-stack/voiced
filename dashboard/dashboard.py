import os
import sys
import csv
import threading
from datetime import datetime

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch


# ============================================================
# PATH CONFIGURATION
# ============================================================

DASHBOARD_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    DASHBOARD_DIR
)

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "model"
)

SECURITY_DIR = os.path.join(
    PROJECT_DIR,
    "security"
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "voice_model.pth"
)

RECORDING_FILE = os.path.join(
    PROJECT_DIR,
    "live_voice.wav"
)

HISTORY_FILE = os.path.join(
    PROJECT_DIR,
    "detection_history.csv"
)

SECURITY_LOG_FILE = os.path.join(
    PROJECT_DIR,
    "security_events.csv"
)

ATTACK_REPORT_FILE = os.path.join(
    SECURITY_DIR,
    "attack_resistance_report.csv"
)


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

if SECURITY_DIR not in sys.path:
    sys.path.insert(0, SECURITY_DIR)


from classifier import VoiceClassifier
from feature_extraction import extract_features
from security_engine import create_security_event


# ============================================================
# MODEL
# ============================================================

device = torch.device("cpu")

model = VoiceClassifier()

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=device
    )
)

model.to(device)

model.eval()


# ============================================================
# APPLICATION
# ============================================================

class VOICEDashboard:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "VOICED - AI Voice Security System"
        )

        self.root.geometry(
            "1250x850"
        )

        self.root.minsize(
            1050,
            700
        )

        self.root.configure(
            bg="#101820"
        )

        self.is_detecting = False

        self.setup_style()

        self.build_header()

        self.build_main_area()

        self.build_event_history()

        self.refresh_dashboard()


    # ========================================================
    # STYLE
    # ========================================================

    def setup_style(self):

        style = ttk.Style()

        try:
            style.theme_use(
                "clam"
            )
        except Exception:
            pass

        style.configure(
            "Treeview",
            background="#17232d",
            foreground="white",
            fieldbackground="#17232d",
            rowheight=30,
            font=("Segoe UI", 10)
        )

        style.configure(
            "Treeview.Heading",
            background="#243746",
            foreground="white",
            font=("Segoe UI", 10, "bold")
        )

        style.map(
            "Treeview",
            background=[
                ("selected", "#345b72")
            ]
        )


    # ========================================================
    # HEADER
    # ========================================================

    def build_header(self):

        header = tk.Frame(
            self.root,
            bg="#0b1117",
            height=80
        )

        header.pack(
            fill="x"
        )

        header.pack_propagate(
            False
        )

        title = tk.Label(
            header,
            text="VOICED",
            font=(
                "Segoe UI",
                28,
                "bold"
            ),
            fg="#00d4ff",
            bg="#0b1117"
        )

        title.pack(
            side="left",
            padx=30
        )

        subtitle = tk.Label(
            header,
            text="AI VOICE SECURITY SYSTEM",
            font=(
                "Segoe UI",
                12,
                "bold"
            ),
            fg="#9fb3c8",
            bg="#0b1117"
        )

        subtitle.pack(
            side="left"
        )


    # ========================================================
    # MAIN AREA
    # ========================================================

    def build_main_area(self):

        container = tk.Frame(
            self.root,
            bg="#101820"
        )

        container.pack(
            fill="x",
            padx=20,
            pady=15
        )

        # ----------------------------------------------------
        # CURRENT DETECTION
        # ----------------------------------------------------

        detection_frame = tk.LabelFrame(
            container,
            text=" CURRENT DETECTION ",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="#00d4ff",
            bg="#101820",
            bd=2,
            relief="groove"
        )

        detection_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=8
        )

        container.grid_columnconfigure(
            0,
            weight=1
        )

        self.prediction_label = tk.Label(
            detection_frame,
            text="WAITING",
            font=(
                "Segoe UI",
                25,
                "bold"
            ),
            fg="white",
            bg="#101820"
        )

        self.prediction_label.pack(
            pady=(18, 5)
        )

        self.confidence_label = tk.Label(
            detection_frame,
            text="Confidence: --",
            font=(
                "Segoe UI",
                13
            ),
            fg="#c7d3dd",
            bg="#101820"
        )

        self.confidence_label.pack(
            pady=5
        )

        self.risk_label = tk.Label(
            detection_frame,
            text="Detection Risk: --",
            font=(
                "Segoe UI",
                13,
                "bold"
            ),
            fg="#c7d3dd",
            bg="#101820"
        )

        self.risk_label.pack(
            pady=(5, 20)
        )


        # ----------------------------------------------------
        # THREAT INTELLIGENCE
        # ----------------------------------------------------

        threat_frame = tk.LabelFrame(
            container,
            text=" THREAT INTELLIGENCE ",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="#00d4ff",
            bg="#101820",
            bd=2,
            relief="groove"
        )

        threat_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=8
        )

        container.grid_columnconfigure(
            1,
            weight=1
        )

        self.threat_status_label = tk.Label(
            threat_frame,
            text="NORMAL",
            font=(
                "Segoe UI",
                22,
                "bold"
            ),
            fg="white",
            bg="#101820"
        )

        self.threat_status_label.pack(
            pady=(15, 5)
        )

        self.threat_stats_label = tk.Label(
            threat_frame,
            text="AI Events: 0\n"
                 "High Confidence AI: 0\n"
                 "Critical Events: 0",
            font=(
                "Segoe UI",
                11
            ),
            fg="#c7d3dd",
            bg="#101820",
            justify="center"
        )

        self.threat_stats_label.pack(
            pady=5
        )

        self.event_id_label = tk.Label(
            threat_frame,
            text="Latest Event: --",
            font=(
                "Segoe UI",
                10
            ),
            fg="#8fa4b5",
            bg="#101820"
        )

        self.event_id_label.pack(
            pady=(5, 15)
        )


        # ----------------------------------------------------
        # STATISTICS
        # ----------------------------------------------------

        stats_frame = tk.LabelFrame(
            container,
            text=" SECURITY STATISTICS ",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="#00d4ff",
            bg="#101820",
            bd=2,
            relief="groove"
        )

        stats_frame.grid(
            row=0,
            column=2,
            sticky="nsew",
            padx=8
        )

        container.grid_columnconfigure(
            2,
            weight=1
        )

        self.statistics_label = tk.Label(
            stats_frame,
            text="Loading...",
            font=(
                "Segoe UI",
                11
            ),
            fg="#c7d3dd",
            bg="#101820",
            justify="left"
        )

        self.statistics_label.pack(
            padx=20,
            pady=15
        )


        # ====================================================
        # THREAT ASSESSMENT
        # ====================================================

        assessment_frame = tk.LabelFrame(
            self.root,
            text=" THREAT ASSESSMENT ",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="#00d4ff",
            bg="#101820",
            bd=2,
            relief="groove"
        )

        assessment_frame.pack(
            fill="x",
            padx=28,
            pady=5
        )

        self.assessment_label = tk.Label(
            assessment_frame,
            text="No security assessment available.",
            font=(
                "Segoe UI",
                11
            ),
            fg="#c7d3dd",
            bg="#101820",
            justify="left",
            anchor="w"
        )

        self.assessment_label.pack(
            fill="x",
            padx=15,
            pady=(10, 3)
        )

        self.recommendation_label = tk.Label(
            assessment_frame,
            text="Recommended Action: --",
            font=(
                "Segoe UI",
                10
            ),
            fg="#9fb3c8",
            bg="#101820",
            justify="left",
            anchor="w"
        )

        self.recommendation_label.pack(
            fill="x",
            padx=15,
            pady=(3, 10)
        )


        # ====================================================
        # ATTACK RESISTANCE
        # ====================================================

        attack_frame = tk.LabelFrame(
            self.root,
            text=" ATTACK RESISTANCE ",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="#00d4ff",
            bg="#101820",
            bd=2,
            relief="groove"
        )

        attack_frame.pack(
            fill="x",
            padx=28,
            pady=5
        )

        self.attack_label = tk.Label(
            attack_frame,
            text="Loading attack resistance results...",
            font=(
                "Segoe UI",
                10
            ),
            fg="#c7d3dd",
            bg="#101820"
        )

        self.attack_label.pack(
            pady=10
        )


        # ====================================================
        # BUTTONS
        # ====================================================

        button_frame = tk.Frame(
            self.root,
            bg="#101820"
        )

        button_frame.pack(
            pady=12
        )

        self.detect_button = tk.Button(
            button_frame,
            text="START VOICE DETECTION",
            command=self.start_detection,
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="white",
            bg="#126782",
            activebackground="#1786a8",
            activeforeground="white",
            relief="flat",
            padx=25,
            pady=12,
            cursor="hand2"
        )

        self.detect_button.pack(
            side="left",
            padx=8
        )

        refresh_button = tk.Button(
            button_frame,
            text="REFRESH",
            command=self.refresh_dashboard,
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="white",
            bg="#34495e",
            activebackground="#46627a",
            activeforeground="white",
            relief="flat",
            padx=25,
            pady=12,
            cursor="hand2"
        )

        refresh_button.pack(
            side="left",
            padx=8
        )


        # ====================================================
        # STATUS BAR
        # ====================================================

        self.status_label = tk.Label(
            self.root,
            text="System Ready",
            font=(
                "Segoe UI",
                10
            ),
            fg="#7fdbff",
            bg="#0b1117",
            anchor="w"
        )

        self.status_label.pack(
            fill="x",
            side="bottom",
            ipady=7,
            padx=10
        )


    # ========================================================
    # EVENT HISTORY
    # ========================================================

    def build_event_history(self):

        frame = tk.LabelFrame(
            self.root,
            text=" SECURITY EVENT HISTORY ",
            font=(
                "Segoe UI",
                11,
                "bold"
            ),
            fg="#00d4ff",
            bg="#101820",
            bd=2,
            relief="groove"
        )

        frame.pack(
            fill="both",
            expand=True,
            padx=28,
            pady=(5, 15)
        )

        columns = (
            "event_id",
            "date",
            "time",
            "prediction",
            "confidence",
            "risk"
        )

        self.event_tree = ttk.Treeview(
            frame,
            columns=columns,
            show="headings"
        )

        self.event_tree.heading(
            "event_id",
            text="EVENT ID"
        )

        self.event_tree.heading(
            "date",
            text="DATE"
        )

        self.event_tree.heading(
            "time",
            text="TIME"
        )

        self.event_tree.heading(
            "prediction",
            text="PREDICTION"
        )

        self.event_tree.heading(
            "confidence",
            text="CONFIDENCE"
        )

        self.event_tree.heading(
            "risk",
            text="RISK"
        )

        self.event_tree.column(
            "event_id",
            width=150,
            anchor="center"
        )

        self.event_tree.column(
            "date",
            width=110,
            anchor="center"
        )

        self.event_tree.column(
            "time",
            width=100,
            anchor="center"
        )

        self.event_tree.column(
            "prediction",
            width=130,
            anchor="center"
        )

        self.event_tree.column(
            "confidence",
            width=120,
            anchor="center"
        )

        self.event_tree.column(
            "risk",
            width=120,
            anchor="center"
        )

        scrollbar = ttk.Scrollbar(
            frame,
            orient="vertical",
            command=self.event_tree.yview
        )

        self.event_tree.configure(
            yscrollcommand=scrollbar.set
        )

        self.event_tree.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(8, 0),
            pady=8
        )

        scrollbar.pack(
            side="right",
            fill="y",
            padx=(0, 8),
            pady=8
        )


    # ========================================================
    # RECORD VOICE
    # ========================================================

    def record_voice(self):

        sample_rate = 16000

        duration = 5

        self.root.after(
            0,
            lambda: self.status_label.config(
                text="Recording 5-second voice sample..."
            )
        )

        recording = sd.rec(
            int(
                duration *
                sample_rate
            ),
            samplerate=sample_rate,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        sf.write(
            RECORDING_FILE,
            recording,
            sample_rate
        )


    # ========================================================
    # PREDICTION
    # ========================================================

    def predict_voice(self):

        feature = extract_features(
            RECORDING_FILE
        )

        feature = np.expand_dims(
            feature,
            axis=0
        )

        feature = np.expand_dims(
            feature,
            axis=1
        )

        tensor = torch.tensor(
            feature,
            dtype=torch.float32
        )

        tensor = tensor.to(device)

        with torch.no_grad():

            output = model(
                tensor
            )

            probability = torch.sigmoid(
                output
            ).item()

        if probability >= 0.5:

            prediction = "SYNTHETIC"

            confidence = (
                probability * 100
            )

        else:

            prediction = "REAL"

            confidence = (
                (1 - probability) * 100
            )

        return (
            prediction,
            confidence
        )


    # ========================================================
    # LOG DETECTION
    # ========================================================

    def save_detection_history(
        self,
        prediction,
        confidence
    ):

        file_exists = os.path.exists(
            HISTORY_FILE
        )

        now = datetime.now()

        with open(
            HISTORY_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(
                file
            )

            if not file_exists:

                writer.writerow(
                    [
                        "date",
                        "time",
                        "recording",
                        "prediction",
                        "confidence"
                    ]
                )

            writer.writerow(
                [
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    os.path.basename(
                        RECORDING_FILE
                    ),
                    prediction,
                    f"{confidence:.2f}%"
                ]
            )


    # ========================================================
    # RISK CALCULATION
    # ========================================================

    def calculate_risk(
        self,
        prediction,
        confidence
    ):

        if prediction == "REAL":

            return "LOW"

        if confidence < 70:

            return "MEDIUM"

        if confidence <= 90:

            return "HIGH"

        return "CRITICAL"


    # ========================================================
    # START DETECTION
    # ========================================================

    def start_detection(self):

        if self.is_detecting:

            return

        self.is_detecting = True

        self.detect_button.config(
            state="disabled",
            text="DETECTING..."
        )

        thread = threading.Thread(
            target=self.detection_worker,
            daemon=True
        )

        thread.start()


    # ========================================================
    # DETECTION WORKER
    # ========================================================

    def detection_worker(self):

        try:

            self.record_voice()

            prediction, confidence = (
                self.predict_voice()
            )

            risk = self.calculate_risk(
                prediction,
                confidence
            )

            self.save_detection_history(
                prediction,
                confidence
            )

            event_id = None

            try:

                event_id = (
                    create_security_event(
                        prediction,
                        confidence
                    )
                )

            except Exception:

                event_id = "--"


            self.root.after(
                0,
                lambda: self.update_detection_display(
                    prediction,
                    confidence,
                    risk,
                    event_id
                )
            )

        except Exception as error:

            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Detection Error",
                    str(error)
                )
            )

            self.root.after(
                0,
                lambda: self.status_label.config(
                    text="Detection failed."
                )
            )

        finally:

            self.root.after(
                0,
                self.finish_detection
            )


    # ========================================================
    # UPDATE DETECTION DISPLAY
    # ========================================================

    def update_detection_display(
        self,
        prediction,
        confidence,
        risk,
        event_id
    ):

        self.prediction_label.config(
            text=prediction
        )

        self.confidence_label.config(
            text=f"Confidence: {confidence:.2f}%"
        )

        self.risk_label.config(
            text=f"Detection Risk: {risk}"
        )

        if prediction == "REAL":

            self.prediction_label.config(
                fg="#48e08a"
            )

        else:

            self.prediction_label.config(
                fg="#ff6b6b"
            )


        if risk == "LOW":

            self.risk_label.config(
                fg="#48e08a"
            )

        elif risk == "MEDIUM":

            self.risk_label.config(
                fg="#f6c945"
            )

        elif risk == "HIGH":

            self.risk_label.config(
                fg="#ff9f43"
            )

        else:

            self.risk_label.config(
                fg="#ff6b6b"
            )


        if event_id:

            self.event_id_label.config(
                text=f"Latest Event: {event_id}"
            )

        self.status_label.config(
            text=(
                f"Detection completed: "
                f"{prediction} "
                f"({confidence:.2f}%)"
            )
        )

        self.refresh_dashboard()


    # ========================================================
    # FINISH DETECTION
    # ========================================================

    def finish_detection(self):

        self.is_detecting = False

        self.detect_button.config(
            state="normal",
            text="START VOICE DETECTION"
        )


    # ========================================================
    # READ SECURITY EVENTS
    # ========================================================

    def read_security_events(self):

        events = []

        if not os.path.exists(
            SECURITY_LOG_FILE
        ):

            return events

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

                    events.append(
                        row
                    )

        except Exception:

            pass

        return events


    # ========================================================
    # THREAT ANALYSIS
    # ========================================================

    def analyze_threats(
        self,
        events
    ):

        if not events:

            return {
                "status": "NO DATA",
                "ai_events": 0,
                "high_confidence": 0,
                "critical": 0,
                "synthetic_last_three": 0,
                "latest": None,
                "assessment": (
                    "No security events available."
                ),
                "recommendation": (
                    "Run a voice detection test "
                    "to generate security intelligence."
                )
            }


        ai_events = 0

        high_confidence = 0

        critical = 0

        synthetic_last_three = 0


        for event in events:

            prediction = (
                event.get(
                    "prediction",
                    ""
                ).upper()
            )

            try:

                confidence = float(
                    event.get(
                        "confidence",
                        "0"
                    ).replace(
                        "%",
                        ""
                    )
                )

            except Exception:

                confidence = 0


            risk = (
                event.get(
                    "risk_level",
                    ""
                ).upper()
            )

            if prediction == "SYNTHETIC":

                ai_events += 1

                if confidence >= 90:

                    high_confidence += 1

            if risk == "CRITICAL":

                critical += 1


        for event in events[-3:]:

            if (
                event.get(
                    "prediction",
                    ""
                ).upper()
                == "SYNTHETIC"
            ):

                synthetic_last_three += 1


        latest = events[-1]

        latest_prediction = (
            latest.get(
                "prediction",
                ""
            ).upper()
        )

        try:

            latest_confidence = float(
                latest.get(
                    "confidence",
                    "0"
                ).replace(
                    "%",
                    ""
                )
            )

        except Exception:

            latest_confidence = 0


        latest_risk = (
            latest.get(
                "risk_level",
                ""
            ).upper()
        )


        if (
            latest_prediction == "SYNTHETIC"
            and latest_confidence >= 90
        ):

            status = "CRITICAL"

            assessment = (
                "High-confidence synthetic "
                "voice detected in the latest event."
            )

            recommendation = (
                "Verify the voice source and identity "
                "using an independent authentication method."
            )

        elif (
            latest_prediction == "SYNTHETIC"
            and latest_confidence >= 70
        ):

            status = "HIGH"

            assessment = (
                "Synthetic voice detected with "
                "significant confidence."
            )

            recommendation = (
                "Investigate the source and consider "
                "additional identity verification."
            )

        elif latest_prediction == "SYNTHETIC":

            status = "MEDIUM"

            assessment = (
                "Synthetic voice indication detected "
                "with moderate confidence."
            )

            recommendation = (
                "Monitor the event and consider "
                "additional verification."
            )

        else:

            status = "NORMAL"

            assessment = (
                "Latest voice was classified as REAL."
            )

            recommendation = (
                "Continue normal monitoring."
            )


        return {
            "status": status,
            "ai_events": ai_events,
            "high_confidence": high_confidence,
            "critical": critical,
            "synthetic_last_three": synthetic_last_three,
            "latest": latest,
            "assessment": assessment,
            "recommendation": recommendation
        }


    # ========================================================
    # REFRESH DASHBOARD
    # ========================================================

    def refresh_dashboard(self):

        events = self.read_security_events()

        self.update_statistics(
            events
        )

        self.update_threat_intelligence(
            events
        )

        self.update_event_history(
            events
        )

        self.update_attack_resistance()


    # ========================================================
    # STATISTICS
    # ========================================================

    def update_statistics(
        self,
        events
    ):

        total = len(
            events
        )

        real_count = 0

        synthetic_count = 0

        medium = 0

        high = 0

        critical = 0

        confidence_values = []


        for event in events:

            prediction = (
                event.get(
                    "prediction",
                    ""
                ).upper()
            )

            risk = (
                event.get(
                    "risk_level",
                    ""
                ).upper()
            )

            try:

                confidence = float(
                    event.get(
                        "confidence",
                        "0"
                    ).replace(
                        "%",
                        ""
                    )
                )

                confidence_values.append(
                    confidence
                )

            except Exception:

                confidence = 0


            if prediction == "REAL":

                real_count += 1

            elif prediction == "SYNTHETIC":

                synthetic_count += 1


            if risk == "MEDIUM":

                medium += 1

            elif risk == "HIGH":

                high += 1

            elif risk == "CRITICAL":

                critical += 1


        if total > 0:

            real_percentage = (
                real_count / total
            ) * 100

            synthetic_percentage = (
                synthetic_count / total
            ) * 100

        else:

            real_percentage = 0

            synthetic_percentage = 0


        if confidence_values:

            average_confidence = (
                sum(confidence_values)
                / len(confidence_values)
            )

        else:

            average_confidence = 0


        text = (
            f"Total Events       : {total}\n"
            f"REAL               : {real_count} "
            f"({real_percentage:.2f}%)\n"
            f"SYNTHETIC          : {synthetic_count} "
            f"({synthetic_percentage:.2f}%)\n\n"
            f"MEDIUM Risk        : {medium}\n"
            f"HIGH Risk          : {high}\n"
            f"CRITICAL Risk      : {critical}\n\n"
            f"Avg Confidence     : "
            f"{average_confidence:.2f}%"
        )

        self.statistics_label.config(
            text=text
        )


    # ========================================================
    # THREAT INTELLIGENCE DISPLAY
    # ========================================================

    def update_threat_intelligence(
        self,
        events
    ):

        analysis = self.analyze_threats(
            events
        )

        status = analysis[
            "status"
        ]

        self.threat_status_label.config(
            text=status
        )


        if status == "CRITICAL":

            self.threat_status_label.config(
                fg="#ff4d4d"
            )

        elif status == "HIGH":

            self.threat_status_label.config(
                fg="#ff9f43"
            )

        elif status == "MEDIUM":

            self.threat_status_label.config(
                fg="#f6c945"
            )

        elif status == "NORMAL":

            self.threat_status_label.config(
                fg="#48e08a"
            )

        else:

            self.threat_status_label.config(
                fg="#9fb3c8"
            )


        stats_text = (
            f"AI Events: "
            f"{analysis['ai_events']}\n"
            f"High Confidence AI: "
            f"{analysis['high_confidence']}\n"
            f"Critical Events: "
            f"{analysis['critical']}\n"
            f"Synthetic in Last 3: "
            f"{analysis['synthetic_last_three']}"
        )

        self.threat_stats_label.config(
            text=stats_text
        )


        latest = analysis[
            "latest"
        ]

        if latest:

            event_id = latest.get(
                "event_id",
                "--"
            )

            self.event_id_label.config(
                text=f"Latest Event: {event_id}"
            )


        self.assessment_label.config(
            text=(
                "Assessment: "
                + analysis["assessment"]
            )
        )

        self.recommendation_label.config(
            text=(
                "Recommended Action: "
                + analysis["recommendation"]
            )
        )


    # ========================================================
    # EVENT TABLE
    # ========================================================

    def update_event_history(
        self,
        events
    ):

        for item in self.event_tree.get_children():

            self.event_tree.delete(
                item
            )


        for event in reversed(
            events
        ):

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


            self.event_tree.insert(
                "",
                "end",
                values=(
                    event_id,
                    date,
                    time,
                    prediction,
                    confidence,
                    risk
                )
            )


    # ========================================================
    # ATTACK RESISTANCE
    # ========================================================

    def update_attack_resistance(self):

        if not os.path.exists(
            ATTACK_REPORT_FILE
        ):

            self.attack_label.config(
                text=(
                    "Attack resistance report "
                    "not available yet."
                )
            )

            return


        try:

            with open(
                ATTACK_REPORT_FILE,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                rows = list(
                    csv.DictReader(
                        file
                    )
                )


            if not rows:

                self.attack_label.config(
                    text="No attack resistance data."
                )

                return


            total = len(
                rows
            )

            passed = 0

            failed = 0


            for row in rows:

                result = (
                    row.get(
                        "result",
                        ""
                    ).upper()
                )

                if result == "PASS":

                    passed += 1

                elif result == "FAIL":

                    failed += 1


            resistance = (
                passed / total
            ) * 100 if total else 0


            self.attack_label.config(
                text=(
                    f"Controlled Tests: {total}    "
                    f"Passed: {passed}    "
                    f"Failed: {failed}    "
                    f"Resistance: {resistance:.2f}%"
                )
            )

        except Exception:

            self.attack_label.config(
                text=(
                    "Unable to read attack "
                    "resistance report."
                )
            )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = VOICEDashboard(
        root
    )

    root.mainloop()