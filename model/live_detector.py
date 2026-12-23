import os
import csv
from datetime import datetime

import torch
import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from classifier import VoiceClassifier


# ==========================================
# PROJECT PATHS
# ==========================================

MODEL_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    MODEL_DIR
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "voice_model.pth"
)

RECORDING_PATH = os.path.join(
    PROJECT_DIR,
    "live_voice.wav"
)

HISTORY_PATH = os.path.join(
    PROJECT_DIR,
    "detection_history.csv"
)


# ==========================================
# RECORDING SETTINGS
# ==========================================

SAMPLE_RATE = 16000
RECORDING_SECONDS = 5


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    if audio.size == 0:
        raise ValueError("The recording contains no audio")

    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms < 0.01:
        raise ValueError("The recording is too quiet or silent")

    target_samples = 16000 * 5
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    else:
        audio = audio[:target_samples]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=64
    )

    mean = np.mean(mfcc)
    std = np.std(mfcc)

    if std > 0:

        mfcc = (
            mfcc - mean
        ) / std

    target_frames = 126

    if mfcc.shape[1] < target_frames:

        pad_width = (
            target_frames
            - mfcc.shape[1]
        )

        mfcc = np.pad(
            mfcc,
            (
                (0, 0),
                (0, pad_width)
            ),
            mode="constant"
        )

    elif mfcc.shape[1] > target_frames:

        mfcc = mfcc[
            :,
            :target_frames
        ]

    return mfcc


# ==========================================
# RECORD AUDIO
# ==========================================

def record_voice():

    print()
    print("========================================")
    print("          VOICED LIVE RECORDING")
    print("========================================")

    print()
    print(
        f"Recording for {RECORDING_SECONDS} seconds..."
    )

    print()
    print("Speak now!")
    print()

    try:

        audio = sd.rec(
            int(
                RECORDING_SECONDS
                * SAMPLE_RATE
            ),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = audio.flatten()

        sf.write(
            RECORDING_PATH,
            audio,
            SAMPLE_RATE
        )

        print()
        print("Recording completed.")

        print(
            "Saved as:",
            RECORDING_PATH
        )

        return True

    except Exception as error:

        print()
        print("ERROR while recording:")
        print(error)

        return False


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    model = VoiceClassifier()

    if not os.path.exists(
        MODEL_PATH
    ):

        print()
        print("ERROR:")
        print(
            "Model file not found:"
        )
        print(MODEL_PATH)

        return None

    try:

        model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=torch.device("cpu")
            )
        )

        model.eval()

        return model

    except Exception as error:

        print()
        print("ERROR while loading model:")
        print(error)

        return None


# ==========================================
# SAVE DETECTION HISTORY
# ==========================================

def save_detection_history(
    prediction,
    confidence
):

    file_exists = os.path.exists(
        HISTORY_PATH
    )

    current_time = datetime.now()

    date_value = current_time.strftime(
        "%Y-%m-%d"
    )

    time_value = current_time.strftime(
        "%H:%M:%S"
    )

    recording_name = os.path.basename(
        RECORDING_PATH
    )

    try:

        with open(
            HISTORY_PATH,
            "a",
            newline="",
            encoding="utf-8"
        ) as history_file:

            writer = csv.writer(
                history_file
            )

            if not file_exists:

                writer.writerow(
                    [
                        "Date",
                        "Time",
                        "Recording",
                        "Prediction",
                        "Confidence"
                    ]
                )

            writer.writerow(
                [
                    date_value,
                    time_value,
                    recording_name,
                    prediction,
                    f"{confidence:.2f}%"
                ]
            )

        print()
        print(
            "Detection history saved."
        )

    except Exception as error:

        print()
        print(
            "WARNING: Could not save detection history."
        )

        print(error)


# ==========================================
# PREDICT VOICE
# ==========================================

def predict_voice(model):

    try:

        features = extract_features(
            RECORDING_PATH
        )

        print()
        print(
            "Feature shape:",
            features.shape
        )

        input_tensor = torch.tensor(
            features,
            dtype=torch.float32
        )

        input_tensor = input_tensor.unsqueeze(0)

        input_tensor = input_tensor.unsqueeze(1)

        print(
            "Input tensor:",
            input_tensor.shape
        )

        with torch.no_grad():

            output = model(
                input_tensor
            )

            output = output.squeeze()

            probability = torch.sigmoid(
                output
            ).item()

        if probability >= 0.55:
            prediction = "SYNTHETIC"
            confidence = probability * 100
        elif probability <= 0.45:
            prediction = "REAL"
            confidence = (1 - probability) * 100
        else:
            prediction = "UNCERTAIN"
            confidence = max(probability, 1 - probability) * 100

        print()
        print("========================================")
        print("          VOICED RESULT")
        print("========================================")

        print()
        print(
            "Prediction :",
            prediction
        )

        print(
            f"Confidence : {confidence:.2f}%"
        )

        print()
        print("========================================")

        save_detection_history(
            prediction,
            confidence
        )

        return prediction, confidence

    except Exception as error:

        print()
        print("ERROR during prediction:")
        print(error)

        return None, None


# ==========================================
# RUN ONE DETECTION
# ==========================================

def run_detection(model, detection_number):

    print()
    print("########################################")
    print(
        f"       DETECTION SESSION #{detection_number}"
    )
    print("########################################")

    recording_success = record_voice()

    if not recording_success:

        return False

    prediction, confidence = predict_voice(
        model
    )

    if prediction is None:

        return False

    print()
    print("----------------------------------------")
    print("Detection completed.")
    print(
        f"Result: {prediction}"
    )
    print(
        f"Confidence: {confidence:.2f}%"
    )
    print("----------------------------------------")

    return True


# ==========================================
# ASK FOR ANOTHER DETECTION
# ==========================================

def ask_continue():

    while True:

        print()
        print(
            "Do you want to run another detection?"
        )

        choice = input(
            "Enter Y for Yes or N for No: "
        ).strip().lower()

        if choice == "y":

            return True

        if choice == "n":

            return False

        print()
        print(
            "Invalid choice."
        )

        print(
            "Please enter Y or N."
        )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("       VOICED LIVE DETECTOR")
    print("       STAGE 12")
    print("========================================")

    print()
    print("Current model:")
    print(MODEL_PATH)

    # --------------------------------------
    # Load trained model ONCE
    # --------------------------------------

    model = load_model()

    if model is None:

        print()
        print(
            "Live detection stopped."
        )

        raise SystemExit

    print()
    print(
        "Trained model loaded successfully."
    )

    # --------------------------------------
    # Continuous detection loop
    # --------------------------------------

    detection_number = 1

    while True:

        success = run_detection(
            model,
            detection_number
        )

        if not success:

            print()
            print(
                "Detection failed."
            )

            break

        continue_detection = ask_continue()

        if not continue_detection:

            break

        detection_number += 1

    # --------------------------------------
    # Final summary
    # --------------------------------------

    print()
    print("========================================")
    print("       VOICED SESSION COMPLETED")
    print("========================================")

    print()
    print(
        "Total detections:",
        detection_number
    )

    print(
        "History file:",
        HISTORY_PATH
    )

    print()
    print(
        "Thank you for using VOICED."
    )

    print()
    print("========================================")