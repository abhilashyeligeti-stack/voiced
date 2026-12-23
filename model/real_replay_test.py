import os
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

REPLAY_DIR = os.path.join(
    PROJECT_DIR,
    "robustness",
    "replay"
)

SOURCE_PATH = os.path.join(
    REPLAY_DIR,
    "real_source.wav"
)

REPLAY_PATH = os.path.join(
    REPLAY_DIR,
    "real_replay_recorded.wav"
)


# ==========================================
# AUDIO SETTINGS
# ==========================================

SAMPLE_RATE = 16000
TARGET_FRAMES = 126


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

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

    if mfcc.shape[1] < TARGET_FRAMES:

        pad_width = (
            TARGET_FRAMES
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

    elif mfcc.shape[1] > TARGET_FRAMES:

        mfcc = mfcc[
            :,
            :TARGET_FRAMES
        ]

    return mfcc


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    print()
    print("Loading VOICED model...")

    if not os.path.exists(MODEL_PATH):

        print()
        print("ERROR: Model not found.")
        print(MODEL_PATH)

        return None

    model = VoiceClassifier()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    print("Model loaded successfully.")

    return model


# ==========================================
# RECORD REAL VOICE REPLAY
# ==========================================

def record_replay():

    print()
    print("========================================")
    print("       REAL VOICE REPLAY TEST")
    print("========================================")

    if not os.path.exists(SOURCE_PATH):

        print()
        print("ERROR:")
        print("Real source file not found.")

        print()
        print("Expected:")
        print(SOURCE_PATH)

        return False

    print()
    print("Real source:")
    print(SOURCE_PATH)

    audio, source_rate = librosa.load(
        SOURCE_PATH,
        sr=SAMPLE_RATE,
        mono=True
    )

    duration = (
        len(audio)
        / SAMPLE_RATE
    )

    print()
    print(
        f"Source duration: {duration:.2f} seconds"
    )

    print()
    print("IMPORTANT:")
    print("----------------------------------------")
    print("1. Use your laptop/external SPEAKER.")
    print("2. Do NOT use headphones.")
    print("3. Keep microphone enabled.")
    print("4. Keep speaker volume moderate.")
    print("----------------------------------------")

    print()
    input(
        "Press ENTER when ready to start replay..."
    )

    print()
    print("Playing REAL voice through speaker...")
    print("Recording through microphone...")
    print()

    try:

        recorded_audio = sd.playrec(
            audio,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

    except Exception as error:

        print()
        print("ERROR during recording:")
        print(error)

        return False

    recorded_audio = recorded_audio.flatten()

    sf.write(
        REPLAY_PATH,
        recorded_audio,
        SAMPLE_RATE
    )

    print()
    print("Replay recording completed.")

    print()
    print("Saved as:")
    print(REPLAY_PATH)

    return True


# ==========================================
# PREDICT REAL REPLAY
# ==========================================

def predict_replay(model):

    print()
    print("========================================")
    print("       ANALYZING REAL REPLAY")
    print("========================================")

    if not os.path.exists(REPLAY_PATH):

        print()
        print("ERROR: Replay recording not found.")

        return

    try:

        features = extract_features(
            REPLAY_PATH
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

        input_tensor = (
            input_tensor
            .unsqueeze(0)
            .unsqueeze(1)
        )

        print(
            "Input tensor:",
            input_tensor.shape
        )

        with torch.no_grad():

            output = model(
                input_tensor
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
                (1 - probability)
                * 100
            )

        print()
        print("========================================")
        print("       REAL REPLAY TEST RESULT")
        print("========================================")

        print()
        print("Source type : REAL HUMAN VOICE")
        print("Attack type : REPLAY")

        print()
        print(
            "Prediction  :",
            prediction
        )

        print(
            f"Confidence  : {confidence:.2f}%"
        )

        print()

        if prediction == "REAL":

            print(
                "RESULT      : REAL VOICE PRESERVED"
            )

        else:

            print(
                "RESULT      : FALSE POSITIVE"
            )

        print()
        print("========================================")

    except Exception as error:

        print()
        print("ERROR during prediction:")
        print(error)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("       VOICED ROBUSTNESS TEST")
    print("       EXPERIMENT 8 - REAL REPLAY")
    print("========================================")

    print()
    print("Model:")
    print(MODEL_PATH)

    print()
    print("Source:")
    print(SOURCE_PATH)

    print()
    print("Output:")
    print(REPLAY_PATH)

    model = load_model()

    if model is None:

        raise SystemExit

    success = record_replay()

    if not success:

        print()
        print("Real replay test stopped.")

        raise SystemExit

    predict_replay(
        model
    )

    print()
    print("========================================")
    print("    EXPERIMENT 8 COMPLETE")
    print("========================================")