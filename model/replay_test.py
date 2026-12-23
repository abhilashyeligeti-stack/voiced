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
    "ai_source.wav"
)

REPLAY_PATH = os.path.join(
    REPLAY_DIR,
    "replay_recorded.wav"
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

    # --------------------------------------
    # Fixed frame size
    # --------------------------------------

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
# REPLAY RECORDING
# ==========================================

def record_replay():

    print()
    print("========================================")
    print("         REPLAY ATTACK TEST")
    print("========================================")

    if not os.path.exists(SOURCE_PATH):

        print()
        print("ERROR:")
        print("AI source file not found.")

        print()
        print("Expected file:")
        print(SOURCE_PATH)

        return False

    print()
    print("AI source:")
    print(SOURCE_PATH)

    # --------------------------------------
    # Load AI-generated source
    # --------------------------------------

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
    print("Playing AI voice through speaker...")
    print("Recording through microphone...")
    print()

    try:

        # ----------------------------------
        # Play speaker + record microphone
        # simultaneously
        # ----------------------------------

        recorded_audio = sd.playrec(
            audio,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

    except Exception as error:

        print()
        print("ERROR during replay recording:")
        print(error)

        print()
        print("Check that your microphone and")
        print("speaker are available.")

        return False

    recorded_audio = recorded_audio.flatten()

    # --------------------------------------
    # Save replay recording
    # --------------------------------------

    sf.write(
        REPLAY_PATH,
        recorded_audio,
        SAMPLE_RATE
    )

    print()
    print("Replay recording completed.")

    print()
    print("Saved replay recording:")
    print(REPLAY_PATH)

    return True


# ==========================================
# PREDICT REPLAY RECORDING
# ==========================================

def predict_replay(model):

    print()
    print("========================================")
    print("       ANALYZING REPLAY RECORDING")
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

        # ----------------------------------
        # Classification
        # ----------------------------------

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
        print("         REPLAY TEST RESULT")
        print("========================================")

        print()
        print(
            "Source type : AI GENERATED"
        )

        print(
            "Attack type : REPLAY"
        )

        print()
        print(
            "Prediction  :",
            prediction
        )

        print(
            f"Confidence  : {confidence:.2f}%"
        )

        print()

        if prediction == "SYNTHETIC":

            print(
                "RESULT      : REPLAY DETECTED"
            )

        else:

            print(
                "RESULT      : REPLAY BYPASSED"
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
    print("       EXPERIMENT 7 - REPLAY")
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

    # --------------------------------------
    # Load model
    # --------------------------------------

    model = load_model()

    if model is None:

        raise SystemExit

    # --------------------------------------
    # Record replay
    # --------------------------------------

    success = record_replay()

    if not success:

        print()
        print("Replay test stopped.")

        raise SystemExit

    # --------------------------------------
    # Analyze replay
    # --------------------------------------

    predict_replay(
        model
    )

    print()
    print("========================================")
    print("      VOICED REPLAY TEST COMPLETE")
    print("========================================")