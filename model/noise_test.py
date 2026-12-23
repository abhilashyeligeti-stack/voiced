import os
import sys
import numpy as np
import librosa
import soundfile as sf
import torch

# ============================================================
# PATH SETUP
# ============================================================

MODEL_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    MODEL_DIR
)

# Make sure Python can find classifier.py
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from classifier import VoiceClassifier


# ============================================================
# FILE PATHS
# ============================================================

REPLAY_DIR = os.path.join(
    PROJECT_DIR,
    "robustness",
    "replay"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "voice_model.pth"
)

AI_SOURCE = os.path.join(
    REPLAY_DIR,
    "ai_source.wav"
)

REAL_SOURCE = os.path.join(
    REPLAY_DIR,
    "real_source.wav"
)

AI_NOISY = os.path.join(
    REPLAY_DIR,
    "ai_noisy.wav"
)

REAL_NOISY = os.path.join(
    REPLAY_DIR,
    "real_noisy.wav"
)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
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


# ============================================================
# ADD NOISE
# ============================================================

def create_noisy_audio(
    input_file,
    output_file,
    noise_level=0.02
):

    audio, sample_rate = librosa.load(
        input_file,
        sr=16000,
        mono=True
    )

    noise = np.random.normal(
        0,
        noise_level,
        len(audio)
    )

    noisy_audio = (
        audio + noise
    )

    noisy_audio = np.clip(
        noisy_audio,
        -1.0,
        1.0
    )

    sf.write(
        output_file,
        noisy_audio,
        sample_rate
    )

    return output_file


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("========================================")
print("       VOICED NOISE ROBUSTNESS TEST")
print("========================================")

print()
print("Loading trained model...")

model = VoiceClassifier()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=torch.device("cpu")
    )
)

model.eval()

print("Model loaded successfully!")


# ============================================================
# PREDICTION
# ============================================================

def predict(file_path):

    features = extract_features(
        file_path
    )

    tensor = torch.tensor(
        features,
        dtype=torch.float32
    )

    tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)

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

    return prediction, confidence


# ============================================================
# CHECK SOURCE FILES
# ============================================================

print()
print("Checking source files...")

if not os.path.exists(AI_SOURCE):

    print()
    print("ERROR:")
    print("AI source file not found:")
    print(AI_SOURCE)
    sys.exit()

if not os.path.exists(REAL_SOURCE):

    print()
    print("ERROR:")
    print("REAL source file not found:")
    print(REAL_SOURCE)
    sys.exit()

print("AI source found!")
print("REAL source found!")


# ============================================================
# CREATE NOISY FILES
# ============================================================

NOISE_LEVEL = 0.02

print()
print("Creating noisy audio...")
print(
    "Noise level:",
    NOISE_LEVEL
)

create_noisy_audio(
    AI_SOURCE,
    AI_NOISY,
    NOISE_LEVEL
)

create_noisy_audio(
    REAL_SOURCE,
    REAL_NOISY,
    NOISE_LEVEL
)

print()
print("Noisy files created!")

print(
    "AI noisy:",
    AI_NOISY
)

print(
    "REAL noisy:",
    REAL_NOISY
)


# ============================================================
# TEST AI VOICE
# ============================================================

print()
print("========================================")
print("           AI NOISE TEST")
print("========================================")

ai_prediction, ai_confidence = predict(
    AI_NOISY
)

print()
print("Source: AI-generated voice")
print("Attack: Added Gaussian noise")
print(
    "Prediction:",
    ai_prediction
)

print(
    f"Confidence: {ai_confidence:.2f}%"
)

if ai_prediction == "SYNTHETIC":

    print(
        "Result: AI VOICE DETECTED"
    )

else:

    print(
        "Result: AI VOICE MISCLASSIFIED"
    )


# ============================================================
# TEST REAL VOICE
# ============================================================

print()
print("========================================")
print("          REAL NOISE TEST")
print("========================================")

real_prediction, real_confidence = predict(
    REAL_NOISY
)

print()
print("Source: REAL human voice")
print("Attack: Added Gaussian noise")
print(
    "Prediction:",
    real_prediction
)

print(
    f"Confidence: {real_confidence:.2f}%"
)

if real_prediction == "REAL":

    print(
        "Result: REAL VOICE PRESERVED"
    )

else:

    print(
        "Result: REAL VOICE MISCLASSIFIED"
    )


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("========================================")
print("        NOISE ROBUSTNESS SUMMARY")
print("========================================")

print()
print(
    f"AI noisy voice   : "
    f"{ai_prediction} "
    f"({ai_confidence:.2f}%)"
)

print(
    f"REAL noisy voice : "
    f"{real_prediction} "
    f"({real_confidence:.2f}%)"
)

correct = 0

if ai_prediction == "SYNTHETIC":
    correct += 1

if real_prediction == "REAL":
    correct += 1

accuracy = (
    correct / 2
) * 100

print()
print(
    f"Noise Test Accuracy: "
    f"{accuracy:.2f}%"
)

print()
print("========================================")
print("          TEST COMPLETED")
print("========================================")