import os
import sys
import csv

import numpy as np
import librosa
import torch


# ============================================================
# VOICED ATTACK RESISTANCE TESTER
# STAGE 15.4
# ============================================================


SECURITY_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    SECURITY_DIR
)

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "model"
)

ROBUSTNESS_DIR = os.path.join(
    PROJECT_DIR,
    "robustness"
)

REPLAY_DIR = os.path.join(
    ROBUSTNESS_DIR,
    "replay"
)

MODEL_FILE = os.path.join(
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

REPORT_FILE = os.path.join(
    SECURITY_DIR,
    "attack_resistance_report.csv"
)


# ============================================================
# IMPORT CNN CLASSIFIER
# ============================================================


if MODEL_DIR not in sys.path:

    sys.path.insert(
        0,
        MODEL_DIR
    )


from classifier import VoiceClassifier


# ============================================================
# LOAD MODEL
# ============================================================


def load_model():

    model = VoiceClassifier()

    model.load_state_dict(
        torch.load(
            MODEL_FILE,
            map_location="cpu"
        )
    )

    model.eval()

    return model


# ============================================================
# FEATURE EXTRACTION
# SAME PIPELINE USED DURING TRAINING
# ============================================================


def extract_features(audio):

    sample_rate = 16000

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

    return mfcc.astype(
        np.float32
    )


# ============================================================
# PREDICTION
# ============================================================


def predict_audio(
    model,
    audio
):

    features = extract_features(
        audio
    )

    tensor = torch.tensor(
        features,
        dtype=torch.float32
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.unsqueeze(
        0
    )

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


# ============================================================
# LOAD AUDIO
# ============================================================


def load_audio(
    file_path
):

    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    return audio


# ============================================================
# ATTACK 1 — CLEAN
# ============================================================


def clean_attack(audio):

    return audio.copy()


# ============================================================
# ATTACK 2 — GAUSSIAN NOISE
# ============================================================


def noise_attack(
    audio,
    noise_level=0.02
):

    rng = np.random.default_rng(
        seed=42
    )

    noise = rng.normal(
        0,
        noise_level,
        size=audio.shape
    )

    noisy_audio = (
        audio + noise
    )

    noisy_audio = np.clip(
        noisy_audio,
        -1.0,
        1.0
    )

    return noisy_audio.astype(
        np.float32
    )


# ============================================================
# ATTACK 3 — 8 kHz COMPRESSION
# ============================================================


def compression_attack(
    audio
):

    compressed, _ = librosa.load(
        AI_SOURCE,
        sr=8000,
        mono=True
    )

    return compressed.astype(
        np.float32
    )


# ============================================================
# CORRECT COMPRESSION FOR ANY SOURCE
# ============================================================


def compression_attack_audio(
    audio
):

    compressed = librosa.resample(
        audio,
        orig_sr=16000,
        target_sr=8000
    )

    compressed = compressed.astype(
        np.float32
    )

    return compressed


# ============================================================
# RUN ONE TEST
# ============================================================


def run_test(
    model,
    source_type,
    attack_name,
    audio
):

    prediction, confidence = predict_audio(
        model,
        audio
    )


    if source_type == "REAL":

        expected = "REAL"

    else:

        expected = "SYNTHETIC"


    if prediction == expected:

        result = "PASS"

    else:

        result = "FAIL"


    print(
        f"{source_type:<12}"
        f"{attack_name:<18}"
        f"{prediction:<13}"
        f"{confidence:>8.2f}%"
        f"    {result}"
    )


    return {

        "source": source_type,

        "attack": attack_name,

        "expected": expected,

        "prediction": prediction,

        "confidence":
            f"{confidence:.2f}",

        "result": result
    }


# ============================================================
# SAVE REPORT
# ============================================================


def save_report(
    results
):

    with open(
        REPORT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "source",
            "attack",
            "expected",
            "prediction",
            "confidence",
            "result"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            results
        )


# ============================================================
# SUMMARY
# ============================================================


def display_summary(
    results
):

    total = len(
        results
    )

    passed = sum(
        1
        for result in results
        if result["result"] == "PASS"
    )

    failed = (
        total - passed
    )


    if total > 0:

        resistance = (
            passed / total
        ) * 100

    else:

        resistance = 0


    print()

    print(
        "=" * 70
    )

    print(
        "              ATTACK RESISTANCE SUMMARY"
    )

    print(
        "=" * 70
    )

    print()

    print(
        f"Total Tests              : "
        f"{total}"
    )

    print(
        f"Passed                   : "
        f"{passed}"
    )

    print(
        f"Failed                   : "
        f"{failed}"
    )

    print()

    print(
        f"Attack Resistance       : "
        f"{resistance:.2f}%"
    )

    print()

    if failed == 0:

        print(
            "STATUS: ALL DIGITAL ATTACK TESTS PASSED"
        )

    else:

        print(
            "STATUS: SOME ATTACK TESTS FAILED"
        )

    print()

    print(
        "Note: This resistance percentage "
        "is based only on the controlled"
    )

    print(
        "tests executed by this script."
    )

    print()

    print(
        "Report saved to:"
    )

    print(
        REPORT_FILE
    )

    print()

    print(
        "=" * 70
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
        "              VOICED ATTACK RESISTANCE TEST"
    )

    print(
        "                         STAGE 15.4"
    )

    print(
        "=" * 70
    )

    print()

    # --------------------------------------------------------
    # CHECK MODEL
    # --------------------------------------------------------

    if not os.path.exists(
        MODEL_FILE
    ):

        print(
            "ERROR: Model file not found."
        )

        print(
            MODEL_FILE
        )

        return


    # --------------------------------------------------------
    # CHECK AUDIO SOURCES
    # --------------------------------------------------------

    if not os.path.exists(
        AI_SOURCE
    ):

        print(
            "ERROR: AI source not found."
        )

        print(
            AI_SOURCE
        )

        return


    if not os.path.exists(
        REAL_SOURCE
    ):

        print(
            "ERROR: REAL source not found."
        )

        print(
            REAL_SOURCE
        )

        return


    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print(
        "Loading VOICED CNN model..."
    )

    model = load_model()

    print(
        "Model loaded successfully."
    )

    print()


    # --------------------------------------------------------
    # LOAD SOURCES
    # --------------------------------------------------------

    print(
        "Loading AI source..."
    )

    ai_audio = load_audio(
        AI_SOURCE
    )


    print(
        "Loading REAL source..."
    )

    real_audio = load_audio(
        REAL_SOURCE
    )


    print()

    print(
        "Starting controlled attack tests..."
    )

    print()

    print(
        f"{'SOURCE':<12}"
        f"{'ATTACK':<18}"
        f"{'PREDICTION':<13}"
        f"{'CONFIDENCE':>10}"
        f"    RESULT"
    )

    print(
        "-" * 70
    )


    results = []


    # ========================================================
    # AI SOURCE TESTS
    # ========================================================


    results.append(
        run_test(
            model,
            "AI",
            "CLEAN",
            clean_attack(
                ai_audio
            )
        )
    )


    results.append(
        run_test(
            model,
            "AI",
            "NOISE",
            noise_attack(
                ai_audio
            )
        )
    )


    results.append(
        run_test(
            model,
            "AI",
            "8 kHz COMPRESSION",
            compression_attack_audio(
                ai_audio
            )
        )
    )


    # ========================================================
    # REAL SOURCE TESTS
    # ========================================================


    results.append(
        run_test(
            model,
            "REAL",
            "CLEAN",
            clean_attack(
                real_audio
            )
        )
    )


    results.append(
        run_test(
            model,
            "REAL",
            "NOISE",
            noise_attack(
                real_audio
            )
        )
    )


    results.append(
        run_test(
            model,
            "REAL",
            "8 kHz COMPRESSION",
            compression_attack_audio(
                real_audio
            )
        )
    )


    # ========================================================
    # SAVE REPORT
    # ========================================================


    save_report(
        results
    )


    # ========================================================
    # DISPLAY SUMMARY
    # ========================================================


    display_summary(
        results
    )


# ============================================================
# PROGRAM START
# ============================================================


if __name__ == "__main__":

    main()