import os
import torch
import librosa
import numpy as np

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

EVALUATION_PATH = os.path.join(
    PROJECT_DIR,
    "evaluation"
)


# ==========================================
# SETTINGS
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

    target_samples = SAMPLE_RATE * 5
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    else:
        audio = audio[:target_samples]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=64
    )

    # --------------------------------------
    # NORMALIZATION
    # --------------------------------------

    mean = np.mean(mfcc)
    std = np.std(mfcc)

    if std > 0:

        mfcc = (
            mfcc - mean
        ) / std

    # --------------------------------------
    # FIXED FRAME SIZE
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
    print("Loading trained model...")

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
# PREDICT SINGLE FILE
# ==========================================

def predict_file(
    model,
    file_path
):

    try:

        features = extract_features(
            file_path
        )

        input_tensor = torch.tensor(
            features,
            dtype=torch.float32
        )

        input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.unsqueeze(1)

        with torch.no_grad():

            output = model(
                input_tensor
            )

            probability = torch.sigmoid(
                output
            ).item()

        if probability >= 0.5:

            prediction = 1

            confidence = (
                probability * 100
            )

        else:

            prediction = 0

            confidence = (
                (1 - probability)
                * 100
            )

        return prediction, confidence

    except Exception as error:

        print()
        print("ERROR processing:")
        print(file_path)
        print(error)

        return None, None


# ==========================================
# GET WAV FILES
# ==========================================

def get_wav_files(folder_path):

    if not os.path.exists(folder_path):

        return []

    files = sorted(
        [
            filename
            for filename in os.listdir(
                folder_path
            )
            if filename.lower().endswith(".wav")
        ]
    )

    return files


# ==========================================
# MAIN EVALUATION
# ==========================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("        VOICED EVALUATION SYSTEM")
    print("========================================")

    print()
    print("Model:")
    print(MODEL_PATH)

    print()
    print("Evaluation dataset:")
    print(EVALUATION_PATH)


    # ======================================
    # LOAD MODEL
    # ======================================

    model = load_model()

    if model is None:

        raise SystemExit


    # ======================================
    # EVALUATION FOLDERS
    # ======================================

    real_path = os.path.join(
        EVALUATION_PATH,
        "real"
    )

    synthetic_path = os.path.join(
        EVALUATION_PATH,
        "synthetic"
    )


    real_files = get_wav_files(
        real_path
    )

    synthetic_files = get_wav_files(
        synthetic_path
    )


    print()
    print("========================================")
    print("          EVALUATION DATA")
    print("========================================")

    print()
    print(
        "REAL files:",
        len(real_files)
    )

    print(
        "SYNTHETIC files:",
        len(synthetic_files)
    )


    total_files = (
        len(real_files)
        + len(synthetic_files)
    )


    if total_files == 0:

        print()
        print("No WAV files found.")

        print()
        print("Add files to:")

        print(real_path)
        print(synthetic_path)

        raise SystemExit


    # ======================================
    # RESULT STORAGE
    # ======================================

    y_true = []
    y_pred = []

    real_correct = 0
    real_wrong = 0

    synthetic_correct = 0
    synthetic_wrong = 0


    # ======================================
    # TEST REAL FILES
    # ======================================

    print()
    print("========================================")
    print("             REAL VOICES")
    print("========================================")

    for filename in real_files:

        file_path = os.path.join(
            real_path,
            filename
        )

        prediction, confidence = predict_file(
            model,
            file_path
        )

        if prediction is None:
            continue

        actual_label = 0

        y_true.append(
            actual_label
        )

        y_pred.append(
            prediction
        )

        if prediction == 0:

            result = "CORRECT"
            real_correct += 1

        else:

            result = "WRONG"
            real_wrong += 1


        prediction_name = (
            "REAL"
            if prediction == 0
            else "SYNTHETIC"
        )

        print()
        print(
            f"File       : {filename}"
        )

        print(
            f"Prediction : {prediction_name}"
        )

        print(
            f"Confidence : {confidence:.2f}%"
        )

        print(
            f"Result     : {result}"
        )


    # ======================================
    # TEST SYNTHETIC FILES
    # ======================================

    print()
    print("========================================")
    print("          SYNTHETIC VOICES")
    print("========================================")

    for filename in synthetic_files:

        file_path = os.path.join(
            synthetic_path,
            filename
        )

        prediction, confidence = predict_file(
            model,
            file_path
        )

        if prediction is None:
            continue

        actual_label = 1

        y_true.append(
            actual_label
        )

        y_pred.append(
            prediction
        )

        if prediction == 1:

            result = "CORRECT"
            synthetic_correct += 1

        else:

            result = "WRONG"
            synthetic_wrong += 1


        prediction_name = (
            "REAL"
            if prediction == 0
            else "SYNTHETIC"
        )

        print()
        print(
            f"File       : {filename}"
        )

        print(
            f"Prediction : {prediction_name}"
        )

        print(
            f"Confidence : {confidence:.2f}%"
        )

        print(
            f"Result     : {result}"
        )


    # ======================================
    # CALCULATE RESULTS
    # ======================================

    total_correct = (
        real_correct
        + synthetic_correct
    )

    total_wrong = (
        real_wrong
        + synthetic_wrong
    )

    evaluated_files = (
        total_correct
        + total_wrong
    )


    if evaluated_files > 0:

        accuracy = (
            total_correct
            / evaluated_files
            * 100
        )

    else:

        accuracy = 0


    # ======================================
    # CONFUSION MATRIX VALUES
    # ======================================

    true_real = real_correct

    false_real = synthetic_wrong

    false_synthetic = real_wrong

    true_synthetic = synthetic_correct


    # ======================================
    # PRECISION / RECALL / F1
    # ======================================

    if (
        true_synthetic
        + false_synthetic
    ) > 0:

        precision = (
            true_synthetic
            / (
                true_synthetic
                + false_synthetic
            )
        )

    else:

        precision = 0


    if (
        true_synthetic
        + false_real
    ) > 0:

        recall = (
            true_synthetic
            / (
                true_synthetic
                + false_real
            )
        )

    else:

        recall = 0


    if (
        precision
        + recall
    ) > 0:

        f1 = (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
        )

    else:

        f1 = 0


    # ======================================
    # FINAL RESULTS
    # ======================================

    print()
    print()
    print("========================================")
    print("          VOICED FINAL RESULTS")
    print("========================================")

    print()

    print(
        f"Total evaluated : {evaluated_files}"
    )

    print(
        f"Correct         : {total_correct}"
    )

    print(
        f"Wrong           : {total_wrong}"
    )

    print(
        f"Accuracy        : {accuracy:.2f}%"
    )

    print()
    print("----------------------------------------")

    print(
        f"REAL correct    : {real_correct}"
    )

    print(
        f"REAL wrong      : {real_wrong}"
    )

    print(
        f"SYNTHETIC correct : {synthetic_correct}"
    )

    print(
        f"SYNTHETIC wrong   : {synthetic_wrong}"
    )

    print()
    print("----------------------------------------")

    print(
        f"Precision       : {precision * 100:.2f}%"
    )

    print(
        f"Recall          : {recall * 100:.2f}%"
    )

    print(
        f"F1 Score        : {f1 * 100:.2f}%"
    )

    print()
    print("========================================")
    print("           CONFUSION MATRIX")
    print("========================================")

    print()
    print("                 Predicted")
    print("              REAL   SYNTHETIC")

    print(
        f"Actual REAL    {true_real:4d}      {false_synthetic:4d}"
    )

    print(
        f"Actual SYNTHETIC {false_real:4d}      {true_synthetic:4d}"
    )

    print()
    print("========================================")
    print("       VOICED EVALUATION COMPLETE")
    print("========================================")