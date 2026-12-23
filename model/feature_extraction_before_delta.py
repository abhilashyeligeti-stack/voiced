import os
import librosa
import numpy as np


# Dataset is inside the voiced folder
DATASET_PATH = "dataset"


def extract_features(file_path):
    """
    Extract normalized MFCC features from a WAV file.
    """

    # Load audio as mono at 16 kHz
    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    # Extract 64 MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=64
    )

    # Normalize MFCC features for this recording
    mean = np.mean(mfcc)
    std = np.std(mfcc)

    if std > 0:
        mfcc = (mfcc - mean) / std

    # Make every audio file have the same number of frames
    target_frames = 126

    if mfcc.shape[1] < target_frames:

        pad_width = target_frames - mfcc.shape[1]

        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, pad_width)),
            mode="constant"
        )

    elif mfcc.shape[1] > target_frames:

        mfcc = mfcc[:, :target_frames]

    return mfcc


def load_split(split_name):
    """
    Load real and synthetic audio
    from train, validation or test.
    """

    split_path = os.path.join(
        DATASET_PATH,
        split_name
    )

    X = []
    y = []

    # 0 = REAL
    # 1 = SYNTHETIC

    classes = {
        "real": 0,
        "synthetic": 1
    }

    for class_name, label in classes.items():

        class_path = os.path.join(
            split_path,
            class_name
        )

        if not os.path.exists(class_path):

            print(
                f"Folder not found: {class_path}"
            )

            continue

        for filename in os.listdir(class_path):

            if filename.lower().endswith(".wav"):

                file_path = os.path.join(
                    class_path,
                    filename
                )

                try:

                    features = extract_features(
                        file_path
                    )

                    X.append(features)
                    y.append(label)

                    print(
                        f"Loaded: "
                        f"{split_name}/"
                        f"{class_name}/"
                        f"{filename}"
                    )

                except Exception as e:

                    print(
                        f"Error processing "
                        f"{filename}: {e}"
                    )

    return np.array(X), np.array(y)


if __name__ == "__main__":

    print("=" * 40)
    print("       VOICED FEATURE EXTRACTION")
    print("=" * 40)

    # Load training data
    X_train, y_train = load_split("train")

    # Load validation data
    X_validation, y_validation = load_split(
        "validation"
    )

    # Load testing data
    X_test, y_test = load_split("test")

    print("\n========================================")
    print("FEATURE EXTRACTION COMPLETED")
    print("========================================")

    print(
        "Training:",
        X_train.shape,
        y_train.shape
    )

    print(
        "Validation:",
        X_validation.shape,
        y_validation.shape
    )

    print(
        "Testing:",
        X_test.shape,
        y_test.shape
    )

    print("\nLabels:")
    print("0 = REAL")
    print("1 = SYNTHETIC")

    # -----------------------------------
    # SAVE FEATURES
    # -----------------------------------

    model_folder = "model"

    os.makedirs(
        model_folder,
        exist_ok=True
    )

    np.save(
        "model/X_train.npy",
        X_train
    )

    np.save(
        "model/y_train.npy",
        y_train
    )

    np.save(
        "model/X_validation.npy",
        X_validation
    )

    np.save(
        "model/y_validation.npy",
        y_validation
    )

    np.save(
        "model/X_test.npy",
        X_test
    )

    np.save(
        "model/y_test.npy",
        y_test
    )

    print("\n========================================")
    print("FEATURE FILES SAVED SUCCESSFULLY!")
    print("========================================")

    print("Saved:")
    print("model/X_train.npy")
    print("model/y_train.npy")
    print("model/X_validation.npy")
    print("model/y_validation.npy")
    print("model/X_test.npy")
    print("model/y_test.npy")