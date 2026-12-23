import os
import librosa
import numpy as np


# ==========================================
# PROJECT PATHS
# ==========================================

MODEL_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

PROJECT_DIR = os.path.dirname(
    MODEL_DIR
)

# Original dataset
DATASET_PATH = os.path.join(
    PROJECT_DIR,
    "dataset"
)

# Augmented training dataset
AUGMENTED_DATASET_PATH = os.path.join(
    PROJECT_DIR,
    "dataset_augmented"
)


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(file_path):
    """
    Extract normalized 64 MFCC features.
    Output shape: (64, 126)
    """

    # Load audio at 16 kHz
    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    target_samples = 16000 * 5
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    else:
        audio = audio[:target_samples]

    # Extract 64 MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=64
    )

    # --------------------------------------
    # Normalize MFCC
    # --------------------------------------

    mean = np.mean(mfcc)
    std = np.std(mfcc)

    if std > 0:

        mfcc = (
            mfcc - mean
        ) / std

    # --------------------------------------
    # Fixed number of frames
    # --------------------------------------

    target_frames = 126

    # Padding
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

    # Trimming
    elif mfcc.shape[1] > target_frames:

        mfcc = mfcc[
            :,
            :target_frames
        ]

    return mfcc


# ==========================================
# LOAD SPLIT
# ==========================================

def load_split(
    split_name,
    dataset_path
):

    split_path = os.path.join(
        dataset_path,
        split_name
    )

    features = []
    labels = []


    # ======================================
    # REAL
    # ======================================

    real_path = os.path.join(
        split_path,
        "real"
    )

    if not os.path.exists(real_path):

        print(
            "Folder not found:",
            real_path
        )

    else:

        real_files = sorted(
            [
                filename
                for filename in os.listdir(
                    real_path
                )
                if filename.lower().endswith(
                    ".wav"
                )
            ]
        )

        for filename in real_files:

            file_path = os.path.join(
                real_path,
                filename
            )

            try:

                feature = extract_features(
                    file_path
                )

                features.append(
                    feature
                )

                # 0 = REAL
                labels.append(0)

            except Exception as error:

                print(
                    "Error processing:",
                    file_path
                )

                print(error)


    # ======================================
    # SYNTHETIC
    # ======================================

    synthetic_path = os.path.join(
        split_path,
        "synthetic"
    )

    if not os.path.exists(
        synthetic_path
    ):

        print(
            "Folder not found:",
            synthetic_path
        )

    else:

        synthetic_files = sorted(
            [
                filename
                for filename in os.listdir(
                    synthetic_path
                )
                if filename.lower().endswith(
                    ".wav"
                )
            ]
        )

        for filename in synthetic_files:

            file_path = os.path.join(
                synthetic_path,
                filename
            )

            try:

                feature = extract_features(
                    file_path
                )

                features.append(
                    feature
                )

                # 1 = SYNTHETIC
                labels.append(1)

            except Exception as error:

                print(
                    "Error processing:",
                    file_path
                )

                print(error)


    # ======================================
    # CONVERT TO NUMPY
    # ======================================

    if len(features) == 0:

        return (
            np.empty(
                (0, 64, 126),
                dtype=np.float32
            ),
            np.empty(
                (0,),
                dtype=np.int64
            )
        )


    features = np.array(
        features,
        dtype=np.float32
    )

    labels = np.array(
        labels,
        dtype=np.int64
    )


    return features, labels


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("========================================")
    print("       VOICED FEATURE EXTRACTION")
    print("       EXPERIMENT 4")
    print("========================================")


    # ======================================
    # TRAINING
    # ======================================
    # IMPORTANT:
    # Training uses the AUGMENTED dataset.
    #
    # 12 original REAL
    # + 12 original SYNTHETIC
    # + 72 augmented
    # = 96 files

    print()
    print("Loading AUGMENTED training dataset...")

    X_train, y_train = load_split(
        "train",
        AUGMENTED_DATASET_PATH
    )


    # ======================================
    # VALIDATION
    # ======================================
    # Validation stays completely original.

    print()
    print("Loading ORIGINAL validation dataset...")

    X_validation, y_validation = load_split(
        "validation",
        DATASET_PATH
    )


    # ======================================
    # TEST
    # ======================================
    # Test stays completely original.
    #
    # We DO NOT augment test data.

    print()
    print("Loading ORIGINAL test dataset...")

    X_test, y_test = load_split(
        "test",
        DATASET_PATH
    )


    # ======================================
    # DISPLAY SHAPES
    # ======================================

    print()
    print("========================================")
    print("           DATASET SHAPES")
    print("========================================")

    print()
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


    # ======================================
    # LABEL INFORMATION
    # ======================================

    print()
    print("Labels:")
    print("0 = REAL")
    print("1 = SYNTHETIC")


    # ======================================
    # LABEL DISTRIBUTION
    # ======================================

    print()
    print("========================================")
    print("          LABEL DISTRIBUTION")
    print("========================================")

    print()
    print(
        "Training:",
        np.bincount(y_train)
    )

    print(
        "Validation:",
        np.bincount(y_validation)
    )

    print(
        "Testing:",
        np.bincount(y_test)
    )


    # ======================================
    # SAVE TRAINING FEATURES
    # ======================================

    np.save(
        os.path.join(
            MODEL_DIR,
            "X_train.npy"
        ),
        X_train
    )

    np.save(
        os.path.join(
            MODEL_DIR,
            "y_train.npy"
        ),
        y_train
    )


    # ======================================
    # SAVE VALIDATION FEATURES
    # ======================================

    np.save(
        os.path.join(
            MODEL_DIR,
            "X_validation.npy"
        ),
        X_validation
    )

    np.save(
        os.path.join(
            MODEL_DIR,
            "y_validation.npy"
        ),
        y_validation
    )


    # ======================================
    # SAVE TEST FEATURES
    # ======================================

    np.save(
        os.path.join(
            MODEL_DIR,
            "X_test.npy"
        ),
        X_test
    )

    np.save(
        os.path.join(
            MODEL_DIR,
            "y_test.npy"
        ),
        y_test
    )


    # ======================================
    # COMPLETED
    # ======================================

    print()
    print("========================================")
    print("FEATURE FILES SAVED SUCCESSFULLY!")
    print("========================================")

    print()
    print("Training features:")
    print(
        os.path.join(
            MODEL_DIR,
            "X_train.npy"
        )
    )

    print()
    print("Validation features:")
    print(
        os.path.join(
            MODEL_DIR,
            "X_validation.npy"
        )
    )

    print()
    print("Test features:")
    print(
        os.path.join(
            MODEL_DIR,
            "X_test.npy"
        )
    )

    print()
    print("========================================")