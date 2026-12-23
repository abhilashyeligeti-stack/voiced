import os
import librosa
import soundfile as sf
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

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "dataset"
)

AUGMENTED_DIR = os.path.join(
    PROJECT_DIR,
    "dataset_augmented"
)


# ==========================================
# SETTINGS
# ==========================================

SAMPLE_RATE = 44100


# ==========================================
# CREATE DIRECTORIES
# ==========================================

for split in ["train"]:

    for label in ["real", "synthetic"]:

        folder = os.path.join(
            AUGMENTED_DIR,
            split,
            label
        )

        os.makedirs(
            folder,
            exist_ok=True
        )


# ==========================================
# ADD SMALL AMOUNT OF NOISE
# ==========================================

def add_noise(audio):
    noise_level = np.random.uniform(0.001, 0.008)

    noise = np.random.normal(
        0,
        noise_level,
        len(audio)
    )

    return audio + noise


# ==========================================
# TIME SHIFT
# ==========================================

def time_shift(audio):

    shift = np.random.randint(
        -int(0.15 * len(audio)),
        int(0.15 * len(audio))
    )

    return np.roll(
        audio,
        shift
    )


# ==========================================
# VOLUME CHANGE
# ==========================================

def change_volume(audio):

    factor = np.random.uniform(
        0.85,
        1.15
    )

    return audio * factor


def pitch_shift(audio, sr):
    try:
        import librosa

        semitones = np.random.uniform(-1.5, 1.5)
        return librosa.effects.pitch_shift(
            y=audio,
            sr=sr,
            n_steps=semitones
        )
    except Exception:
        return audio


# ==========================================
# PROCESS DATASET
# ==========================================

print("========================================")
print("       VOICED DATA AUGMENTATION")
print("========================================")


total_original = 0
total_augmented = 0


train_path = os.path.join(
    DATASET_DIR,
    "train"
)


for label in ["real", "synthetic"]:

    source_folder = os.path.join(
        train_path,
        label
    )

    output_folder = os.path.join(
        AUGMENTED_DIR,
        "train",
        label
    )


    if not os.path.exists(
        source_folder
    ):

        print(
            "Folder not found:",
            source_folder
        )

        continue


    files = sorted(
        [
            f
            for f in os.listdir(
                source_folder
            )
            if f.lower().endswith(".wav")
        ]
    )


    print()
    print(
        label.upper(),
        "files:",
        len(files)
    )


    for filename in files:

        source_file = os.path.join(
            source_folder,
            filename
        )


        # ----------------------------------
        # Copy original
        # ----------------------------------

        audio, sr = librosa.load(
            source_file,
            sr=SAMPLE_RATE,
            mono=True
        )


        original_name = (
            "original_"
            + filename
        )


        original_path = os.path.join(
            output_folder,
            original_name
        )


        sf.write(
            original_path,
            audio,
            sr
        )


        total_original += 1


        # ----------------------------------
        # Augmentation 1: noise
        # ----------------------------------

        noisy_audio = add_noise(
            audio
        )


        noisy_name = (
            "noise_"
            + filename
        )


        sf.write(
            os.path.join(
                output_folder,
                noisy_name
            ),
            noisy_audio,
            sr
        )


        total_augmented += 1


        # ----------------------------------
        # Augmentation 2: time shift
        # ----------------------------------

        shifted_audio = time_shift(
            audio
        )


        shifted_name = (
            "shift_"
            + filename
        )


        sf.write(
            os.path.join(
                output_folder,
                shifted_name
            ),
            shifted_audio,
            sr
        )


        total_augmented += 1


        # ----------------------------------
        # Augmentation 3: volume
        # ----------------------------------

        volume_audio = change_volume(
            audio
        )


        volume_name = (
            "volume_"
            + filename
        )


        sf.write(
            os.path.join(
                output_folder,
                volume_name
            ),
            volume_audio,
            sr
        )

        total_augmented += 1


        # ----------------------------------
        # Augmentation 4: pitch shift
        # ----------------------------------

        pitch_audio = pitch_shift(
            audio,
            sr
        )

        pitch_name = (
            "pitch_"
            + filename
        )

        sf.write(
            os.path.join(
                output_folder,
                pitch_name
            ),
            pitch_audio,
            sr
        )

        total_augmented += 1


# ==========================================
# SUMMARY
# ==========================================

print()
print("========================================")
print("       AUGMENTATION COMPLETED")
print("========================================")

print()
print(
    "Original training files:",
    total_original
)

print(
    "Generated augmented files:",
    total_augmented
)

print(
    "Total training files:",
    total_original + total_augmented
)

print()
print("Saved inside:")

print(
    AUGMENTED_DIR
)

print()
print("========================================")