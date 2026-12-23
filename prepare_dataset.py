import os
import shutil
from sklearn.model_selection import train_test_split

# Original folders
REAL_DIR = "dataset/real"
SYNTHETIC_DIR = "dataset/synthetic"

# Output folders
SPLITS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}


def get_wav_files(folder):
    return [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]


def create_folders():
    for split in SPLITS:
        for label in ["real", "synthetic"]:
            os.makedirs(
                os.path.join("dataset", split, label),
                exist_ok=True
            )


def split_files(files):
    train, temp = train_test_split(
        files,
        test_size=0.30,
        random_state=42
    )

    validation, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=42
    )

    return train, validation, test


def copy_files(files, source, destination):
    for file in files:
        src = os.path.join(source, file)
        dst = os.path.join(destination, file)
        shutil.copy2(src, dst)


def process_category(category, source_folder):
    files = get_wav_files(source_folder)

    print(f"\n{category.upper()} files found: {len(files)}")

    if len(files) < 4:
        print(f"Warning: very few {category} files!")

    train, validation, test = split_files(files)

    copy_files(
        train,
        source_folder,
        os.path.join("dataset", "train", category)
    )

    copy_files(
        validation,
        source_folder,
        os.path.join("dataset", "validation", category)
    )

    copy_files(
        test,
        source_folder,
        os.path.join("dataset", "test", category)
    )

    print(f"Train: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Test: {len(test)}")


# Main program
print("================================")
print("       VOICED DATASET PREP")
print("================================")

create_folders()

process_category("real", REAL_DIR)
process_category("synthetic", SYNTHETIC_DIR)

print("\nDataset splitting completed!")