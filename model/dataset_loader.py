import numpy as np


def load_dataset(split="train"):
    """
    Load saved VOICED features.

    split can be:
    train
    validation
    test
    """

    X = np.load(
        f"model/X_{split}.npy"
    )

    y = np.load(
        f"model/y_{split}.npy"
    )

    print(f"{split.capitalize()} dataset loaded!")
    print("Features:", X.shape)
    print("Labels:", y.shape)

    return X, y


if __name__ == "__main__":

    X, y = load_dataset("train")

    print()
    print("Dataset loaded successfully!")
    print("Feature shape:", X.shape)
    print("Labels:", y)