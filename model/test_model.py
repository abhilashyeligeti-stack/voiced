import torch
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from classifier import VoiceClassifier


print("================================")
print("       VOICED MODEL TESTING")
print("================================")


# -----------------------------------
# LOAD TEST FEATURES
# -----------------------------------

X_test = np.load(
    "X_test.npy"
)

y_test = np.load(
    "y_test.npy"
)


print()
print("Test dataset loaded!")

print("Features:", X_test.shape)
print("Labels:", y_test.shape)


# -----------------------------------
# CONVERT TO PYTORCH TENSOR
# -----------------------------------

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test = torch.tensor(
    y_test,
    dtype=torch.float32
)


# Add CNN channel dimension
# (samples, 64, 126)
#       ↓
# (samples, 1, 64, 126)

X_test = X_test.unsqueeze(1)


print(
    "Input tensor shape:",
    X_test.shape
)


# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

model = VoiceClassifier()

model.load_state_dict(
    torch.load(
        "voice_model.pth",
        weights_only=True
    )
)

model.eval()


print()
print("Trained model loaded successfully!")


# -----------------------------------
# MAKE PREDICTIONS
# -----------------------------------

with torch.no_grad():

    outputs = model(X_test)

    probabilities = torch.sigmoid(
        outputs.squeeze(1)
    )

    predictions = (
        probabilities >= 0.5
    ).int()


# -----------------------------------
# DISPLAY RESULTS
# -----------------------------------

print()
print("================================")
print("       PREDICTION RESULTS")
print("================================")


for i in range(len(predictions)):

    prediction = predictions[i].item()

    synthetic_probability = (
        probabilities[i].item()
    )

    actual = int(
        y_test[i].item()
    )


    # --------------------------------
    # PREDICTED LABEL
    # --------------------------------

    if prediction == 0:

        result = "REAL"

        confidence = (
            1 - synthetic_probability
        ) * 100

    else:

        result = "SYNTHETIC"

        confidence = (
            synthetic_probability
        ) * 100


    # --------------------------------
    # ACTUAL LABEL
    # --------------------------------

    if actual == 0:

        actual_label = "REAL"

    else:

        actual_label = "SYNTHETIC"


    # --------------------------------
    # CORRECT / WRONG
    # --------------------------------

    if prediction == actual:

        status = "CORRECT"

    else:

        status = "WRONG"


    print()
    print(f"Test file {i + 1}")
    print("Predicted :", result)
    print(f"Confidence: {confidence:.2f}%")
    print("Actual    :", actual_label)
    print("Result    :", status)


# -----------------------------------
# CALCULATE ACCURACY
# -----------------------------------

accuracy = accuracy_score(
    y_test.numpy(),
    predictions.numpy()
)


print()
print("================================")
print("       TEST RESULTS")
print("================================")

print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)


# -----------------------------------
# CLASSIFICATION REPORT
# -----------------------------------

print()
print("Classification Report:")

print(
    classification_report(
        y_test.numpy(),
        predictions.numpy(),
        target_names=[
            "REAL",
            "SYNTHETIC"
        ],
        zero_division=0
    )
)


print("================================")
print("       TESTING COMPLETED")
print("================================")