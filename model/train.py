import torch
import torch.nn as nn
import numpy as np
import random
from torch.utils.data import TensorDataset, DataLoader

from classifier import VoiceClassifier


print("================================")
print("   VOICED VALIDATION TRAINING")
print("================================")


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# -----------------------------------
# LOAD TRAINING DATA
# -----------------------------------

X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")

X_validation = np.load("X_validation.npy")
y_validation = np.load("y_validation.npy")


print()
print("Training data:", X_train.shape)
print("Validation data:", X_validation.shape)


# -----------------------------------
# CONVERT TO PYTORCH
# -----------------------------------

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.float32
)

X_validation = torch.tensor(
    X_validation,
    dtype=torch.float32
)

y_validation = torch.tensor(
    y_validation,
    dtype=torch.float32
)


# Add channel dimension
X_train = X_train.unsqueeze(1)
X_validation = X_validation.unsqueeze(1)


print()
print("Training tensor:", X_train.shape)
print("Validation tensor:", X_validation.shape)


# -----------------------------------
# CREATE DATASET
# -----------------------------------

train_dataset = TensorDataset(
    X_train,
    y_train
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED)
)


# -----------------------------------
# CREATE MODEL
# -----------------------------------

model = VoiceClassifier()

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0005,
    weight_decay=0.0005
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)


# -----------------------------------
# TRAINING SETTINGS
# -----------------------------------

EPOCHS = 40

best_validation_loss = float("inf")
best_epoch = 0


print()
print("Starting training...")
print()


# -----------------------------------
# TRAINING LOOP
# -----------------------------------

for epoch in range(EPOCHS):

    # ================================
    # TRAINING
    # ================================

    model.train()

    total_train_loss = 0

    for inputs, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)

        outputs = outputs.squeeze(1)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()


    average_train_loss = (
        total_train_loss / len(train_loader)
    )


    # ================================
    # VALIDATION
    # ================================

    model.eval()

    with torch.no_grad():

        validation_outputs = model(
            X_validation
        )

        validation_outputs = (
            validation_outputs.squeeze(1)
        )

        validation_loss = criterion(
            validation_outputs,
            y_validation
        )

        validation_probabilities = (
            torch.sigmoid(validation_outputs)
        )

        validation_predictions = (
            validation_probabilities >= 0.5
        ).float()

        validation_accuracy = (
            validation_predictions == y_validation
        ).float().mean()


    validation_loss_value = (
        validation_loss.item()
    )

    validation_accuracy_value = (
        validation_accuracy.item()
    )


    # --------------------------------
    # SAVE BEST MODEL
    # --------------------------------

    if validation_loss_value < best_validation_loss:

        best_validation_loss = (
            validation_loss_value
        )

        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            "voice_model.pth"
        )

        best_marker = " <-- BEST"

    else:

        best_marker = ""

    scheduler.step(validation_loss_value)


    # --------------------------------
    # DISPLAY
    # --------------------------------

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {average_train_loss:.4f} | "
        f"Val Loss: {validation_loss_value:.4f} | "
        f"Val Accuracy: {validation_accuracy_value * 100:.2f}%"
        f"{best_marker}"
    )


# -----------------------------------
# FINAL MESSAGE
# -----------------------------------

print()
print("================================")
print("   TRAINING COMPLETED")
print("================================")

print(
    f"Best Epoch: {best_epoch}"
)

print(
    f"Best Validation Loss: "
    f"{best_validation_loss:.4f}"
)

print()
print("Best model saved as:")
print("voice_model.pth")

print("================================")