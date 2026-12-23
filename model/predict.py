import torch

from model.classifier import VoiceClassifier
from audio.preprocessing import extract_features


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Create the model
model = VoiceClassifier().to(device)


# Load the trained model
model.load_state_dict(
    torch.load(
        "model/voice_model.pth",
        map_location=device
    )
)

model.eval()


def predict_audio(path):

    # Extract Mel-spectrogram features
    feature = extract_features(path)

    # Convert features to PyTorch tensor
    tensor = torch.tensor(
        feature,
        dtype=torch.float32
    )

    # Add batch and channel dimensions
    # (64, 126)
    #      ↓
    # (1, 1, 64, 126)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(device)

    # Make prediction
    with torch.no_grad():

        output = model(tensor)

        probability = torch.sigmoid(output).item()

    return probability


# Test all four audio files
if __name__ == "__main__":

    files = [
        "dataset/real/real_001.wav",
        "dataset/real/real_002.wav",
        "dataset/synthetic/synthetic_001.wav",
        "dataset/synthetic/synthetic_002.wav"
    ]

    print("================================")
    print("       VOICED AI PREDICTION")
    print("================================")

    for audio_file in files:

        probability = predict_audio(audio_file)

        print()
        print(f"Audio file: {audio_file}")
        print(f"Synthetic probability: {probability:.4f}")

        if probability >= 0.5:
            print("Prediction: SYNTHETIC")
        else:
            print("Prediction: REAL")

    print()
    print("================================")
    print("Prediction testing completed!")
    print("================================")