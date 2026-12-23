import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 5

OUTPUT_FILE = "recorded_voice.wav"

print("================================")
print("       VOICED AI RECORDER")
print("================================")

print()
print("Get ready...")
print("Recording will start now.")
print()

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="float32"
)

sd.wait()

sf.write(
    OUTPUT_FILE,
    audio,
    SAMPLE_RATE
)

print()
print("Recording completed!")
print(f"Audio saved as: {OUTPUT_FILE}")