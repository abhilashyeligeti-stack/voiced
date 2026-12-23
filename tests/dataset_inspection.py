import os
import numpy as np
import soundfile as sf

print("================================")
print("     VOICED DATASET INSPECTOR")
print("================================")


DATASET = "dataset"

classes = {
    "REAL": os.path.join(DATASET, "real"),
    "SYNTHETIC": os.path.join(DATASET, "synthetic")
}


for label, folder in classes.items():

    print()
    print("================================")
    print(f"{label} AUDIO")
    print("================================")

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]

    print("Files found:", len(files))

    sample_rates = []
    channels = []
    durations = []
    rms_values = []

    for filename in sorted(files):

        path = os.path.join(folder, filename)

        try:

            audio, sample_rate = sf.read(path)

            # Convert stereo to mono for measurement
            if audio.ndim > 1:
                mono = np.mean(audio, axis=1)
                channel_count = audio.shape[1]
            else:
                mono = audio
                channel_count = 1

            duration = len(mono) / sample_rate

            rms = np.sqrt(
                np.mean(mono.astype(np.float64) ** 2)
            )

            sample_rates.append(sample_rate)
            channels.append(channel_count)
            durations.append(duration)
            rms_values.append(rms)

            print(
                f"{filename}"
                f" | SR: {sample_rate}"
                f" | CH: {channel_count}"
                f" | Duration: {duration:.2f}s"
                f" | RMS: {rms:.5f}"
            )

        except Exception as e:

            print(
                f"ERROR: {filename} -> {e}"
            )


    if len(files) > 0:

        print()
        print("---------- SUMMARY ----------")

        print(
            "Sample rate:",
            min(sample_rates),
            "-",
            max(sample_rates)
        )

        print(
            "Channels:",
            sorted(set(channels))
        )

        print(
            f"Duration: "
            f"{min(durations):.2f}s"
            f" - "
            f"{max(durations):.2f}s"
        )

        print(
            f"Average duration: "
            f"{np.mean(durations):.2f}s"
        )

        print(
            f"Average RMS: "
            f"{np.mean(rms_values):.5f}"
        )

        print(
            f"RMS range: "
            f"{min(rms_values):.5f}"
            f" - "
            f"{max(rms_values):.5f}"
        )


print()
print("================================")
print("      INSPECTION COMPLETED")
print("================================")