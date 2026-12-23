# VOICED — AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks

VOICED is a prototype voice-security application that classifies an audio sample as **REAL** or **SYNTHETIC** using a convolutional neural network (CNN). It combines audio feature extraction, microphone recording, risk/event creation, CSV-based event history, and a browser dashboard.

> **Research/prototype note:** VOICED is an academic prototype, not a certified identity-verification or production fraud-prevention system. A model prediction should not be used as the sole basis for a high-impact authentication decision.

## Features implemented in this repository

- Microphone recording at 16 kHz for a five-second sample in the browser application backend.
- Audio feature extraction using 64 MFCC coefficients, normalized and padded/truncated to 126 frames.
- CNN-based binary classification: `0 = REAL`, `1 = SYNTHETIC`.
- Synthetic-probability threshold of 0.5 for the class decision.
- Risk/event creation and CSV-based detection/security history.
- Browser dashboard pages for Dashboard, Detection, Analytics, Security, Threats, Attack Tests, and History.
- Dataset augmentation utilities for additive noise, time shifting, and volume changes.
- Evaluation and robustness-test scripts.

## Dashboard preview

![VOICED dashboard overview](docs/images/dashboard-overview.webp)

The screenshot shows a dashboard snapshot with 141 recorded events, 79 real-voice detections, 62 synthetic-voice detections, and 81.89% average confidence. These are **dashboard event statistics from that screenshot**, not model test-set metrics. The displayed confidence average must not be described as classification accuracy.

## System architecture

```mermaid
flowchart TD
    A[Microphone / WAV audio] --> B[Audio loading and mono resampling]
    B --> C[MFCC feature extraction]
    C --> D[Normalization and fixed 64 x 126 feature shape]
    D --> E[CNN VoiceClassifier]
    E --> F[Sigmoid synthetic probability]
    F --> G{Probability >= 0.5?}
    G -->|Yes| H[SYNTHETIC]
    G -->|No| I[REAL]
    H --> J[Security event and risk level]
    I --> J
    J --> K[CSV detection and security history]
    K --> L[HTTP backend on localhost:8000]
    L --> M[Browser dashboard]
```

### Main components

| Component | Responsibility |
|---|---|
| `frontend/` | HTML, CSS and JavaScript dashboard interface. |
| `frontend/frontend_server.py` | Local HTTP server, model loading, microphone recording, inference, dashboard API and event-history handling. |
| `model/classifier.py` | PyTorch CNN architecture. |
| `model/feature_extraction.py` | MFCC extraction and dataset feature preparation. |
| `model/train.py` | CNN training with binary cross-entropy logits loss and Adam optimizer. |
| `model/evaluation.py` | Evaluation against WAV files in `evaluation/`. |
| `audio/` | Audio preprocessing and microphone recording helpers. |
| `security/` | Security event creation, threat analysis and security monitoring. |
| `dashboard/dashboard.py` | Separate Tkinter desktop dashboard implementation. |
| `dataset/`, `dataset_augmented/`, `evaluation/` | Original, augmented training, and evaluation audio data. |

## Model and experiments

### CNN architecture

The model in `model/classifier.py` contains three convolutional stages:

1. `Conv2d(1, 16, kernel_size=3, padding=1)` + ReLU + max pooling.
2. `Conv2d(16, 32, kernel_size=3, padding=1)` + ReLU + max pooling.
3. `Conv2d(32, 64, kernel_size=3, padding=1)` + ReLU + adaptive average pooling to `1 × 1`.
4. A classifier head with Flatten, Linear `64 → 32`, ReLU, Dropout `0.3`, and Linear `32 → 1`.

The output is a logit. Inference applies sigmoid; values at or above 0.5 are labelled SYNTHETIC, otherwise REAL.

### Audio features

The active model feature-extraction module loads audio as mono at 16 kHz, computes 64 MFCC coefficients, normalizes the MFCC matrix using its mean and standard deviation, and pads or truncates the time axis to 126 frames. The resulting feature shape is `64 × 126`.

### Dataset split and augmentation

The project preparation script uses a 70% / 15% / 15% train-validation-test split with `random_state=42`. The experiment notes in the feature-extraction script describe 12 original REAL and 12 original SYNTHETIC training clips, plus augmented training examples. The augmentation script creates noise-added, time-shifted, and volume-adjusted copies of training clips. Validation and test features are loaded from the original, non-augmented dataset in the documented Experiment 4 pipeline.

### Reported result

The recorded augmented-CNN experiment reported **83.33% test accuracy (5 correct out of 6 test samples)**. This is a very small test set, so the result is preliminary and should not be generalized to real-world performance. Re-run evaluation on a larger, independent and diverse dataset before making stronger performance claims.

| Metric | Reported value | Interpretation |
|---|---:|---|
| Augmented CNN test accuracy | 83.33% | 5/6 test samples correct in the recorded experiment |
| Dashboard average confidence (screenshot) | 81.89% | Average confidence across displayed detection events; not accuracy |
| Dashboard events (screenshot) | 141 | Historical event count in the screenshot |

## Installation

### Requirements

- Python 3.11 recommended (the project was developed with Python 3.11.9).
- A working microphone and audio input device for live recording.
- Windows, macOS or Linux with the relevant audio-device permissions and drivers.

### 1. Clone the repository

```bash
git clone https://github.com/abhilashyeligeti-stack/voiced.git
cd voiced
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

**macOS/Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch installation fails or you need a CUDA-specific build, use the install command recommended by the official PyTorch installation selector for your operating system and hardware, then install the remaining requirements.

## Run VOICED

The browser application is served by the Python standard-library HTTP server in `frontend/frontend_server.py`. From the repository root, with the virtual environment active and `model/voice_model.pth` present, run:

```bash
python frontend/frontend_server.py
```

Then open:

```text
http://127.0.0.1:8000
```

The server attempts to open the dashboard in your default browser. Press `Ctrl+C` in the terminal to stop it. Allow microphone access at the operating-system level; the application records a five-second mono sample at 16 kHz when live detection is requested.

### Optional: run the desktop dashboard

```bash
python dashboard/dashboard.py
```

### Optional: run evaluation

```bash
python model/evaluation.py
```

Run scripts from the repository root. The evaluation script reads WAV files from `evaluation/real/` and `evaluation/synthetic/` and loads `model/voice_model.pth`.

## Repository layout

```text
voiced/
├── audio/
├── dashboard/
├── dataset/
├── dataset_augmented/
├── evaluation/
├── frontend/
│   ├── css/
│   ├── js/
│   └── frontend_server.py
├── model/
│   ├── classifier.py
│   ├── feature_extraction.py
│   ├── train.py
│   ├── evaluation.py
│   └── voice_model.pth
├── robustness/
├── security/
├── tests/
├── prepare_dataset.py
├── detection_history.csv
├── security_events.csv
└── README.md
```

## Limitations and responsible use

- The reported 83.33% result is based on only six test samples.
- Performance can change across speakers, microphones, languages, codecs, background noise, and voice-generation systems.
- Confidence is a model score, not a calibrated probability of fraud unless calibration has been independently evaluated.
- Do not use the prototype as the only authentication factor. Use independent verification and human review for sensitive decisions.
- Only test audio that you have permission to process. Protect recordings and logs because they may contain personal information.

## Future work

- Evaluate on a larger, speaker-independent dataset and publish a complete confusion matrix, precision, recall, F1-score and confidence intervals.
- Calibrate prediction scores and select thresholds based on a documented threat model.
- Expand cross-device, noisy-channel, compression and replay robustness testing.
- Add secure handling, retention controls and access protection for audio and event logs.

## License

No license is currently specified. Add a `LICENSE` file before allowing others to reuse or redistribute the project.
