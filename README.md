# Real-Time Eye Fatigue and Distraction Monitor

A hybrid computer vision system built with Python, TensorFlow (MobileNetV2), and Google Mediapipe to detect pilot/driver drowsiness and distraction in real-time.

## Features
- **Neural Network Base:** Trains a customized MobileNetV2 architecture with Early Stopping to classify tight eye-crops into Open/Closed states.
- **Data Augmentation Engine:** Includes active pipeline adjustments (`RandomRotation`, `RandomZoom`, `RandomBrightness`) to bridge the domain gap between structured MRL datasets and live webcam feeds.
- **Robust 3D Facial Tracking:** Uses `mediapipe` Face Mesh to guarantee pinpoint extraction frames around the eyes regardless of head angle or tilt, replacing outdated Haar cascades.
- **Geometric Distraction Detection:** Leverages Iris tracking and calculates horizontal Eye Gaze Ratio to determine if a user's pupils have deviated from the center (looking away/distracted).
- **Geometric Blink Detection (EAR):** Uses mathematical Eye Aspect Ratio to determine precise blink counts and filter out neural-net shadow artifacts.
- **Dynamic Baseline Monitoring:** Features a 60-second calibration phase to establish the user's natural blink rate, adapting warnings dynamically rather than relying on static thresholds.

## Requirements
- `tensorflow`
- `opencv-python`
- `mediapipe`
- `numpy`

## Usage

### 1. Training the Model
The model weight files (`.keras`) and structured dataset (`data/`) are excluded from this repository due to size constraints. You must provide a dataset and run the training script before running the real-time detection script.

1. Create a `data/` folder in the root directory.
2. Inside `data/`, create two folders: `train/` and `val/`.
3. Inside each, create `Open_Eyes/` and `Closed_Eyes/` folders and populate them with cropped 96x96 images (such as the MRL Eye Dataset).
4. Run the training script:
```bash
python train_mobilenetv2.py
```
This will generate the `best_mobilenet_model.keras` file required for initialization.

### 2. Running the Real-Time Monitor
Once the `.keras` model file is generated, you can start the webcam monitor:
```bash
python detect_fatigue.py
```

- **Phase 1 (0-60s):** The system calibrates your baseline blink rate. Look naturally at the screen.
- **Phase 2 (60s+):** The system transitions to active monitoring. It will alert you via on-screen overlays if:
  - Your eyes are closed for an extended period (`!!! FATIGUE DETECTED !!!`).
  - Your blink rate spikes well above baseline (`NOT FOCUSED / STRESSED`).
  - Your blink rate drops well below baseline (`MICRO-SLEEP / STARING`).
  - You look away from the screen for too long (`STATE: DISTRACTED (LOOKING AWAY)`).
