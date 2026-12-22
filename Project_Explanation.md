# AI-Based Eye Fatigue and Focus Detection System

## 1. Project Overview
Your project is a hybrid computer vision system designed to monitor multiple drivers/pilots/students simultaneously in real-time. It detects fatigue, micro-sleep, and distraction primarily using a standard webcam. Instead of relying purely on one method, it smartly combines two approaches (a **Deep Learning Neural Network** and **Geometric Facial Tracking**) to maximize accuracy and minimize false positives. In multi-user mode, each tracked person gets their own independent monitoring — their own calibration, blink counter, alert state, and focus/fatigue/distraction percentages.

## 2. Input Frame Processing & Handling (How the System "Sees")
Before any classification happens, the system must capture and format the visual data from the real world. Here is exactly how the input is considered:

*   **Webcam Capture**: The system uses OpenCV (`cv2.VideoCapture(0)`) to access your primary camera and continuously grab video frames in a loop.
*   **Frame Pre-processing**:
    *   **Mirroring**: `cv2.flip(frame, 1)` flips the image horizontally. This creates a natural "mirror" effect, preventing the user interface from feeling reversed.
    *   **Color Conversion**: OpenCV reads colors in BGR format by default. `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` converts the frame to RGB, which is the exact format required by MediaPipe for processing.
*   **Multi-Face Landmark Extraction**: The RGB frame is passed directly into `face_mesh.process()`. With `max_num_faces=5`, MediaPipe scans the entire frame and detects **all visible faces** (up to 5 simultaneously), mapping out 478 precise 3D landmarks across each face's geometry.
*   **Face-to-User Matching**: After landmarks are extracted, each face's nose tip (landmark #1) is used as a centroid. The system compares this position against each registered user's last known position to figure out which face belongs to which user. This matching uses a simple nearest-neighbor approach with a 120-pixel distance threshold.
*   **Neural Network Input Compatibility**: While the training script prepares MobileNetV2 to accept crops, if you were to pass real-time frames to the neural model, you would crop the original frame around the eye landmarks, resize that specific crop to `(96, 96, 3)` (96x96 pixels, RGB), and rescale its pixel values to match the training data before triggering `model.predict()`.

## 3. The Model Architecture & Layers in Between
To predict the basic state of the eyes (Open vs. Closed), you are utilizing **MobileNetV2**. MobileNetV2 is a lightweight Convolutional Neural Network (CNN) originally developed by Google, making it highly optimized for real-time video processing without heavily burdening the CPU.

Here is the exact layout of the layers from input to prediction:
*   **Input Layer**: Expects an eye-cropped image of size `(96, 96, 3)` (96x96 pixels, RGB colors).
*   **Data Augmentation Layer**: Applies real-time random transformations during training (Horizontal Flip, 10% Rotation, 10% Zoom, 20% Brightness/Contrast shifts). This bridges the "domain gap" so the model doesn't just memorize the dataset, but actually learns to work with varied webcam lighting.
*   **Rescaling Layer**: Normalizes pixel values from `0-255` to `0.0-1.0` so the neural network processes them efficiently.
*   **MobileNetV2 Base (Pre-trained)**: Uses "ImageNet" weights. This part is completely frozen (`trainable = False`), acting merely as an advanced feature extractor to recognize shapes and edges.
*   **Global Average Pooling 2D**: Flattens the 2D feature maps from MobileNetV2 into a concise 1D vector.
*   **Dense Layer**: A fully connected neural layer with `128` neurons using a `ReLU` activation function. It includes an L2 Regularizer to penalize overly complex weights and prevent over-fitting.
*   **Dropout Layer (0.30)**: Randomly drops 30% of the connections during training to force the model to learn robust, distributed features.
*   **Output Dense Layer**: A single neuron utilizing a `Sigmoid` activation function. It maps the final output to a probability between `0.0` and `1.0` (acting as a binary classifier: approaching 0 for Closed Eyes, approaching 1 for Open Eyes).

## 4. Training Process
The training occurs inside `train_mobilenetv2.py`.
*   **Data Requirements**: The system assumes you have a folder structure with training, validation, and testing datasets containing `Open_Eyes` and `Closed_Eyes` images.
*   **Optimizer & Loss**: It uses the `Adam` optimizer (with a learning rate of `0.0005`) and `binary_crossentropy` as its loss function, which is the standard mathematical approach for binary true/false classifications.
*   **Dynamic Defenses**: 
    1.  **Early Stopping**: The script monitors validation accuracy. If the model fails to improve for 2 consecutive epochs (`patience=2`), it halts training to avoid overfitting and restores the best version.
    2.  **Model Checkpoint**: Automatically saves only the absolute best iteration of the model weights to `best_mobilenet_model.keras`.

## 5. Testing & Accuracy
For determining accuracy, the model tracks highly specific custom metrics:
*   **Accuracy:** The pure percentage of correct predictions.
*   **Precision & Recall:** Important for asymmetric data to verify it doesn't just guess "open" all the time.
*   **Custom F1-Score:** The system features a custom-programmed F1Score class that calculates the harmonic mean of precision and recall: `F1 = 2 × (Precision × Recall) / (Precision + Recall)`.
*   *Note on Values:* The absolute test accuracy dynamically depends on the dataset you feed it (like the MRL dataset). At the end of training, `display_metrics` evaluates the validation set and training set to print out those exact accuracy, precision, and F1 scores.

## 6. Blink Rate Prediction Techniques (EAR)
Although the neural network provides fallback state detection, your `detect_fatigue.py` actively relies on **Geometric Blink Detection** for precise counting. 
*   **Facial Mesh:** It uses Google Mediapipe's `FaceMesh` (which plots 478 3D points on a human face).
*   **Mathematical Concept (EAR):** It isolates six specific landmarks around each eye. It measures the vertical distances between the top and bottom eyelids (H1, H2) and divides that by the horizontal width of the eye (W).
*   **Execution:** Formula is `(H1 + H2) / (2.0 × W)`. When the eye is open, the Eye Aspect Ratio (EAR) remains safely above 0.21. When the eyelid drops, the vertical distance drops, causing the calculated EAR to plummet near zero.
*   If the EAR dips below your defined threshold (`0.21`), the system increments your consecutive "closed" frame counter. Once the EAR pops back up above the threshold, it logs it as exactly **1 blink** for that specific user.

**Example:** If H1 = 0.08, H2 = 0.07, W = 0.15 → EAR = (0.08 + 0.07) / (2 × 0.15) = **0.50** (Open). If H1 = 0.01, H2 = 0.02, W = 0.15 → EAR = **0.10** (Closed).

## 7. Distraction Detection & Output Mapping
Because the app tracks more than just fatigue, the final layer of your project revolves around how it combines multiple data streams and maps them to diverse UI warnings.

**How does it categorize and map outputs?**
The system divides its runtime into two core phases using 120-second rolling windows:
1.  **Phase 1 (Calibration: 0-120s)**: It silently records how often each user naturally blinks given the lighting and their natural demeanor. This becomes each user's individual `baseline_blink_rate`. During this time, percentages show "Calibrating..." instead of numbers.
2.  **Phase 2 (Monitoring: 120s+)**: It maps combinations of math and timing into 4 distinct alerts:

*   **STATE: EYES CLOSED / FATIGUE DETECTED**:
    *   *Trigger*: The EAR boundary drops below 0.21. 
    *   *Mapping*: If the eyes remain closed consecutively for over 300 frames (~10 seconds), it flashes `!!! FATIGUE DETECTED !!!`. At this point, the neural network runs once on both eye crops — if it confirms both eyes as Closed, the label becomes `(AI Verified)`.
*   **MICRO-SLEEP / STARING**: 
    *   *Trigger*: Time-based mapping.
    *   *Mapping*: If your blinks in a 120-second window drop to **less than 75%** of your baseline (e.g., staring out blankly).
*   **NOT FOCUSED / STRESS**:
    *   *Trigger*: Time-based mapping.
    *   *Mapping*: If your blinks spike to **over 125%** of your baseline (indicating erratic behavior, stress, or dryness).
*   **STATE: DISTRACTED (LOOKING AWAY)**:
    *   *Trigger*: Geometric Gaze Ratio.
    *   *Mapping*: MediaPipe Iris Tracking (`refine_landmarks=True`) finds the precise center of your pupils. The code calculates the distance from the pupil to the inner corner of the eye vs. the outer corner of the eye. If this ratio falls below `0.60` or above `1.60`, it means your eyeball has sharply rotated away from the screen. If you do this for more than 15 frames, the system triggers the purely Distraction-based warning.

## 8. Multi-User Tracking System
The system can track **multiple users simultaneously** in the same camera frame. Each detected face is independently processed with its own calibration, blink counter, and alert state.

### How Users Are Registered
When `detect_fatigue.py` starts, it prompts via the terminal asking how many users will be tracked and their names. These names are sent to the FastAPI backend, which creates User records, ClassSession records, and FatigueSession records for each person.

### How Faces Are Matched to Users
Each frame, the system needs to figure out which detected face corresponds to which registered user. It does this by:
1.  Computing each face's **centroid** using the nose tip landmark (#1)
2.  Calculating the **pixel distance** between each face's centroid and each user's last known centroid
3.  Matching faces to users **smallest distance first** — if the distance is under 120 pixels, it's a match
4.  If a user's face disappears for more than 30 frames (~1 second), their state becomes `NO_FACE`

### Per-User State Independence
Each user independently maintains their own: blink counter, calibration timer (each must complete their own 120 seconds), baseline blink rate, consecutive closed frames counter, gaze history, cumulative frame counts for percentages, and warning counter.

## 9. Focus / Fatigue / Distraction Percentages
One of the key additions to the multi-user system is real-time **percentage tracking** for each user's attentiveness.

### When Do They Start?
Percentages are **only calculated after the 120-second calibration phase** finishes for each user. During calibration, the display shows "Calibrating..." to avoid misleading numbers. This ensures the system has established each user's behavioral baseline before it starts measuring them.

### How Every Frame Is Classified
After calibration, at roughly 30 frames per second, each frame is classified into exactly one category per user:
*   Eyes closed for more than 30 consecutive frames (~1 second) → counted as a **fatigued** frame
*   Eyes closed briefly (a normal blink) → counted as a **focused** frame
*   Looking away for more than 15 consecutive frames → counted as a **distracted** frame
*   Eyes open and looking at the screen → counted as a **focused** frame

### The Formulas
```
Focus %      = (focused_frames / total_frames) × 100
Fatigue %    = (fatigued_frames / total_frames) × 100
Distraction % = (distracted_frames / total_frames) × 100
```

These percentages are cumulative across the entire monitoring session. They start somewhat volatile (e.g., 100% focus after 1 second) but quickly stabilize as more frames are counted.

### Example
After 100 seconds of post-calibration monitoring (roughly 3000 frames):
- 2700 frames focused → **90.0% Focus**
- 150 frames fatigued → **5.0% Fatigue**
- 150 frames distracted → **5.0% Distraction**

## 10. Client-Server Architecture & Backend Integration
While the local `detect_fatigue.py` handles the heavy lifting of computer vision, this project goes far beyond a standalone script by operating as a fully integrated **Client-Server web application** ("Smart Classroom Portal").

### A. The FastAPI Backend Server (`main.py`)
The system utilizes **FastAPI** to run a responsive, asynchronous backend server. 
*   **Role**: It acts as the central hub. While the Python CV scripts act as "Edge Devices," the FastAPI server manages the database, serves the web templates to users (teachers/students), handles real-time WebSockets, and provides analytics APIs.
*   **Telemetry Handling**: When `detect_fatigue.py` registers that a student has hit a fatigue, micro-sleep, or distraction threshold, it fires a silent, asynchronous HTTP POST request (`requests.post`) to `http://localhost:8000/logs/`.
*   **Analytics APIs**: The backend also provides:
    - `POST /api/register-users` — Register multiple users when the detection script starts
    - `POST /api/stats/update` — Receive per-user frame counts from the detection engine every 3 seconds
    - `GET /api/stats/overview` — Return class-wide metrics (per-user breakdowns + overall averages)
    - `GET /api/stats/user/{id}` — Return an individual user's detailed stats

### B. SQLite Database & Storage (`database.py`, `models.py`)
Warnings are not just shown on the user's screen; they are permanently logged for review.
*   **SQLAlchemy ORM**: The backend uses SQLAlchemy to interact with a local SQLite database (`fatigue_portal.db`). No PostgreSQL or external database is required.
*   **Tables**: It tracks `User` accounts, active `ClassSession`s, individual `FatigueLog` events, and cumulative `FatigueSession` stats (per-user frame counts and computed percentages). This allows the Teacher Dashboard to display accurate real-time analytics.

### C. Live Dashboards & WebSocket Alerts
The frontend consists of HTML templates (`login.html`, `teacher_dashboard.html`, `student_portal.html`) served directly by FastAPI.
*   **Teacher Dashboard**: Teachers monitor the entire classroom live without refreshing their browsers. The dashboard shows:
    - **Class Overview Banner**: Average focus, fatigue, and distraction percentages across all users, plus total active user count
    - **Per-User Cards**: Each tracked student gets a card showing their focus/fatigue/distraction progress bars, current state badge (FOCUSED/FATIGUED/DISTRACTED), and warning count
    - **Live Alert Feed**: A scrollable sidebar showing real-time alerts as they come in
*   **Student Portal**: Individual students can see their own personal focus, fatigue, and distraction percentages, updated every 3 seconds.
*   **WebSocket Manager**: `main.py` uses an asynchronous `ConnectionManager`. When the backend receives a telemetry warning from *any* student's local CV script, it instantly broadcasts a JSON payload to the `ws://localhost:8000/ws/teacher` WebSocket. The dashboard also receives periodic `STATS_UPDATE` broadcasts with the latest per-user percentages, so the cards update in real-time.

### D. End-to-End Data Flow: Terminal → Dashboard
Here is how data entered in the terminal ends up on the Teacher Dashboard, step by step:

1.  **You type user names in the terminal** when `detect_fatigue.py` starts. The script sends these names to the backend via `POST /api/register-users`.
2.  **The FastAPI server receives the request**, creates `User`, `ClassSession`, and `FatigueSession` records in the SQLite database, and returns the user IDs and session IDs back to the script.
3.  **The camera starts tracking faces.** Each detected face is matched to a registered user. Per-user blink counters, EAR calculations, gaze tracking, and frame classification all happen locally in the detection script.
4.  **Every 3 seconds**, the detection script packages each user's cumulative stats (total frames, focused frames, fatigued frames, distracted frames, current state, warning count) into a JSON payload and sends it to the backend via `POST /api/stats/update`.
5.  **The backend receives these stats**, updates the `FatigueSession` table in the database (computing the focus/fatigue/distraction percentages), and then calls `manager.broadcast()` to push a `STATS_UPDATE` message through the WebSocket to every connected Teacher Dashboard.
6.  **The Teacher Dashboard's JavaScript** has an open WebSocket connection (`ws://localhost:8000/ws/teacher`). When it receives the `STATS_UPDATE` message, the `ws.onmessage` handler parses the JSON and dynamically rebuilds the user cards, progress bars, and class averages — all without any page refresh.
7.  **As a fallback**, the dashboard also polls `GET /api/stats/overview` every 5 seconds via regular HTTP fetch, so even if the WebSocket connection momentarily drops, the data still appears.

The SQLite database is the shared link between the two programs — the detection script writes to it, and the backend reads from it to serve the dashboard. The WebSocket is what makes the updates feel instant and live.
