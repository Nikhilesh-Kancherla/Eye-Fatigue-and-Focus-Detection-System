# Technical Q&A: Eye Fatigue and Focus Detection System

### 1. What is the core architecture of the detection system?
The system utilizes a hybrid, two-tier detection architecture designed for ultra-low latency real-time video processing.
- **Tier 1 (Geometric Tracking):** Uses Google's **MediaPipe Face Mesh** to extract specific facial landmarks (478 key points) for up to 5 faces simultaneously. Through mathematical geometric calculations like the Eye Aspect Ratio (EAR) and Gaze Tracking, it constantly monitors each driver/student's face without lagging the system.
- **Tier 2 (AI Verification):** A Convolutional Neural Network (CNN) based on **MobileNetV2**. To save CPU/GPU resources, this model is only invoked as an emergency fallback if the geometric tracker identifies a severe, prolonged fatigue state (~10 seconds of unbroken eye closure).

### 2. How exactly does the Eye Aspect Ratio (EAR) work?
The Eye Aspect Ratio (EAR) calculates the ratio between the vertical opening of the eye and the horizontal width. Using 6 specific landmark coordinates mapped to the corners and eyelids of each eye:
- `EAR = (height_left + height_right) / (2.0 × width)`
When the eye is open, the EAR stays roughly constant (around 0.3–0.5). When the eye closes, the vertical height plummets toward zero, causing the EAR to abruptly drop. If it drops below our threshold (`0.21`), the system instantly registers the eyes as "Closed."

**Example:** Open eye with H1=0.08, H2=0.07, W=0.15 → EAR = 0.50 (Open). Closed eye with H1=0.01, H2=0.02, W=0.15 → EAR = 0.10 (Closed).

### 3. How does the system detect if someone is distracted or looking away?
Gaze tracking relies on **MediaPipe Iris Tracking** (using the `refine_landmarks=True` parameter). By calculating the distance from the center of the pupil (`Point 468` & `Point 473`) to the extreme left and right corners of the eye, we establish a **Gaze Ratio**.
- If the ratio veers significantly away from `1.0` (specifically `< 0.60` or `> 1.60`), it signals that the iris has physically shifted into the corner of the eye, indicating the user is not focusing straight ahead. The "DISTRACTED" state only fires if this persists for more than 15 consecutive frames to avoid false positives from brief glances.

### 4. Why use MobileNetV2 for the classification fallback?
MobileNetV2 was selected for the neural network architecture because it is specifically optimized for mobile devices and real-time edge computing. It uses **Depthwise Separable Convolutions**, which drastically reduces the number of parameters and computation time compared to standard CNNs, allowing it to quickly classify the eye-crops as "Open" or "Closed" without freezing the webcam feed.

### 5. Why are there two different states ("Distracted" and "Micro-Sleep/Fatigue")?
The system calculates a "Baseline Blink Rate" during the first 120 seconds of operation for each user independently. 
- If the current blink rate jumps **25% above** the baseline, it indicates stress, anxiety, or lack of focus ("Distracted/High Blinking").
- If the current blink rate falls **25% below** the baseline (and the eyes remain closed longer than normal), it indicates "Micro-Sleep" or a "Fatigue" state.

**Example:** If Alice's baseline is 20 blinks/120s, then 28 blinks → Fatigue alert (>25), 12 blinks → Micro-Sleep alert (<15), 18 blinks → Normal (within range).

### 6. How are alerts communicated to the teacher/administrator?
The system runs asynchronously. When a critical fatigue event is detected (e.g., eyes closed for > 10 seconds), the script uses Python's `threading` library to immediately execute a lightweight POST request (`requests.post`) to the **FastAPI** backend (`http://localhost:8000/logs/`). The backend then broadcasts the alert via WebSocket to all connected Teacher Dashboard clients.

In addition, every 3 seconds the detection script pushes cumulative per-user stats (frame counts and percentages) to the backend via `POST /api/stats/update`. This is also broadcast to the Teacher Dashboard so the per-user analytics cards update in real-time.

### 7. What technologies power the backend database and user dashboards?
- **Backend Server:** Built entirely on **FastAPI**, chosen for its speed and native asynchronous support via `uvicorn`.
- **Database:** A lightweight **SQLite** database managed via `SQLAlchemy` (ORM) stores all student sessions, warnings, login credentials, and cumulative per-user fatigue session stats. No PostgreSQL or external database server is needed.
- **Web Interface:** Uses standard **Jinja2** HTML templates with Custom CSS for dynamic, real-time styling. WebSockets push real-time updates directly to the teacher's dashboard, and a REST polling fallback fetches stats every 5 seconds.

### 8. How does multi-user tracking work?
When `detect_fatigue.py` starts, it asks how many users will be monitored and their names. MediaPipe is configured with `max_num_faces=5` to detect multiple faces in each frame. The system matches each detected face to a registered user using **centroid-based nearest-neighbor matching** — it tracks the nose tip position of each face across frames and assigns it to the user whose previous position was closest (within 120 pixels). Each user then gets their own independent calibration, blink counter, and alert state.

### 9. How are focus/fatigue/distraction percentages calculated?
Every single frame (at ~30 FPS) after the 120-second calibration phase is classified as either "focused", "fatigued", or "distracted" for each user:
- **Focus %** = (focused_frames ÷ total_frames) × 100
- **Fatigue %** = (fatigued_frames ÷ total_frames) × 100
- **Distraction %** = (distracted_frames ÷ total_frames) × 100

Percentages are **NOT** counted during calibration — they only start accumulating once the baseline blink rate is established. During calibration, the display shows "Calibrating..." instead of numbers.

**Example:** After 100 seconds of monitoring (3000 frames): 2700 focused + 150 fatigued + 150 distracted = 90% Focus, 5% Fatigue, 5% Distraction.

### 10. What does the Teacher Dashboard show?
The Teacher Dashboard (`http://localhost:8000/teacher`) displays:
- **Class Overview Banner:** Average focus, fatigue, and distraction percentages across all monitored users, plus total active user count.
- **Per-User Cards:** Each student gets a card with their name, current state badge (FOCUSED/FATIGUED/DISTRACTED), focus/fatigue/distraction progress bars, and warning count.
- **Live Alert Feed:** A scrollable sidebar showing real-time alerts (FATIGUE DETECTED, MICRO-SLEEP, etc.) as they happen.
- Everything updates automatically via WebSocket (every 3 seconds) and REST polling (every 5 seconds).

### 11. What happens when a user's face is not visible?
If no faces are detected at all, the center of the screen shows "STATE: NO FACE DETECTED". For individual users in multi-user mode, if their specific face disappears for more than 30 consecutive frames (~1 second), their state changes to `NO_FACE`. Their percentages freeze while their face is missing, and tracking resumes once they reappear.

### 12. Can users on separate computers show up on the same dashboard?
Currently, no. The system runs entirely on `localhost`. The detection script sends data to `localhost:8000`, so each machine runs its own independent instance. All tracked users must be visible in the same camera. To enable remote multi-device monitoring, the FastAPI backend would need to be deployed to a cloud server and the `BACKEND_URL` in `detect_fatigue.py` changed from `localhost` to the server's public URL.
