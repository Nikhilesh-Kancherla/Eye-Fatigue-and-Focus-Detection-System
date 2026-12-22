# Eye Fatigue System: Outputs and Core Algorithms

## 1. System Outputs and Their Mappings
The system generates real-time UI states and interval-based warnings by cross-referencing mathematical formulas against time windows. In multi-user mode, each user gets their own independent set of these outputs. Here is the complete list of outputs and their exact mapping logic:

### Immediate / Continuous States
*   **`STATE: FOCUSED`**: Default mapping when a face is tracked, EAR is above 0.21, and the gaze is central.
*   **`STATE: EYES CLOSED`**: Maps directly to the Eye Aspect Ratio. If the calculated `EAR < 0.21` on the current frame, this string is drawn.
*   **`STATE: DISTRACTED (LOOKING AWAY)`**: Triggered if the calculated Gaze Ratio falls outside the `0.6 - 1.6` bounds for more than 15 consecutive frames.
*   **`STATE: NO FACE DETECTED`**: Triggered if MediaPipe fails to return valid face landmarks for the current frame. In multi-user mode, shows centered on screen when zero faces are found, and individual users show "No Face" in the stats bar if their specific face is missing for over 30 frames (~1 second).
*   **`CALIBRATING`**: Shown during the first 120 seconds while the system is recording the user's baseline blink rate. Percentages display "Calibrating..." during this phase.
*   **`!!! FATIGUE DETECTED !!!`**: Triggered if the `consecutive_closed_frames` counter exceeds 300 (~10 seconds of unbroken eye closure). If the AI neural network also confirms the closure, the label becomes `!!! FATIGUE DETECTED !!! (AI Verified)`.

### 120-Second Window Alerts
*   **`Normal`**: Maps to a healthy blink rate. It triggers when the user's current blink count falls safely within 75% to 125% of their established baseline.
*   **`MICRO-SLEEP/STARING! (Low Blinking)`**: Maps to extreme drops in eye activity. It is triggered if the current blinks are *less than 75%* of the baseline count.
*   **`FATIGUE / NOT FOCUSED! (High Blinking)`**: Maps to hyper-activity or stress. It is triggered if the current blinks are *greater than 125%* of the baseline count.
*   **`Normal (Recovering Focus...)`**: Maps to a time-delay. It automatically overwrites a previous Red Alert after 15 seconds have safely passed in a new time window.

---

## 2. Algorithms and Mapping Functions

### A. Output Mapping Algorithm (Time-Series Percentage Logic)
The core script (`detect_fatigue.py`) does not use a machine learning model to map the final text warnings. Instead, it relies on a **Dynamic Percentage-Based Algorithm**:
1.  **Calibration**: It physically records the absolute number of blinks over the first 120 seconds for each user independently.
2.  **Monitoring**: Every subsequent 120 seconds, it recalculates the active blink count per user.
3.  **The Algorithm**: It applies standard multipliers (`× 0.75` for the lower bound and `× 1.25` for the upper bound) to the baseline. It then uses simple conditional logic (`if/elif/else`) to check if the current count falls outside these dynamic percentage safety margins, instantly mapping the string output to the screen if breached.

**Worked Example:**
Suppose Alice's calibration records **20 blinks** in 120 seconds:
- Upper bound = 20 × 1.25 = **25 blinks**
- Lower bound = 20 × 0.75 = **15 blinks**
- Next 120s window: Alice blinks **28 times** → 28 > 25 → **"FATIGUE / NOT FOCUSED!"**
- Next 120s window: Alice blinks **12 times** → 12 < 15 → **"MICRO-SLEEP/STARING!"**
- Next 120s window: Alice blinks **18 times** → 15 ≤ 18 ≤ 25 → **"Normal"**

### B. The Trained Model Output Function (Neural Network)
The deep learning side of your project (`train_mobilenetv2.py`) relies on **MobileNetV2**. To map its massive, complex feature extraction down into a simple "Open" or "Closed" binary state, it uses a specific final output function:
*   **Activation Function**: The absolute final layer of the network is a single Dense neuron utilizing a **`Sigmoid` activation function**:
    ```
    σ(x) = 1 / (1 + e^(-x))
    ```
*   **How it Maps**: The `Sigmoid` function mathematically squashes all high-dimensional network outputs into a strict probability curve between `0.0` and `1.0`. The system maps predictions approaching `0.0` as "Closed Eyes" and predictions approaching `1.0` as "Open Eyes". The boundary is at `0.5`.

### C. What Google MediaPipe Does
**MediaPipe (`mp.solutions.face_mesh`)** is responsible for handling the real-world geometry *before* any calculations or tracking can happen.
*   **Function**: It takes the raw, flat 2D video frame from your webcam and pushes it through its own internal blazing-fast machine learning model to locate human faces.
*   **Output**: Instead of just drawing a box around the face, it maps exactly **478 distinct 3D landmarks** (X, Y, and Z physical coordinates) directly onto each face's surface geometry.
*   **Multi-Face**: In multi-user mode, `max_num_faces=5` tells MediaPipe to detect up to 5 faces simultaneously in a single frame. Each face gets its own full set of 478 landmarks.
*   **Iris Tracking**: Because `refine_landmarks=True` is enabled in your code, MediaPipe goes a step further and maps highly specific coordinates perfectly onto the center of the pupil/iris (landmarks 468-477). This allows the script to measure exactly where the eyeball is looking relative to the eye's physical corners for Distraction Detection.

### D. The Eye Aspect Ratio (EAR) Algorithm
To actively count the actual blinks, the system bypasses heavy neural-network predictions and leans on pure mathematics using the geometric **Eye Aspect Ratio (EAR)** algorithm.
*   **The Formulation**: Once MediaPipe supplies the landmarks, your code isolates 6 highly specific coordinates exclusively around the perimeter of each eye (the left corner, the right corner, two on the top eyelid, and two on the bottom eyelid).
    - Left Eye landmarks: `[33, 160, 158, 133, 153, 144]`
    - Right Eye landmarks: `[362, 385, 387, 263, 373, 380]`
*   **The Math Calculation**: It uses the Euclidean distance formula to calculate the physical vertical distance between the top and bottom eyelids (H1 and H2). It then divides that combined height by the horizontal width of the eye (W).
*   **The Logic Formula**:
    ```
    EAR = (H1 + H2) / (2.0 × W)
    ```
    Where: `H1 = ‖P2 − P6‖`, `H2 = ‖P3 − P5‖`, `W = ‖P1 − P4‖`
*   **Why it works**: The horizontal width of your eye essentially never changes. However, the vertical height approaches `0` the second your eyelids shut. Because of this, the EAR math value plummets instantly when a blink occurs.

**Worked Example:**
- **Eye Open**: H1 = 0.08, H2 = 0.07, W = 0.15
  - EAR = (0.08 + 0.07) / (2 × 0.15) = 0.15 / 0.30 = **0.50** → Above 0.21 → ✅ Open
- **Eye Closed**: H1 = 0.01, H2 = 0.02, W = 0.15
  - EAR = (0.01 + 0.02) / (2 × 0.15) = 0.03 / 0.30 = **0.10** → Below 0.21 → ❌ Closed

### E. The Gaze Ratio Algorithm (Distraction Detection)
To detect if a user is looking away from their screen, the code calculates a **Gaze Ratio** using the iris position relative to the eye corners:
*   **The Formula**:
    ```
    Gaze Ratio = distance(Pupil, LeftCorner) / distance(Pupil, RightCorner)
    ```
*   A ratio near **1.0** means the pupil is centered. Below **0.60** means looking far left, above **1.60** means looking far right.
*   If the gaze stays outside this range for more than **15 consecutive frames**, the "DISTRACTED" state triggers.

**Worked Example:**
- **Looking center**: d_left = 0.04, d_right = 0.04 → Ratio = 1.0 → ✅ Focused
- **Looking far right**: d_left = 0.07, d_right = 0.02 → Ratio = 3.5 → ❌ Distracted
- **Looking far left**: d_left = 0.01, d_right = 0.06 → Ratio = 0.17 → ❌ Distracted

---

## 3. Multi-User Tracking: How It Works

### Face-to-User Matching
When multiple faces appear in the camera, the system needs to figure out which face belongs to which registered user. It does this using **centroid-based nearest-neighbor matching**:

1.  For each detected face, the **nose tip** (landmark #1) is used as the centroid position.
2.  The system calculates the pixel distance between each face's centroid and each user's last known centroid position.
3.  Faces are matched to users by **smallest distance first** (greedy matching). A match is only valid if the distance is less than **120 pixels** to prevent wrong assignments.
4.  If a new face appears that doesn't match anyone, it gets assigned to the next available unmatched user.
5.  If a user's face disappears for more than **30 frames** (~1 second), their state becomes `NO_FACE`.

**Worked Example:**
- Frame N: Alice's face centroid is at (200, 300), Bob's is at (450, 290)
- Frame N+1: Two faces detected at (205, 302) and (448, 295)
- Distance: Alice→Face1 = √(5² + 2²) = 5.4 pixels → Match! ✅
- Distance: Bob→Face2 = √(2² + 5²) = 5.4 pixels → Match! ✅

---

## 4. Focus / Fatigue / Distraction Percentages

### When Do Percentages Start?
Percentages are **NOT** calculated during the 120-second calibration phase. The system first needs to understand each user's baseline behavior. Frame counting only begins after calibration completes.

### How Every Frame Is Classified
After calibration, each frame (at ~30 FPS) is put into exactly one bucket per user:

| Condition | Classification |
|---|---|
| Eyes closed for > 30 consecutive frames (~1 sec) | `fatigued_frames += 1` |
| Eyes closed briefly (normal blink, < 30 frames) | `focused_frames += 1` |
| Looking away for > 15 consecutive frames | `distracted_frames += 1` |
| Eyes open and looking at screen | `focused_frames += 1` |

And `total_frames += 1` is always incremented.

### The Percentage Formulas
```
Focus %      = (focused_frames    / total_frames) × 100
Fatigue %    = (fatigued_frames   / total_frames) × 100
Distraction % = (distracted_frames / total_frames) × 100
```

**Worked Example** (after 100 seconds of monitoring at ~30 FPS = 3000 frames):
| Category | Frames | Calculation | Result |
|---|---|---|---|
| Focused | 2700 | 2700 / 3000 × 100 | **90.0%** |
| Fatigued | 150 | 150 / 3000 × 100 | **5.0%** |
| Distracted | 150 | 150 / 3000 × 100 | **5.0%** |
| **Total** | **3000** | | **100%** |

### Class-Wide Averages (Teacher Dashboard)
The Teacher Dashboard aggregates percentages across all active users:
```
Avg Focus %       = Sum of all users' Focus %      ÷ Number of users
Avg Fatigue %     = Sum of all users' Fatigue %    ÷ Number of users
Avg Distraction % = Sum of all users' Distraction % ÷ Number of users
```

**Worked Example** (3 users):
| User | Focus % | Fatigue % | Distraction % |
|---|---|---|---|
| Alice | 92.0% | 3.0% | 5.0% |
| Bob | 78.0% | 12.0% | 10.0% |
| Charlie | 85.0% | 8.0% | 7.0% |
| **Class Average** | **85.0%** | **7.7%** | **7.3%** |
