import os

# Suppress MediaPipe & TensorFlow verbose logging BEFORE importing them
os.environ["GLOG_minloglevel"] = "2"          # Suppresses MediaPipe indexes_mapping spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # Suppresses TensorFlow oneDNN messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # Disables oneDNN warnings

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import requests
import threading
import mediapipe as mp
import time
import warnings
warnings.filterwarnings("ignore")             # Suppress Python-level FutureWarnings

IMG_SIZE = 96
MODEL_PATH = 'best_mobilenet_model.keras'
MAX_FACES = 5
BACKEND_URL = "http://localhost:8000"

# Custom Metric F1Score
class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1_score', **kwargs):
        super().__init__(name=name, **kwargs)
        self.precision = tf.keras.metrics.Precision()
        self.recall = tf.keras.metrics.Recall()
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)
    def result(self):
        p = self.precision.result()
        r = self.recall.result()
        return 2*((p*r)/(p+r+1e-7))
    def reset_state(self):
        self.precision.reset_state()
        self.recall.reset_state()

def load_fatigue_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return None
    print("Loading model...")
    return load_model(MODEL_PATH, custom_objects={'F1Score': F1Score})

# --- Tracked User Class ---
class TrackedUser:
    """Maintains per-user state for multi-face tracking."""
    
    # Class-level color palette for distinguishing users visually
    COLORS = [
        (0, 255, 0),    # Green
        (255, 165, 0),  # Orange (BGR: Blue=0, G=165, R=255)
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (255, 0, 0),    # Blue
    ]
    
    def __init__(self, track_id, name, user_id=None, session_id=None):
        self.track_id = track_id
        self.name = name
        self.user_id = user_id
        self.session_id = session_id
        self.color = self.COLORS[track_id % len(self.COLORS)]
        
        # Position tracking
        self.last_centroid = None
        self.missing_frames = 0
        
        # Blink tracking state
        self.start_time = None
        self.blinks_in_current_period = 0
        self.baseline_blink_rate = 0
        self.is_calibration_phase = True
        self.ai_verified = False
        
        self.was_closed = False
        self.closed_since_ts = None
        self.eye_closed_duration = 0.0
        self.last_eye_closed_duration = 0.0
        self.closure_tracked_2s = False
        self.prolonged_alert_fired = False
        self.consecutive_closed_frames = 0
        self.consecutive_distracted_frames = 0
        
        self.status = "Calibrating..."
        self.alert_msg = ""
        self.current_state = "CALIBRATING"
        
        # Cumulative stats for analytics
        self.total_frames = 0
        self.focused_frames = 0
        self.fatigued_frames = 0
        self.distracted_frames = 0
        self.total_warnings = 0
    
    @property
    def focus_pct(self):
        if self.total_frames == 0:
            return 0.0
        return round((self.focused_frames / self.total_frames) * 100, 1)
    
    @property
    def fatigue_pct(self):
        if self.total_frames == 0:
            return 0.0
        return round((self.fatigued_frames / self.total_frames) * 100, 1)
    
    @property
    def distraction_pct(self):
        if self.total_frames == 0:
            return 0.0
        return round((self.distracted_frames / self.total_frames) * 100, 1)


# --- Asynchronous Telemetry to Website ---
def send_telemetry(session_id, warning_type):
    def _send():
        try:
            url = f"{BACKEND_URL}/logs/"
            data = {"session_id": session_id, "warning_type": warning_type}
            requests.post(url, json=data, timeout=1.0)
        except Exception:
            pass
            
    threading.Thread(target=_send, daemon=True).start()

def send_stats_update(tracked_users):
    """Push cumulative stats for all tracked users to the backend."""
    def _send():
        try:
            updates = []
            for user in tracked_users:
                if user.user_id is not None:
                    # During 120s calibration, do not push partial percentages to dashboard
                    is_calib = user.is_calibration_phase
                    updates.append({
                        "user_id": user.user_id,
                        "total_frames": 0 if is_calib else user.total_frames,
                        "focused_frames": 0 if is_calib else user.focused_frames,
                        "fatigued_frames": 0 if is_calib else user.fatigued_frames,
                        "distracted_frames": 0 if is_calib else user.distracted_frames,
                        "current_state": user.current_state,
                        "total_warnings": user.total_warnings
                    })
            if updates:
                requests.post(f"{BACKEND_URL}/api/stats/update", 
                            json={"updates": updates}, timeout=2.0)
        except Exception:
            pass
    
    threading.Thread(target=_send, daemon=True).start()

def register_users_on_backend(names):
    """Register users on the backend and get session IDs back."""
    try:
        resp = requests.post(f"{BACKEND_URL}/api/register-users",
                           json={"names": names}, timeout=5.0)
        if resp.status_code == 200:
            return resp.json()["users"]
    except Exception as e:
        print(f"Warning: Could not register users on backend: {e}")
    return None

# Geometry Helper Functions
def get_distance(p1, p2):
    return np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))

def get_ear(landmarks, indices):
    # Standard EAR calculation using 6 points around the eye
    # Indices mapped to mediapipe landmarks
    h1 = get_distance(landmarks[indices[1]], landmarks[indices[5]])
    h2 = get_distance(landmarks[indices[2]], landmarks[indices[4]])
    w = get_distance(landmarks[indices[0]], landmarks[indices[3]])
    return (h1 + h2) / (2.0 * w)

def get_gaze_ratio(landmarks, eye_corners, pupil_center):
    # eye_corners: (left_corner, right_corner)
    p_left, p_right = landmarks[eye_corners[0]], landmarks[eye_corners[1]]
    pupil = landmarks[pupil_center]
    
    # Distance from pupil to corners
    d_left = get_distance(pupil, p_left)
    d_right = get_distance(pupil, p_right)
    
    # Ratio > 1 means looking right, < 1 means looking left. Near 1 is center.
    if d_right == 0: return 1.0 # Prevent division by zero
    return d_left / d_right

def extract_eye_crop(rgb_frame, landmarks, eye_indices, w, h):
    x_coords = [int(landmarks[idx].x * w) for idx in eye_indices]
    y_coords = [int(landmarks[idx].y * h) for idx in eye_indices]
    
    # Add a bit of padding around the eye
    padding = 15
    x_min, x_max = max(0, min(x_coords) - padding), min(w, max(x_coords) + padding)
    y_min, y_max = max(0, min(y_coords) - padding), min(h, max(y_coords) + padding)
    
    eye_crop = rgb_frame[y_min:y_max, x_min:x_max]
    if eye_crop.size == 0 or eye_crop.shape[0] == 0 or eye_crop.shape[1] == 0:
        return None
    return cv2.resize(eye_crop, (96, 96))

def get_face_centroid(landmarks, w, h):
    """Get the centroid of a face from its landmarks (nose tip area)."""
    # Use nose tip (landmark 1) as a stable centroid reference
    nose = landmarks[1]
    return (int(nose.x * w), int(nose.y * h))

def get_face_bbox(landmarks, w, h):
    """Get bounding box around face landmarks."""
    x_coords = [int(lm.x * w) for lm in landmarks]
    y_coords = [int(lm.y * h) for lm in landmarks]
    padding = 20
    x_min = max(0, min(x_coords) - padding)
    x_max = min(w, max(x_coords) + padding)
    y_min = max(0, min(y_coords) - padding)
    y_max = min(h, max(y_coords) + padding)
    return x_min, y_min, x_max, y_max

def match_faces_to_users(face_centroids, tracked_users, threshold=120):
    """Match detected face centroids to existing tracked users using nearest-neighbor.
    Returns: list of (face_index, user_index) pairs for matches,
             list of unmatched face indices,
             list of unmatched user indices.
    """
    if not tracked_users or not face_centroids:
        return [], list(range(len(face_centroids))), list(range(len(tracked_users)))
    
    used_faces = set()
    used_users = set()
    matches = []
    
    # Build distance matrix
    distances = []
    for fi, fc in enumerate(face_centroids):
        for ui, user in enumerate(tracked_users):
            if user.last_centroid is not None:
                dist = np.linalg.norm(np.array(fc) - np.array(user.last_centroid))
                distances.append((dist, fi, ui))
    
    # Sort by distance and greedily match
    distances.sort(key=lambda x: x[0])
    for dist, fi, ui in distances:
        if fi not in used_faces and ui not in used_users and dist < threshold:
            matches.append((fi, ui))
            used_faces.add(fi)
            used_users.add(ui)
    
    unmatched_faces = [i for i in range(len(face_centroids)) if i not in used_faces]
    unmatched_users = [i for i in range(len(tracked_users)) if i not in used_users]
    
    return matches, unmatched_faces, unmatched_users


def main():
    # We no longer strictly need the neural model if we use Geometry, 
    # but we load it to keep the structure intact and perhaps use it as a fallback later.
    model = load_fatigue_model()
    
    # --- User Registration ---
    print("\n" + "="*60)
    print("  EYE FATIGUE & FOCUS DETECTION SYSTEM (Multi-User)")
    print("="*60)
    
    num_users_input = input("\nHow many users will be monitored? (default: 1): ").strip()
    num_users = int(num_users_input) if num_users_input.isdigit() and int(num_users_input) > 0 else 1
    
    user_names = []
    for i in range(num_users):
        name = input(f"  Enter name for User {i+1} (or press Enter for 'User {i+1}'): ").strip()
        if not name:
            name = f"User {i+1}"
        user_names.append(name)
    
    print(f"\n  Registered users: {', '.join(user_names)}")
    print(f"  Max simultaneous faces: {MAX_FACES}")
    
    # Register on backend
    backend_users = register_users_on_backend(user_names)
    
    # Create TrackedUser objects
    tracked_users = []
    for i, name in enumerate(user_names):
        user_id = None
        session_id = None
        if backend_users and i < len(backend_users):
            user_id = backend_users[i]["user_id"]
            session_id = backend_users[i]["session_id"]
        
        tracked_users.append(TrackedUser(
            track_id=i, name=name, user_id=user_id, session_id=session_id
        ))
    
    print(f"\n  Starting camera... Press 'q' to quit.\n")
    
    mp_face_mesh = mp.solutions.face_mesh
    # refine_landmarks=True is CRITICAL for Iris tracking
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=MAX_FACES, 
        refine_landmarks=True, 
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5
    )
    
    # Specific 6 points for EAR calculation [Corner L, Top L, Top R, Corner R, Bot R, Bot L]
    LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]
    
    # Pupil centers provided by refine_landmarks
    LEFT_PUPIL = 468
    RIGHT_PUPIL = 473

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("\n" + "!" * 60)
        print("  [ERROR] Could not access webcam (index 0)!")
        print("  Possible fixes:")
        print("  1. Ensure no other application (Zoom, Teams, Browser, Windows Camera) is using the webcam.")
        print("  2. Check Windows Settings -> Privacy & Security -> Camera to ensure camera access is enabled.")
        print("  3. If using an external USB webcam, try changing cv2.VideoCapture(0) to cv2.VideoCapture(1).")
        print("!" * 60 + "\n")
        return

    # EAR Threshold (Adjust if necessary, usually ~0.2)
    EAR_THRESHOLD = 0.21
    period_duration = 120 # seconds
    
    # Stats push timer
    last_stats_push = time.time()
    stats_push_interval = 3  # Push stats every 3 seconds

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame from camera. Exiting...")
            break
        
        frame = cv2.flip(frame, 1) # Mirror image
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb_frame)
        
        current_time = time.time()
        
        # --- Multi-Face Processing ---
        detected_faces = []  # List of (centroid, landmarks, face_index)
        
        if results.multi_face_landmarks:
            for face_idx, face_landmarks in enumerate(results.multi_face_landmarks):
                landmarks = face_landmarks.landmark
                centroid = get_face_centroid(landmarks, w, h)
                detected_faces.append((centroid, landmarks, face_idx))
        
        # Match detected faces to tracked users
        face_centroids = [f[0] for f in detected_faces]
        matches, unmatched_faces, unmatched_users = match_faces_to_users(
            face_centroids, tracked_users
        )
        
        # Update matched users
        for face_idx, user_idx in matches:
            user = tracked_users[user_idx]
            centroid, landmarks, _ = detected_faces[face_idx]
            user.last_centroid = centroid
            user.missing_frames = 0
            
            # Process this face for this user
            _process_face(frame, rgb_frame, landmarks, user, model,
                         LEFT_EYE_EAR, RIGHT_EYE_EAR, LEFT_PUPIL, RIGHT_PUPIL,
                         EAR_THRESHOLD, period_duration, w, h, current_time)
        
        # Handle unmatched faces → assign to unmatched users (new faces appearing)
        available_users = [tracked_users[ui] for ui in unmatched_users]
        for fi in unmatched_faces:
            if available_users:
                user = available_users.pop(0)
                centroid, landmarks, _ = detected_faces[fi]
                user.last_centroid = centroid
                user.missing_frames = 0
                
                _process_face(frame, rgb_frame, landmarks, user, model,
                             LEFT_EYE_EAR, RIGHT_EYE_EAR, LEFT_PUPIL, RIGHT_PUPIL,
                             EAR_THRESHOLD, period_duration, w, h, current_time)
        
        # Mark users whose face is not detected
        for ui in unmatched_users:
            user = tracked_users[ui]
            if user not in available_users:  # was reassigned to a new face
                continue
            user.missing_frames += 1
            if user.missing_frames > 30:  # ~1 second of missing face
                user.current_state = "NO_FACE"
        
        # --- Show "NO FACE DETECTED" when no faces at all ---
        if len(detected_faces) == 0:
            cv2.putText(frame, "STATE: NO FACE DETECTED", (w // 2 - 200, h // 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
        
        # --- Stats Bar at Bottom ---
        bar_y = h - 35
        cv2.rectangle(frame, (0, bar_y - 5), (w, h), (30, 30, 30), -1)
        
        stats_text_parts = []
        for user in tracked_users:
            if user.current_state == "FOCUSED":
                color = (0, 255, 0)
            elif user.current_state == "FATIGUED":
                color = (0, 0, 255)
            elif user.current_state == "DISTRACTED":
                color = (0, 165, 255)
            elif user.current_state == "NO_FACE":
                color = (80, 80, 80)
            else:
                color = (128, 128, 128)
            
            if user.is_calibration_phase:
                elapsed_user = (current_time - user.start_time) if user.start_time else 0
                rem = max(0, int(period_duration - elapsed_user))
                text = f"{user.name}: Calibrating ({rem}s left)"
            elif user.current_state == "NO_FACE":
                text = f"{user.name}: No Face"
            else:
                text = f"{user.name}: {user.focus_pct}% Focus | {user.distraction_pct}% Dist | {user.fatigue_pct}% Fat"
            x_pos = 10 + tracked_users.index(user) * (w // len(tracked_users))
            cv2.putText(frame, text, (x_pos, bar_y + 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # --- Title Bar ---
        cv2.rectangle(frame, (0, 0), (w, 28), (30, 30, 30), -1)
        cv2.putText(frame, f"Multi-User Fatigue Monitor  |  {len(detected_faces)} face(s) detected  |  {len(tracked_users)} user(s) registered", 
                   (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # --- Periodic Stats Push to Backend ---
        if current_time - last_stats_push >= stats_push_interval:
            send_stats_update(tracked_users)
            last_stats_push = current_time
        
        cv2.imshow('Eye Fatigue & Focus Monitor (Multi-User)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Final stats push before exit
    send_stats_update(tracked_users)
    
    cap.release()
    cv2.destroyAllWindows()


def _process_face(frame, rgb_frame, landmarks, user: TrackedUser, model,
                  LEFT_EYE_EAR, RIGHT_EYE_EAR, LEFT_PUPIL, RIGHT_PUPIL,
                  EAR_THRESHOLD, period_duration, w, h, current_time):
    """Process a single face and update the corresponding TrackedUser's state."""
    
    if user.start_time is None:
        user.start_time = current_time
    elapsed = current_time - user.start_time

    # Accumulate all frames so percentages after 120s calibration are based on a stable sample
    user.total_frames += 1
    
    eyes_closed_this_frame = False
    distracted_this_frame = False
    
    # 1. Calculate EAR
    left_ear = get_ear(landmarks, LEFT_EYE_EAR)
    right_ear = get_ear(landmarks, RIGHT_EYE_EAR)
    avg_ear = (left_ear + right_ear) / 2.0
    
    if avg_ear < EAR_THRESHOLD:
        eyes_closed_this_frame = True
    
    # 2. Calculate Gaze (Distraction)
    left_gaze = get_gaze_ratio(landmarks, (33, 133), LEFT_PUPIL)
    right_gaze = get_gaze_ratio(landmarks, (362, 263), RIGHT_PUPIL)
    avg_gaze = (left_gaze + right_gaze) / 2.0
    
    if avg_gaze < 0.60 or avg_gaze > 1.60:
        distracted_this_frame = True
    
    # Draw Iris for visual feedback
    for pt in [LEFT_PUPIL, RIGHT_PUPIL]:
        px = int(landmarks[pt].x * w)
        py = int(landmarks[pt].y * h)
        iris_color = (0, 165, 255) if distracted_this_frame else user.color
        cv2.circle(frame, (px, py), 3, iris_color, -1)
    
    # Get face bounding box and draw it
    bbox = get_face_bbox(landmarks, w, h)
    x_min, y_min, x_max, y_max = bbox
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), user.color, 2)
    
    # --- Blink & State Logic ---
    now = time.time()
    if eyes_closed_this_frame:
        if user.closed_since_ts is None:
            user.closed_since_ts = now
        user.eye_closed_duration = now - user.closed_since_ts
        if user.eye_closed_duration >= 2.0:
            user.closure_tracked_2s = True
            user.last_eye_closed_duration = round(user.eye_closed_duration, 1)
        user.consecutive_closed_frames += 1
        user.was_closed = True
        if user.eye_closed_duration >= 10.0:
            user.current_state = "FATIGUED"
        elif user.is_calibration_phase:
            user.current_state = "CALIBRATING"
        elif user.consecutive_closed_frames > 30:
            user.current_state = "FATIGUED"
        else:
            user.current_state = "FOCUSED"
        
        # Accumulate frame counts (both during calibration & monitoring)
        if user.eye_closed_duration >= 1.0 or user.consecutive_closed_frames > 30:
            user.fatigued_frames += 1
        else:
            user.focused_frames += 1
    else:
        if user.closed_since_ts is not None and user.closure_tracked_2s:
            user.last_eye_closed_duration = round(now - user.closed_since_ts, 1)
            print(f"  [{user.name}] Eyes closed for {user.last_eye_closed_duration:.1f}s")
            if user.prolonged_alert_fired and user.session_id:
                send_telemetry(user.session_id, f"HIGHLY FATIGUED - Eyes Closed {user.last_eye_closed_duration:.1f}s")
        user.closed_since_ts = None
        user.eye_closed_duration = 0.0
        user.closure_tracked_2s = False
        user.prolonged_alert_fired = False
        user.consecutive_closed_frames = 0
        if user.was_closed:
            user.was_closed = False
            user.blinks_in_current_period += 1
        
        if distracted_this_frame:
            user.consecutive_distracted_frames += 1
        else:
            user.consecutive_distracted_frames = 0
        
        if user.consecutive_distracted_frames > 15:
            user.current_state = "CALIBRATING" if user.is_calibration_phase else "DISTRACTED"
            user.distracted_frames += 1
        else:
            user.current_state = "CALIBRATING" if user.is_calibration_phase else "FOCUSED"
            user.focused_frames += 1
    
    # --- Detailed Info Panel next to each face (restored from original) ---
    # Position the info panel to the right of the bounding box
    panel_w = 340
    info_x = x_max + 10
    # If not enough space on the right, put it on the left
    if info_x + panel_w > w:
        info_x = max(5, x_min - (panel_w + 10))
    
    info_y = y_min
    line_h = 22  # line height for text
    
    # Semi-transparent background for readability
    overlay = frame.copy()
    panel_h = line_h * 8 + 10
    cv2.rectangle(overlay, (info_x - 5, info_y - 5), (info_x + panel_w, info_y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Line 1: User Name + State
    state_color = (0, 255, 0) if user.current_state == "FOCUSED" else (0, 0, 255) if user.current_state == "FATIGUED" else (0, 165, 255)
    cv2.putText(frame, f"{user.name} | {user.current_state}", (info_x, info_y + line_h), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, state_color, 2)
    
    # Line 2: Phase
    phase_str = "Phase: Calibration (0-120s)" if user.is_calibration_phase else "Phase: Monitoring"
    cv2.putText(frame, phase_str, (info_x, info_y + line_h * 2), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    
    # Line 3: Timer
    cv2.putText(frame, f"Time: {int(elapsed)}/{period_duration}s", (info_x, info_y + line_h * 3), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    
    # Line 4: Current Blinks
    cv2.putText(frame, f"Current Blinks: {user.blinks_in_current_period}", (info_x, info_y + line_h * 4), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    
    # Line 5: Baseline (only after calibration)
    if not user.is_calibration_phase:
        cv2.putText(frame, f"Baseline Blinks: {user.baseline_blink_rate}", (info_x, info_y + line_h * 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    
    # Line 6: Alert Message (blink rate comparison result)
    if not user.is_calibration_phase and user.alert_msg:
        alert_color = (0, 255, 0) if "Normal" in user.alert_msg else (0, 0, 255)
        cv2.putText(frame, user.alert_msg, (info_x, info_y + line_h * 6), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, alert_color, 1)
    
    # Line 7: Percentages (Displayed ONLY after 120s calibration is complete)
    if user.is_calibration_phase:
        remaining = max(0, int(period_duration - elapsed))
        cv2.putText(frame, f"Stats: Calibrating ({remaining}s remaining)", (info_x, info_y + line_h * 7), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    else:
        stats_str = f"Focus: {user.focus_pct}% | Dist: {user.distraction_pct}% | Fat: {user.fatigue_pct}%"
        cv2.putText(frame, stats_str, (info_x, info_y + line_h * 7), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.38, user.color, 1)
    
    # Line 8: Eyes closed state indicator with live duration
    if eyes_closed_this_frame:
        cv2.putText(frame, f"STATE: EYES CLOSED ({user.eye_closed_duration:.1f}s)", (info_x, info_y + line_h * 8), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
    elif user.consecutive_distracted_frames > 15:
        cv2.putText(frame, "STATE: DISTRACTED (LOOKING AWAY)", (info_x, info_y + line_h * 8), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 2)
    else:
        last_str = f" (Last >2s: {user.last_eye_closed_duration:.1f}s)" if user.last_eye_closed_duration > 0 else ""
        cv2.putText(frame, f"STATE: FOCUSED{last_str}", (info_x, info_y + line_h * 8), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 2)
    
    # --- Fast Alert Clearing (Clear "Not Focused" message after 15s in new interval) ---
    if not user.is_calibration_phase and elapsed > 15 and ("FATIGUE" in user.alert_msg or "STARING" in user.alert_msg):
        user.alert_msg = "Normal (Recovering Focus...)"
    
    # --- Fatigue Alert (Prolonged closure >= 10.0 seconds) ---
    if eyes_closed_this_frame and user.eye_closed_duration >= 10.0:
        if not user.prolonged_alert_fired:
            user.prolonged_alert_fired = True
            user.ai_verified = False
            if model is not None:
                left_eye_img = extract_eye_crop(rgb_frame, landmarks, LEFT_EYE_EAR, w, h)
                right_eye_img = extract_eye_crop(rgb_frame, landmarks, RIGHT_EYE_EAR, w, h)
                
                if left_eye_img is not None and right_eye_img is not None:
                    batch = np.array([left_eye_img, right_eye_img])
                    preds = model.predict(batch, verbose=0)
                    if preds[0][0] < 0.5 and preds[1][0] < 0.5:
                        user.ai_verified = True
            
            user.total_warnings += 1
            if user.session_id:
                send_telemetry(user.session_id, "FATIGUE DETECTED")
        
        warning_text = f"!!! {user.name}: FATIGUE ({user.eye_closed_duration:.1f}s) !!! {'(AI Verified)' if user.ai_verified else ''}"
        cv2.putText(frame, warning_text, (x_min, (y_min + y_max) // 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        user.ai_verified = False
    
    # --- Time Period Management ---
    if elapsed >= period_duration:
        if user.is_calibration_phase:
            user.baseline_blink_rate = user.blinks_in_current_period
            user.is_calibration_phase = False
            user.status = "Monitoring Active"
            print(f"  [{user.name}] Calibration finished. Baseline blinks: {user.baseline_blink_rate}")
        else:
            current_blink_rate = user.blinks_in_current_period
            if current_blink_rate > (user.baseline_blink_rate * 1.25):
                user.alert_msg = f"FATIGUE / NOT FOCUSED! (High Blinking)"
                user.total_warnings += 1
                if user.session_id:
                    send_telemetry(user.session_id, "DISTRACTED")
            elif current_blink_rate < (user.baseline_blink_rate * 0.75) and user.baseline_blink_rate > 5:
                user.alert_msg = f"MICRO-SLEEP/STARING! (Low Blinking)"
                user.total_warnings += 1
                if user.session_id:
                    send_telemetry(user.session_id, "MICRO-SLEEP")
            else:
                user.alert_msg = "Normal"
        
        user.start_time = time.time()
        user.blinks_in_current_period = 0


if __name__ == '__main__':
    main()
