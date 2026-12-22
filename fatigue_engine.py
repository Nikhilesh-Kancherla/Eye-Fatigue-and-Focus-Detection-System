"""Reusable real-time Eye Fatigue & Focus Analysis Engine (MediaPipe FaceMesh + MobileNetV2).

Supports both:
- Single-student browser webcam monitoring (linked to a logged-in student account)
- Multi-student classroom webcam monitoring (unlinked multi-face tracking for teachers)
"""

import os

# Suppress noisy native logging before CV/ML imports
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import threading
import time
import warnings
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")

# Landmark indices matching detect_fatigue.py
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]
LEFT_PUPIL = 468
RIGHT_PUPIL = 473

EAR_THRESHOLD = 0.21
EYE_CLOSURE_TRACK_SECONDS = 2.0
PROLONGED_FATIGUE_SECONDS = 10.0
GAZE_MIN = 0.60
GAZE_MAX = 1.60
MAX_CLASSROOM_FACES = 5
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_mobilenet_model.keras")

TRACK_COLORS_HEX = [
    "#10b981",  # Emerald
    "#f59e0b",  # Amber
    "#ec4899",  # Pink
    "#06b6d4",  # Cyan
    "#8b5cf6",  # Violet
]


# ============================================================
# Shared Geometry Helpers
# ============================================================

def get_distance(p1, p2) -> float:
    return float(np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y])))


def get_ear(landmarks, indices: List[int]) -> float:
    """Eye Aspect Ratio using 6 facial landmarks around an eye."""
    h1 = get_distance(landmarks[indices[1]], landmarks[indices[5]])
    h2 = get_distance(landmarks[indices[2]], landmarks[indices[4]])
    w = get_distance(landmarks[indices[0]], landmarks[indices[3]])
    if w <= 1e-6:
        return 0.30
    return (h1 + h2) / (2.0 * w)


def get_gaze_ratio(landmarks, eye_corners: Tuple[int, int], pupil_center: int) -> float:
    """Ratio < 0.60 or > 1.60 indicates looking away from screen center."""
    p_left = landmarks[eye_corners[0]]
    p_right = landmarks[eye_corners[1]]
    pupil = landmarks[pupil_center]
    d_left = get_distance(pupil, p_left)
    d_right = get_distance(pupil, p_right)
    if d_right <= 1e-6:
        return 1.0
    return d_left / d_right


def extract_eye_crop(rgb_frame: np.ndarray, landmarks, eye_indices: List[int], w: int, h: int) -> Optional[np.ndarray]:
    """Crop and resize eye region to 96x96 for MobileNetV2 verification."""
    x_coords = [int(landmarks[idx].x * w) for idx in eye_indices]
    y_coords = [int(landmarks[idx].y * h) for idx in eye_indices]
    padding = 15
    x_min, x_max = max(0, min(x_coords) - padding), min(w, max(x_coords) + padding)
    y_min, y_max = max(0, min(y_coords) - padding), min(h, max(y_coords) + padding)
    eye_crop = rgb_frame[y_min:y_max, x_min:x_max]
    if eye_crop.size == 0 or eye_crop.shape[0] == 0 or eye_crop.shape[1] == 0:
        return None
    return cv2.resize(eye_crop, (96, 96))


def get_face_centroid(landmarks, w: int, h: int) -> Tuple[int, int]:
    nose = landmarks[1]
    return int(nose.x * w), int(nose.y * h)


def get_face_bbox_norm(landmarks) -> Tuple[float, float, float, float]:
    """Return clamped normalized bounding box (x_min, y_min, x_max, y_max) in [0, 1]."""
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    pad = 0.03
    return (
        max(0.0, min(xs) - pad),
        max(0.0, min(ys) - pad),
        min(1.0, max(xs) + pad),
        min(1.0, max(ys) + pad),
    )


def match_faces_to_users(face_centroids: List[Tuple[int, int]], tracked_users: list, threshold: int = 120):
    """Greedy nearest-neighbor centroid matching identical to detect_fatigue.py."""
    if not tracked_users or not face_centroids:
        return [], list(range(len(face_centroids))), list(range(len(tracked_users)))

    used_faces = set()
    used_users = set()
    matches = []

    distances = []
    for fi, fc in enumerate(face_centroids):
        for ui, user in enumerate(tracked_users):
            if user.last_centroid is not None:
                dist = float(np.linalg.norm(np.array(fc) - np.array(user.last_centroid)))
                distances.append((dist, fi, ui))

    distances.sort(key=lambda x: x[0])
    for dist, fi, ui in distances:
        if fi not in used_faces and ui not in used_users and dist < threshold:
            matches.append((fi, ui))
            used_faces.add(fi)
            used_users.add(ui)

    unmatched_faces = [i for i in range(len(face_centroids)) if i not in used_faces]
    unmatched_users = [i for i in range(len(tracked_users)) if i not in used_users]
    return matches, unmatched_faces, unmatched_users


# ============================================================
# Lazy AI Runtime (Non-blocking FastAPI startup)
# ============================================================

class EngineRuntime:
    """Holds shared MediaPipe module and optional MobileNetV2 verifier."""

    def __init__(self):
        self._lock = threading.Lock()
        self._mp_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._mp = None
        self._mp_loading = False
        self._mp_error: Optional[str] = None
        self._model = None
        self._model_loaded = False
        self._model_loading = False

    @property
    def is_mediapipe_ready(self) -> bool:
        return self._mp is not None

    @property
    def status(self) -> dict:
        return {
            "mediapipe_ready": self._mp is not None,
            "mediapipe_loading": self._mp_loading,
            "mediapipe_error": self._mp_error,
            "mobilenet_ready": self._model is not None,
        }

    def warmup_async(self):
        """Warm up MediaPipe (and TensorFlow/MobileNetV2) in background daemon threads."""
        if self._mp is None and not self._mp_loading:
            threading.Thread(target=self._load_mediapipe, daemon=True).start()
        if not self._model_loaded and not self._model_loading:
            threading.Thread(target=self._load_mobilenet, daemon=True).start()

    def _load_mediapipe(self):
        with self._mp_lock:
            if self._mp is not None:
                return self._mp
            self._mp_loading = True
            self._mp_error = None
            try:
                import mediapipe as mp
                self._mp = mp
                return mp
            except Exception as exc:
                self._mp_error = str(exc)
                return None
            finally:
                self._mp_loading = False

    def _load_mobilenet(self):
        with self._model_lock:
            if self._model_loaded:
                return self._model
            self._model_loading = True
            try:
                if not os.path.exists(MODEL_PATH):
                    return None
                import tensorflow as tf
                from tensorflow.keras.models import load_model

                class F1Score(tf.keras.metrics.Metric):
                    def __init__(self, name="f1_score", **kwargs):
                        super().__init__(name=name, **kwargs)
                        self.precision = tf.keras.metrics.Precision()
                        self.recall = tf.keras.metrics.Recall()

                    def update_state(self, y_true, y_pred, sample_weight=None):
                        self.precision.update_state(y_true, y_pred, sample_weight)
                        self.recall.update_state(y_true, y_pred, sample_weight)

                    def result(self):
                        p = self.precision.result()
                        r = self.recall.result()
                        return 2 * ((p * r) / (p + r + 1e-7))

                    def reset_state(self):
                        self.precision.reset_state()
                        self.recall.reset_state()

                self._model = load_model(MODEL_PATH, custom_objects={"F1Score": F1Score})
            except Exception:
                self._model = None
            finally:
                self._model_loaded = True
                self._model_loading = False
            return self._model

    def create_face_mesh(self, max_num_faces: int = 1):
        mp = self._mp or self._load_mediapipe()
        if mp is None:
            raise RuntimeError(self._mp_error or "MediaPipe failed to initialize")
        return mp.solutions.face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def verify_closed_eyes(self, rgb_frame: np.ndarray, landmarks, w: int, h: int) -> bool:
        """Use MobileNetV2 eye-crop classifier if loaded; returns True if both eyes predicted closed."""
        model = self._model
        if model is None:
            if not self._model_loading and not self._model_loaded:
                self.warmup_async()
            return False
        left_eye = extract_eye_crop(rgb_frame, landmarks, LEFT_EYE_EAR, w, h)
        right_eye = extract_eye_crop(rgb_frame, landmarks, RIGHT_EYE_EAR, w, h)
        if left_eye is None or right_eye is None:
            return False
        try:
            batch = np.array([left_eye, right_eye])
            with self._model_lock:
                preds = model.predict(batch, verbose=0)
            return bool(preds[0][0] < 0.5 and preds[1][0] < 0.5)
        except Exception:
            return False


ENGINE_RUNTIME = EngineRuntime()


# ============================================================
# Per-Person Tracking State
# ============================================================

class TrackedPersonState:
    """Maintains independent geometry, blink, calibration, and fatigue stats for one student."""

    def __init__(self, track_id: int, name: str, user_id: Optional[int] = None,
                 session_id: Optional[int] = None, period_duration: int = 120):
        self.track_id = track_id
        self.name = name
        self.user_id = user_id
        self.session_id = session_id
        self.period_duration = max(15, int(period_duration))
        self.color = TRACK_COLORS_HEX[track_id % len(TRACK_COLORS_HEX)]

        # Position / presence tracking
        self.last_centroid: Optional[Tuple[int, int]] = None
        self.missing_since_ts: Optional[float] = None
        self.missing_frames = 0
        self.last_bbox: Optional[List[float]] = None
        self.last_iris: List[List[float]] = []

        # Calibration & blink rate baseline
        self.period_start_ts: Optional[float] = None
        self.blinks_in_current_period = 0
        self.baseline_blink_rate = 0
        self.last_window_blinks = 0
        self.windows_completed = 0
        self.is_calibration_phase = True

        # Instantaneous eye & gaze state
        self.was_closed = False
        self.was_blink_closed = False
        self.open_ear_ema = 0.0
        self.closed_since_ts: Optional[float] = None
        self.distracted_since_ts: Optional[float] = None
        self.closure_tracked_2s = False
        self.prolonged_alert_fired = False
        self.distracted_alert_fired = False

        self.current_ear = 0.0
        self.current_gaze = 1.0
        self.eyes_closed = False
        self.eye_closed_duration = 0.0
        self.last_eye_closed_duration = 0.0
        self.max_eye_closed_duration = 0.0
        self.prolonged_closures_count = 0
        self.last_completed_closure_duration: Optional[float] = None
        self.last_completed_closure_was_fatigue = False
        self.last_completed_closure_ai_verified = False
        self.distracted_now = False
        self.ai_verified = False

        self.current_state = "CALIBRATING"
        self.live_attention_state = "STATE: FOCUSED"
        self.alert_msg = "Calibrating baseline (0-120s)..."

        # Frame analytics
        self.total_frames = 0
        self.focused_frames = 0
        self.fatigued_frames = 0
        self.distracted_frames = 0
        self.total_warnings = 0

    @property
    def focus_pct(self) -> Optional[float]:
        if self.is_calibration_phase or self.total_frames == 0:
            return None
        return round((self.focused_frames / self.total_frames) * 100, 1)

    @property
    def fatigue_pct(self) -> Optional[float]:
        if self.is_calibration_phase or self.total_frames == 0:
            return None
        return round((self.fatigued_frames / self.total_frames) * 100, 1)

    @property
    def distraction_pct(self) -> Optional[float]:
        if self.is_calibration_phase or self.total_frames == 0:
            return None
        return round((self.distracted_frames / self.total_frames) * 100, 1)

    def get_timing(self, now: Optional[float] = None) -> Tuple[int, int]:
        if self.period_start_ts is None:
            return 0, self.period_duration
        now = now or time.time()
        elapsed = max(0, int(now - self.period_start_ts))
        remaining = max(0, self.period_duration - elapsed)
        return min(elapsed, self.period_duration), remaining

    def set_period_duration(self, seconds: int):
        self.period_duration = max(15, int(seconds))

    def process_face(self, rgb_frame: np.ndarray, landmarks, w: int, h: int, now: float) -> Optional[str]:
        """Analyze one face's landmarks for a single frame. Returns warning_type if a new alert fires."""
        new_alert: Optional[str] = None
        self.last_completed_closure_duration = None
        self.last_completed_closure_was_fatigue = False
        self.last_completed_closure_ai_verified = False

        if self.period_start_ts is None:
            self.period_start_ts = now
        elapsed = now - self.period_start_ts

        self.missing_since_ts = None
        self.missing_frames = 0
        self.total_frames += 1

        # BBox & iris points (normalized 0..1)
        x1, y1, x2, y2 = get_face_bbox_norm(landmarks)
        self.last_bbox = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        self.last_iris = [
            [round(float(landmarks[LEFT_PUPIL].x), 4), round(float(landmarks[LEFT_PUPIL].y), 4)],
            [round(float(landmarks[RIGHT_PUPIL].x), 4), round(float(landmarks[RIGHT_PUPIL].y), 4)],
        ]

        # 1. Internal Eye Aspect Ratio (EAR) & Adaptive Blink Detection
        left_ear = get_ear(landmarks, LEFT_EYE_EAR)
        right_ear = get_ear(landmarks, RIGHT_EYE_EAR)
        avg_ear = (left_ear + right_ear) / 2.0
        self.current_ear = round(avg_ear, 3)

        if self.open_ear_ema == 0.0 and avg_ear >= 0.24:
            self.open_ear_ema = avg_ear
        elif avg_ear >= 0.25:
            self.open_ear_ema = 0.92 * self.open_ear_ema + 0.08 * avg_ear

        blink_thresh = (
            min(0.26, max(EAR_THRESHOLD, self.open_ear_ema * 0.72))
            if self.open_ear_ema > 0 else EAR_THRESHOLD
        )
        blink_closed_now = avg_ear < blink_thresh
        if blink_closed_now:
            self.was_blink_closed = True
        elif self.was_blink_closed:
            self.was_blink_closed = False
            self.blinks_in_current_period += 1

        eyes_closed_now = avg_ear < EAR_THRESHOLD
        self.eyes_closed = eyes_closed_now

        # 2. Internal Gaze Ratio (Distraction)
        left_gaze = get_gaze_ratio(landmarks, (33, 133), LEFT_PUPIL)
        right_gaze = get_gaze_ratio(landmarks, (362, 263), RIGHT_PUPIL)
        avg_gaze = (left_gaze + right_gaze) / 2.0
        self.current_gaze = round(avg_gaze, 2)

        distracted_raw = avg_gaze < GAZE_MIN or avg_gaze > GAZE_MAX
        self.distracted_now = distracted_raw

        # 3. Eye Closure, Blinks & Time-Based State Logic (120s cycle matching detect_fatigue.py)
        if eyes_closed_now:
            if self.closed_since_ts is None:
                self.closed_since_ts = now
            closed_dur = max(0.0, now - self.closed_since_ts)
            closed_dur_rounded = round(closed_dur, 1)
            self.eye_closed_duration = closed_dur_rounded
            self.was_closed = True
            self.distracted_since_ts = None
            self.distracted_alert_fired = False
            self.live_attention_state = f"STATE: EYES CLOSED ({closed_dur:.1f}s)"

            if closed_dur >= EYE_CLOSURE_TRACK_SECONDS:
                if not self.closure_tracked_2s:
                    self.closure_tracked_2s = True
                    self.prolonged_closures_count += 1
                self.last_eye_closed_duration = closed_dur_rounded
                if closed_dur_rounded > self.max_eye_closed_duration:
                    self.max_eye_closed_duration = closed_dur_rounded

            if closed_dur >= PROLONGED_FATIGUE_SECONDS:
                self.current_state = "FATIGUED"
            elif self.is_calibration_phase:
                self.current_state = "CALIBRATING"
            elif closed_dur >= 1.0:
                self.current_state = "FATIGUED"
            else:
                self.current_state = "FOCUSED"

            if closed_dur >= 1.0:
                self.fatigued_frames += 1
            else:
                self.focused_frames += 1

            # Prolonged closure (>= 10s continuous) -> MobileNetV2 verification, FATIGUE warning count & popup
            if closed_dur >= PROLONGED_FATIGUE_SECONDS:
                if not self.prolonged_alert_fired:
                    self.prolonged_alert_fired = True
                    self.ai_verified = ENGINE_RUNTIME.verify_closed_eyes(rgb_frame, landmarks, w, h)
                    self.total_warnings += 1
                    new_alert = "HIGHLY FATIGUED (AI Verified)" if self.ai_verified else "HIGHLY FATIGUED"
                self.alert_msg = f"HIGHLY FATIGUED! (Eyes Closed {closed_dur:.1f}s)"
        else:
            if self.closed_since_ts is not None and self.closure_tracked_2s:
                final_dur = round(max(EYE_CLOSURE_TRACK_SECONDS, now - self.closed_since_ts), 1)
                self.last_eye_closed_duration = final_dur
                if final_dur > self.max_eye_closed_duration:
                    self.max_eye_closed_duration = final_dur
                self.last_completed_closure_duration = final_dur
                self.last_completed_closure_was_fatigue = self.prolonged_alert_fired
                self.last_completed_closure_ai_verified = self.ai_verified
            self.closed_since_ts = None
            self.eye_closed_duration = 0.0
            self.closure_tracked_2s = False
            self.prolonged_alert_fired = False
            self.ai_verified = False
            self.was_closed = False

            if distracted_raw:
                if self.distracted_since_ts is None:
                    self.distracted_since_ts = now
                distract_dur = now - self.distracted_since_ts
            else:
                self.distracted_since_ts = None
                self.distracted_alert_fired = False
                distract_dur = 0.0

            if distract_dur >= 0.5:
                self.live_attention_state = "STATE: DISTRACTED (LOOKING AWAY)"
                self.current_state = "DISTRACTED" if (distract_dur >= 5.0 or not self.is_calibration_phase) else "CALIBRATING"
                self.distracted_frames += 1

                # Continuous distraction >= 5s -> pop a DISTRACTED alert message
                if distract_dur >= 5.0 and not self.distracted_alert_fired:
                    self.distracted_alert_fired = True
                    self.total_warnings += 1
                    self.alert_msg = "DISTRACTED! (Looking Away)"
                    new_alert = "DISTRACTED (Looking Away)"
            else:
                self.live_attention_state = "STATE: FOCUSED"
                self.current_state = "CALIBRATING" if self.is_calibration_phase else "FOCUSED"
                self.focused_frames += 1
                if self.alert_msg.startswith("HIGHLY FATIGUED! (Eyes Closed") or self.alert_msg in (
                    "HIGHLY FATIGUED! (Eyes Closed 10s+)", "DISTRACTED! (Looking Away)"
                ):
                    self.alert_msg = "Calibrating baseline (0-120s)..." if self.is_calibration_phase else "Normal"

        # Clear temporary 120s period warning notice after 15s into next window
        if not self.is_calibration_phase and elapsed > 15 and (
            "FATIGUE" in self.alert_msg or "STARING" in self.alert_msg or "MICRO-SLEEP" in self.alert_msg
        ) and not self.prolonged_alert_fired:
            self.alert_msg = "Normal (Recovering Focus...)"

        # 4. 120-Second Period Completion (Calibration -> Baseline; Subsequent -> Blink Rate Evaluation)
        if elapsed >= self.period_duration:
            if self.is_calibration_phase:
                self.baseline_blink_rate = self.blinks_in_current_period
                self.last_window_blinks = self.blinks_in_current_period
                self.windows_completed = 1
                self.is_calibration_phase = False
                self.alert_msg = "Normal"
                self.current_state = "FOCUSED"
            else:
                current_blinks = self.blinks_in_current_period
                self.last_window_blinks = current_blinks
                self.windows_completed += 1
                if self.baseline_blink_rate == 0 and current_blinks > 0:
                    # Recover baseline cleanly if initial calibration had 0 blinks captured
                    self.baseline_blink_rate = current_blinks
                    self.alert_msg = "Normal"
                elif self.baseline_blink_rate >= 3:
                    if current_blinks > (self.baseline_blink_rate * 1.25):
                        self.alert_msg = "HIGHLY FATIGUED / NOT FOCUSED! (High Blinking)"
                        self.total_warnings += 1
                        new_alert = "HIGHLY FATIGUED (High Blink Rate)"
                    elif current_blinks < (self.baseline_blink_rate * 0.75):
                        self.alert_msg = "MICRO-SLEEP / STARING! (Low Blinking)"
                        self.total_warnings += 1
                        new_alert = "MICRO-SLEEP (Low Blink Rate)"
                    else:
                        self.alert_msg = "Normal"
                else:
                    self.alert_msg = "Normal"

            self.period_start_ts = now
            self.blinks_in_current_period = 0

        return new_alert

    def mark_missing(self, now: float):
        self.missing_frames += 1
        if self.missing_since_ts is None:
            self.missing_since_ts = now
        self.last_completed_closure_duration = None
        self.last_completed_closure_was_fatigue = False
        if (now - self.missing_since_ts) >= 1.0:
            if self.closed_since_ts is not None and self.closure_tracked_2s:
                final_dur = round(max(EYE_CLOSURE_TRACK_SECONDS, now - self.closed_since_ts), 1)
                self.last_eye_closed_duration = final_dur
                if final_dur > self.max_eye_closed_duration:
                    self.max_eye_closed_duration = final_dur
                self.last_completed_closure_duration = final_dur
                self.last_completed_closure_was_fatigue = self.prolonged_alert_fired
                self.last_completed_closure_ai_verified = self.ai_verified
            self.closed_since_ts = None
            self.eye_closed_duration = 0.0
            self.closure_tracked_2s = False
            self.prolonged_alert_fired = False
            self.current_state = "NO_FACE"
            self.live_attention_state = "STATE: NO FACE DETECTED"
            self.eyes_closed = False
            self.distracted_now = False
            self.last_bbox = None
            self.last_iris = []

    def to_dict(self, now: Optional[float] = None) -> dict:
        now = now or time.time()
        elapsed, remaining = self.get_timing(now)
        return {
            "track_id": self.track_id,
            "user_id": self.user_id,
            "name": self.name,
            "color": self.color,
            "current_state": self.current_state,
            "live_attention_state": self.live_attention_state,
            "is_calibrating": self.is_calibration_phase,
            "phase": "Calibration (0-120s)" if self.is_calibration_phase else "Monitoring Active (120s)",
            "calibration_elapsed": elapsed,
            "calibration_remaining": remaining,
            "period_duration": self.period_duration,
            "eyes_closed": self.eyes_closed,
            "eye_closed_duration": self.eye_closed_duration,
            "last_eye_closed_duration": self.last_eye_closed_duration,
            "max_eye_closed_duration": self.max_eye_closed_duration,
            "prolonged_closures_count": self.prolonged_closures_count,
            "closed_completed_duration": self.last_completed_closure_duration,
            "closed_completed_is_fatigue": self.last_completed_closure_was_fatigue,
            "distracted_now": self.distracted_now,
            "current_blinks": self.blinks_in_current_period,
            "baseline_blinks": self.baseline_blink_rate,
            "last_window_blinks": self.last_window_blinks,
            "windows_completed": self.windows_completed,
            "alert_msg": self.alert_msg,
            "ai_verified": self.ai_verified,
            "total_frames": self.total_frames,
            "focused_frames": self.focused_frames,
            "fatigued_frames": self.fatigued_frames,
            "distracted_frames": self.distracted_frames,
            "focus_pct": self.focus_pct,
            "fatigue_pct": self.fatigue_pct,
            "distraction_pct": self.distraction_pct,
            "total_warnings": self.total_warnings,
            "bbox": self.last_bbox,
            "iris_points": self.last_iris,
        }


# ============================================================
# Frame Analyzers (Portal 1-Student & Classroom Multi-Student)
# ============================================================

def decode_jpeg_data_url(data_str: str) -> Optional[np.ndarray]:
    """Decode a base64 JPEG data URL or raw base64 string into an OpenCV BGR image."""
    import base64

    if not data_str:
        return None
    if "," in data_str:
        data_str = data_str.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(data_str)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


class PortalMonitorProcessor:
    """Single-student webcam frame processor bound to one logged-in user."""

    def __init__(self, user_id: int, user_name: str, session_id: int, period_duration: int = 120):
        self.user = TrackedPersonState(
            track_id=0,
            name=user_name,
            user_id=user_id,
            session_id=session_id,
            period_duration=period_duration,
        )
        self._face_mesh = None
        self._lock = threading.Lock()

    def set_period_duration(self, seconds: int):
        self.user.set_period_duration(seconds)

    def process_frame(self, bgr_frame: np.ndarray) -> Tuple[dict, Optional[str]]:
        with self._lock:
            if self._face_mesh is None:
                self._face_mesh = ENGINE_RUNTIME.create_face_mesh(max_num_faces=1)

            h, w, _ = bgr_frame.shape
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb_frame)
            now = time.time()

            new_alert: Optional[str] = None
            faces_count = 0

            if results.multi_face_landmarks:
                faces_count = len(results.multi_face_landmarks)
                landmarks = results.multi_face_landmarks[0].landmark
                self.user.last_centroid = get_face_centroid(landmarks, w, h)
                new_alert = self.user.process_face(rgb_frame, landmarks, w, h, now)
            else:
                self.user.mark_missing(now)

            payload = self.user.to_dict(now)
            payload["faces_detected"] = faces_count
            payload["new_alert"] = new_alert
            return payload, new_alert

    def close(self):
        with self._lock:
            if self._face_mesh is not None:
                try:
                    self._face_mesh.close()
                except Exception:
                    pass
                self._face_mesh = None


class ClassroomMonitorProcessor:
    """Multi-student classroom camera processor (monitors up to 5 faces without student login)."""

    def __init__(self, max_faces: int = MAX_CLASSROOM_FACES, custom_names: Optional[List[str]] = None,
                 period_duration: int = 120):
        self.max_faces = max(1, min(MAX_CLASSROOM_FACES, int(max_faces)))
        self.period_duration = max(15, int(period_duration))
        self.custom_names = [n.strip() for n in (custom_names or []) if n and n.strip()]
        self.auto_assign = len(self.custom_names) == 0

        self.tracked_users: List[TrackedPersonState] = []
        if not self.auto_assign:
            for idx, name in enumerate(self.custom_names[: self.max_faces]):
                self.tracked_users.append(
                    TrackedPersonState(track_id=idx, name=name, period_duration=self.period_duration)
                )

        self._face_mesh = None
        self._face_mesh_max = self.max_faces
        self._lock = threading.Lock()

    def configure(self, max_faces: Optional[int] = None, custom_names: Optional[List[str]] = None,
                  period_duration: Optional[int] = None):
        with self._lock:
            if period_duration is not None:
                self.period_duration = max(15, int(period_duration))
                for u in self.tracked_users:
                    u.set_period_duration(self.period_duration)
            if max_faces is not None:
                new_max = max(1, min(MAX_CLASSROOM_FACES, int(max_faces)))
                if new_max != self.max_faces and self._face_mesh is not None:
                    try:
                        self._face_mesh.close()
                    except Exception:
                        pass
                    self._face_mesh = None
                self.max_faces = new_max
            if custom_names is not None:
                cleaned = [n.strip() for n in custom_names if n and n.strip()]
                if cleaned:
                    self.custom_names = cleaned[: self.max_faces]
                    self.auto_assign = False
                    # Rename existing or create slots
                    for i, name in enumerate(self.custom_names):
                        if i < len(self.tracked_users):
                            self.tracked_users[i].name = name
                        else:
                            self.tracked_users.append(
                                TrackedPersonState(track_id=i, name=name, period_duration=self.period_duration)
                            )

    def process_frame(self, bgr_frame: np.ndarray) -> Tuple[dict, List[dict]]:
        with self._lock:
            if self._face_mesh is None or self._face_mesh_max != self.max_faces:
                if self._face_mesh is not None:
                    try:
                        self._face_mesh.close()
                    except Exception:
                        pass
                self._face_mesh = ENGINE_RUNTIME.create_face_mesh(max_num_faces=self.max_faces)
                self._face_mesh_max = self.max_faces

            h, w, _ = bgr_frame.shape
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb_frame)
            now = time.time()

            detected_faces = []
            if results.multi_face_landmarks:
                for face_idx, face_landmarks in enumerate(results.multi_face_landmarks[: self.max_faces]):
                    landmarks = face_landmarks.landmark
                    centroid = get_face_centroid(landmarks, w, h)
                    detected_faces.append((centroid, landmarks, face_idx))

            face_centroids = [f[0] for f in detected_faces]
            # Scale matching threshold relative to frame width (120px on 640px frame)
            threshold = max(80, int(120 * (w / 640.0)))
            matches, unmatched_faces, unmatched_users = match_faces_to_users(
                face_centroids, self.tracked_users, threshold=threshold
            )

            alerts_emitted: List[dict] = []

            def _collect_user_events(u: TrackedPersonState, alert: Optional[str]):
                if alert:
                    alerts_emitted.append({
                        "student_name": u.name,
                        "warning_type": alert,
                        "warning_count": u.total_warnings,
                    })
                if u.last_completed_closure_duration is not None:
                    alerts_emitted.append({
                        "student_name": u.name,
                        "completed_closure_duration": u.last_completed_closure_duration,
                    })

            # Update previously matched tracked students
            for face_idx, user_idx in matches:
                user = self.tracked_users[user_idx]
                centroid, landmarks, _ = detected_faces[face_idx]
                user.last_centroid = centroid
                alert = user.process_face(rgb_frame, landmarks, w, h, now)
                _collect_user_events(user, alert)

            # Assign unmatched faces to available inactive user slots (or spawn auto slot up to max_faces)
            available_users = [self.tracked_users[ui] for ui in unmatched_users]
            for fi in unmatched_faces:
                centroid, landmarks, _ = detected_faces[fi]
                user = None
                if available_users:
                    user = available_users.pop(0)
                elif self.auto_assign and len(self.tracked_users) < self.max_faces:
                    idx = len(self.tracked_users)
                    user = TrackedPersonState(
                        track_id=idx,
                        name=f"Student {idx + 1}",
                        period_duration=self.period_duration,
                    )
                    self.tracked_users.append(user)

                if user is not None:
                    user.last_centroid = centroid
                    alert = user.process_face(rgb_frame, landmarks, w, h, now)
                    _collect_user_events(user, alert)

            # Mark remaining unmatched users as NO_FACE after 1 second
            for user in available_users:
                user.mark_missing(now)
                _collect_user_events(user, None)

            students_payload = [u.to_dict(now) for u in self.tracked_users]
            return {
                "faces_detected": len(detected_faces),
                "tracked_count": len(students_payload),
                "max_faces": self.max_faces,
                "students": students_payload,
                "alerts": alerts_emitted,
            }, alerts_emitted

    def get_snapshot(self) -> List[dict]:
        with self._lock:
            now = time.time()
            return [u.to_dict(now) for u in self.tracked_users]

    def close(self):
        with self._lock:
            if self._face_mesh is not None:
                try:
                    self._face_mesh.close()
                except Exception:
                    pass
                self._face_mesh = None
