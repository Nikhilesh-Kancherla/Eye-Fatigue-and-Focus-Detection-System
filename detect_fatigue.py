import cv2
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import mediapipe as mp
import time

IMG_SIZE = 96
MODEL_PATH = 'best_mobilenet_model.keras'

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

def main():
    # We no longer strictly need the neural model if we use Geometry, 
    # but we load it to keep the structure intact and perhaps use it as a fallback later.
    model = load_fatigue_model()
    
    mp_face_mesh = mp.solutions.face_mesh
    # refine_landmarks=True is CRITICAL for Iris tracking
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1, 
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
    
    # Blink Tracking State
    start_time = time.time()
    blinks_in_current_period = 0
    baseline_blink_rate = 0
    is_calibration_phase = True
    
    was_closed = False
    consecutive_closed_frames = 0
    consecutive_distracted_frames = 0
    
    status = "Calibrating..."
    alert_msg = ""
    period_duration = 60 # seconds

    # EAR Threshold (Adjust if necessary, usually ~0.2)
    EAR_THRESHOLD = 0.21

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1) # Mirror image
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb_frame)
        
        current_time = time.time()
        elapsed = current_time - start_time
        
        eyes_closed_this_frame = False
        distracted_this_frame = False
        face_detected = False

        if results.multi_face_landmarks:
            face_detected = True
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                
                # 1. Calculate EAR
                left_ear = get_ear(landmarks, LEFT_EYE_EAR)
                right_ear = get_ear(landmarks, RIGHT_EYE_EAR)
                avg_ear = (left_ear + right_ear) / 2.0
                
                if avg_ear < EAR_THRESHOLD:
                    eyes_closed_this_frame = True
                
                # 2. Calculate Gaze (Distraction)
                # Left eye corners: [33 (left/outer), 133 (right/inner)]
                left_gaze = get_gaze_ratio(landmarks, (33, 133), LEFT_PUPIL)
                # Right eye corners: [362 (left/inner), 263 (right/outer)]
                right_gaze = get_gaze_ratio(landmarks, (362, 263), RIGHT_PUPIL)
                avg_gaze = (left_gaze + right_gaze) / 2.0
                
                # Thresholds for looking away
                # Normal center is roughly 0.7 - 1.3
                if avg_gaze < 0.60 or avg_gaze > 1.60:
                    distracted_this_frame = True
                
                # Draw Iris for visual feedback
                for pt in [LEFT_PUPIL, RIGHT_PUPIL]:
                    px = int(landmarks[pt].x * w)
                    py = int(landmarks[pt].y * h)
                    color = (0, 165, 255) if distracted_this_frame else (0, 255, 0)
                    cv2.circle(frame, (px, py), 3, color, -1)

        # Blink Detection & Alert Logic
        if face_detected:
            # Handle Closure
            if eyes_closed_this_frame:
                consecutive_closed_frames += 1
                was_closed = True
                cv2.putText(frame, "STATE: EYES CLOSED", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                consecutive_closed_frames = 0
                if was_closed:
                    was_closed = False # Ended blink
                    blinks_in_current_period += 1
            
            # Handle Distraction (Gaze)
            if distracted_this_frame and not eyes_closed_this_frame:
                consecutive_distracted_frames += 1
            else:
                consecutive_distracted_frames = 0
                
            # Current Base State
            if not eyes_closed_this_frame:
                if consecutive_distracted_frames > 15:
                    cv2.putText(frame, "STATE: DISTRACTED (LOOKING AWAY)", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                else:
                    cv2.putText(frame, "STATE: FOCUSED", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
        else:
            cv2.putText(frame, "STATE: NO FACE DETECTED", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            
        # Immediate Continuous Fatigue Alert
        if consecutive_closed_frames > 20: # Approx 1-2 seconds of closed eyes
            cv2.putText(frame, "!!! FATIGUE DETECTED !!!", (w // 2 - 200, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

        # Time Period Management (Rolling 60s windows)
        if elapsed >= period_duration:
            if is_calibration_phase:
                baseline_blink_rate = blinks_in_current_period
                is_calibration_phase = False
                status = "Monitoring Active"
                print(f"Calibration finished. Baseline blinks/min: {baseline_blink_rate}")
            else:
                current_blink_rate = blinks_in_current_period
                if current_blink_rate > (baseline_blink_rate * 1.5):
                    alert_msg = f"FATIGUE / NOT FOCUSED! (High Blinking: {current_blink_rate} vs {baseline_blink_rate})"
                elif current_blink_rate < (baseline_blink_rate * 0.5) and baseline_blink_rate > 5:
                    alert_msg = f"MICRO-SLEEP/STARING! (Low Blinking: {current_blink_rate} vs {baseline_blink_rate})"
                else:
                    alert_msg = f"Normal (Blinks: {current_blink_rate} vs {baseline_blink_rate})"
                
                print(alert_msg)
            
            # Reset period
            start_time = time.time()
            blinks_in_current_period = 0
        
        # Fast Alert Clearing (Clear the "Not Focused" message if 15 seconds pass in the new interval)
        if not is_calibration_phase and elapsed > 15 and ("FATIGUE" in alert_msg or "STARING" in alert_msg):
            alert_msg = "Normal (Recovering Focus...)"

        # UI Overlay
        phase_str = "Phase: Calibration (0-60s)" if is_calibration_phase else "Phase: Monitoring"
        cv2.putText(frame, phase_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Time: {int(elapsed)}/{period_duration}s", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Current Blinks: {blinks_in_current_period}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if not is_calibration_phase:
            cv2.putText(frame, f"Baseline Blinks: {baseline_blink_rate}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if alert_msg:
                # Color code real-time dynamic text
                color = (0, 255, 0) if "Normal" in alert_msg else (0, 0, 255)
                cv2.putText(frame, alert_msg, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow('Eye Fatigue & Blink Monitor', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
