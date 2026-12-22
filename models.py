from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Float, Boolean
from sqlalchemy.orm import relationship
import datetime
from database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    email = Column(String, index=True, nullable=True)
    role = Column(String) # 'teacher' or 'student'
    password_hash = Column(String, nullable=True)

    sessions = relationship("ClassSession", back_populates="student")
    fatigue_sessions = relationship("FatigueSession", back_populates="user")

class ClassSession(Base):
    __tablename__ = "class_sessions"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("users.id"))
    start_time = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String, default="active") # 'active', 'ended'

    student = relationship("User", back_populates="sessions")
    logs = relationship("FatigueLog", back_populates="session")

class FatigueLog(Base):
    __tablename__ = "fatigue_logs"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("class_sessions.id"))
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    warning_type = Column(String) # "MICRO-SLEEP", "DISTRACTED", "FATIGUE DETECTED"

    session = relationship("ClassSession", back_populates="logs")

class FatigueSession(Base):
    """Tracks cumulative per-user fatigue/focus stats for the current monitoring session."""
    __tablename__ = "fatigue_sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=True)

    source = Column(String, default="portal")  # 'portal', 'classroom', 'cli'
    display_name = Column(String, nullable=True)

    total_frames = Column(Integer, default=0)
    focused_frames = Column(Integer, default=0)
    fatigued_frames = Column(Integer, default=0)
    distracted_frames = Column(Integer, default=0)

    focus_percentage = Column(Float, default=0.0)
    fatigue_percentage = Column(Float, default=0.0)
    distraction_percentage = Column(Float, default=0.0)

    # Detailed biometric telemetry
    current_ear = Column(Float, default=0.0)
    gaze_ratio = Column(Float, default=1.0)
    current_blinks = Column(Integer, default=0)
    baseline_blinks = Column(Integer, default=0)
    eyes_closed = Column(Boolean, default=False)
    eye_closed_duration = Column(Float, default=0.0)
    last_eye_closed_duration = Column(Float, default=0.0)
    max_eye_closed_duration = Column(Float, default=0.0)
    prolonged_closures_count = Column(Integer, default=0)
    is_calibrating = Column(Boolean, default=True)
    calibration_remaining = Column(Integer, default=120)
    alert_message = Column(String, default="")
    ai_verified = Column(Boolean, default=False)

    total_warnings = Column(Integer, default=0)
    current_state = Column(String, default="UNKNOWN")  # CALIBRATING, FOCUSED, FATIGUED, DISTRACTED, NO_FACE
    is_active = Column(Boolean, default=True)

    started_at = Column(DateTime, default=datetime.datetime.utcnow)
    last_updated = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    user = relationship("User", back_populates="fatigue_sessions")
