from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import List, Dict
import datetime
import json
import asyncio
import os
import time
import uuid

import models
import ai_models  # AI feature models
import schemas
from database import engine, get_db, SessionLocal
from fatigue_engine import (
    ENGINE_RUNTIME,
    PortalMonitorProcessor,
    ClassroomMonitorProcessor,
    decode_jpeg_data_url,
)

# Auto-create all tables (existing + AI features)
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="FocusAI - Smart Classroom Portal")

# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Include AI routes
from ai_routes import router as ai_router
app.include_router(ai_router)

# Allow Frontend to communicate properly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active in-memory classroom multi-student camera monitors (teacher live class mode)
CLASSROOM_MONITORS: Dict[str, ClassroomMonitorProcessor] = {}


def _ensure_db_columns():
    """Safely add new biometric columns to existing SQLite tables if missing."""
    required_user_cols = {
        "email": "VARCHAR",
    }
    required_fs_cols = {
        "source": "VARCHAR DEFAULT 'portal'",
        "display_name": "VARCHAR",
        "current_ear": "FLOAT DEFAULT 0.0",
        "gaze_ratio": "FLOAT DEFAULT 1.0",
        "current_blinks": "INTEGER DEFAULT 0",
        "baseline_blinks": "INTEGER DEFAULT 0",
        "eyes_closed": "BOOLEAN DEFAULT 0",
        "eye_closed_duration": "FLOAT DEFAULT 0.0",
        "last_eye_closed_duration": "FLOAT DEFAULT 0.0",
        "max_eye_closed_duration": "FLOAT DEFAULT 0.0",
        "prolonged_closures_count": "INTEGER DEFAULT 0",
        "is_calibrating": "BOOLEAN DEFAULT 1",
        "calibration_remaining": "INTEGER DEFAULT 120",
        "alert_message": "VARCHAR DEFAULT ''",
        "ai_verified": "BOOLEAN DEFAULT 0",
    }
    with engine.begin() as conn:
        existing_u = {r[1] for r in conn.execute(text("PRAGMA table_info(users)")).fetchall()}
        for col, col_type in required_user_cols.items():
            if col not in existing_u:
                conn.execute(text(f"ALTER TABLE users ADD COLUMN {col} {col_type}"))

        existing_fs = {r[1] for r in conn.execute(text("PRAGMA table_info(fatigue_sessions)")).fetchall()}
        for col, col_type in required_fs_cols.items():
            if col not in existing_fs:
                conn.execute(text(f"ALTER TABLE fatigue_sessions ADD COLUMN {col} {col_type}"))


@app.on_event("startup")
def seed_database():
    _ensure_db_columns()
    with Session(engine) as db:
        # Wipe all previous session logs for a clean startup demo
        db.execute(text("DELETE FROM fatigue_logs"))
        try:
            db.execute(text("DELETE FROM fatigue_sessions"))
        except Exception:
            pass
        db.commit()
    # Warm up MediaPipe + MobileNetV2 in background without delaying server startup
    ENGINE_RUNTIME.warmup_async()

templates = Jinja2Templates(directory="templates")

# --- Frontend Routes ---
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

@app.get("/teacher", response_class=HTMLResponse)
@app.get("/teacher_dashboard", response_class=HTMLResponse)
@app.get("/teacher-dashboard", response_class=HTMLResponse)
async def teacher_dashboard(request: Request):
    return templates.TemplateResponse("teacher_dashboard_new.html", {"request": request})

@app.get("/student", response_class=HTMLResponse)
@app.get("/student/", response_class=HTMLResponse)
@app.get("/student-portal", response_class=HTMLResponse)
@app.get("/student_portal", response_class=HTMLResponse)
@app.get("/student-dashboard", response_class=HTMLResponse)
@app.get("/student_dashboard", response_class=HTMLResponse)
@app.get("/students", response_class=HTMLResponse)
@app.get("/student/{student_id}", response_class=HTMLResponse)
async def student_portal(request: Request, student_id: int = None, db: Session = Depends(get_db)):
    if student_id:
        user = db.query(models.User).filter(models.User.id == student_id).first()
    else:
        user = db.query(models.User).filter(models.User.role == "student").first()
    if not user:
        user = db.query(models.User).first()
    if not user:
        class FallbackUser:
            id = student_id or 1
            name = "Student"
            role = "student"
        user = FallbackUser()
    return templates.TemplateResponse("student_dashboard.html", {"request": request, "user": user})

# --- WebSocket Connection Manager for Teachers ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        if websocket not in self.active_connections:
            self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        dead: List[WebSocket] = []
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                dead.append(connection)
        for conn in dead:
            self.disconnect(conn)


manager = ConnectionManager()


async def _broadcast_teacher_notification(event: str, student_name: str, message: str,
                                          user_id: int = None, student_email: str = None,
                                          source: str = "portal"):
    payload = {
        "type": "STUDENT_NOTIFICATION",
        "event": event,
        "user_id": user_id,
        "student_name": student_name,
        "student_email": student_email,
        "source": source,
        "message": message,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    }
    await manager.broadcast(json.dumps(payload))


async def _broadcast_overview_now():
    with SessionLocal() as db:
        overview = _get_class_overview(db)
    await manager.broadcast(json.dumps({"type": "STATS_UPDATE", "data": overview}))


@app.get("/api/monitoring/engine-status")
def get_monitoring_engine_status():
    """Report readiness of MediaPipe FaceMesh & MobileNetV2 verification models."""
    return ENGINE_RUNTIME.status


@app.websocket("/ws/teacher")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


# --- Student Portal Live Webcam WebSocket ---
def _start_portal_monitoring_db(user_id: int, period_duration: int):
    with SessionLocal() as db:
        user = db.query(models.User).filter(models.User.id == user_id).first()
        user_name = user.name if user else f"Student #{user_id}"
        user_email = user.email if user else None

        # End any previous active portal sessions for this student
        db.query(models.FatigueSession).filter(
            models.FatigueSession.user_id == user_id,
            models.FatigueSession.is_active == True,
        ).update({"is_active": False})

        class_session = models.ClassSession(student_id=user_id, status="active")
        db.add(class_session)
        db.commit()
        db.refresh(class_session)

        fatigue_session = models.FatigueSession(
            user_id=user_id,
            source="portal",
            display_name=user_name,
            is_active=True,
            is_calibrating=True,
            calibration_remaining=period_duration,
            current_state="CALIBRATING",
            alert_message="Calibrating baseline...",
        )
        db.add(fatigue_session)
        db.commit()
        db.refresh(fatigue_session)
        return class_session.id, fatigue_session.id, user_name, user_email


def _sync_portal_monitoring_db(fatigue_session_id: int, state, is_active: bool = True):
    with SessionLocal() as db:
        fs = db.query(models.FatigueSession).filter(models.FatigueSession.id == fatigue_session_id).first()
        if not fs:
            return
        _, remaining = state.get_timing()
        fs.total_frames = state.total_frames
        fs.focused_frames = state.focused_frames
        fs.fatigued_frames = state.fatigued_frames
        fs.distracted_frames = state.distracted_frames
        fs.total_warnings = state.total_warnings
        fs.current_state = state.current_state
        fs.current_ear = state.current_ear
        fs.gaze_ratio = state.current_gaze
        fs.current_blinks = state.blinks_in_current_period
        fs.baseline_blinks = state.baseline_blink_rate
        fs.eyes_closed = state.eyes_closed
        fs.eye_closed_duration = state.eye_closed_duration
        fs.last_eye_closed_duration = state.last_eye_closed_duration
        fs.max_eye_closed_duration = state.max_eye_closed_duration
        fs.prolonged_closures_count = state.prolonged_closures_count
        fs.is_calibrating = state.is_calibration_phase
        fs.calibration_remaining = remaining if state.is_calibration_phase else 0
        fs.alert_message = state.alert_msg
        fs.ai_verified = state.ai_verified
        fs.is_active = is_active

        if not state.is_calibration_phase and state.total_frames > 0:
            fs.focus_percentage = round((state.focused_frames / state.total_frames) * 100, 1)
            fs.fatigue_percentage = round((state.fatigued_frames / state.total_frames) * 100, 1)
            fs.distraction_percentage = round((state.distracted_frames / state.total_frames) * 100, 1)
        else:
            fs.focus_percentage = 0.0
            fs.fatigue_percentage = 0.0
            fs.distraction_percentage = 0.0
        db.commit()


def _record_portal_warning_db(class_session_id: int, warning_type: str):
    with SessionLocal() as db:
        db_log = models.FatigueLog(session_id=class_session_id, warning_type=warning_type)
        db.add(db_log)
        db.commit()
        db.refresh(db_log)
        count = db.query(models.FatigueLog).filter(models.FatigueLog.session_id == class_session_id).count()
        return db_log.id, count


def _update_portal_warning_db(log_id: int, warning_type: str):
    with SessionLocal() as db:
        row = db.query(models.FatigueLog).filter(models.FatigueLog.id == log_id).first()
        if row:
            row.warning_type = warning_type
            db.commit()


def _close_class_session_db(class_session_id: int):
    with SessionLocal() as db:
        cs = db.query(models.ClassSession).filter(models.ClassSession.id == class_session_id).first()
        if cs:
            cs.status = "ended"
            db.commit()


@app.websocket("/ws/monitor/student/{user_id}")
async def student_camera_monitor_ws(websocket: WebSocket, user_id: int, period: int = 120):
    await websocket.accept()
    period_duration = 120
    class_session_id, fatigue_session_id, user_name, user_email = await asyncio.to_thread(
        _start_portal_monitoring_db, user_id, period_duration
    )
    processor = PortalMonitorProcessor(
        user_id=user_id,
        user_name=user_name,
        session_id=class_session_id,
        period_duration=period_duration,
    )

    # Notify Teacher Dashboard immediately when student starts camera
    await _broadcast_teacher_notification(
        event="CAMERA_STARTED",
        student_name=user_name,
        student_email=user_email,
        user_id=user_id,
        source="portal",
        message=f"started live camera monitoring (Calibration: {period_duration}s)",
    )
    await _broadcast_overview_now()

    await websocket.send_text(json.dumps({
        "type": "ENGINE_STATUS",
        "ready": ENGINE_RUNTIME.is_mediapipe_ready,
        "message": "Monitoring Ready" if ENGINE_RUNTIME.is_mediapipe_ready else "Initializing AI Eye Tracker (first load)...",
        "session_id": class_session_id,
        "fatigue_session_id": fatigue_session_id,
    }))

    last_sync_ts = time.time()
    last_state = processor.user.current_state
    last_baseline = processor.user.baseline_blink_rate
    was_calibrating = processor.user.is_calibration_phase
    active_closure_log_id = None

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "frame")

            if msg_type == "config":
                continue

            if msg_type != "frame":
                continue

            bgr_frame = await asyncio.to_thread(decode_jpeg_data_url, msg.get("image", ""))
            if bgr_frame is None:
                continue

            payload, new_alert = await asyncio.to_thread(processor.process_frame, bgr_frame)

            if new_alert:
                log_id, warning_count = await asyncio.to_thread(
                    _record_portal_warning_db, class_session_id, new_alert
                )
                if new_alert.startswith("HIGHLY FATIGUED") and "High Blink" not in new_alert:
                    active_closure_log_id = log_id
                await manager.broadcast(json.dumps({
                    "type": "CRITICAL_ALERT",
                    "student_name": user_name,
                    "user_id": user_id,
                    "warning_count": warning_count,
                    "latest_warning": new_alert,
                    "eye_closed_duration": payload.get("eye_closed_duration", 0.0),
                    "source": "portal",
                }))

            completed_dur = payload.get("closed_completed_duration")
            if completed_dur is not None:
                if payload.get("closed_completed_is_fatigue"):
                    ai_suffix = " (AI Verified)" if processor.user.last_completed_closure_ai_verified else ""
                    final_msg = f"HIGHLY FATIGUED - Eyes Closed {completed_dur:.1f}s{ai_suffix}"
                    if active_closure_log_id is not None:
                        await asyncio.to_thread(_update_portal_warning_db, active_closure_log_id, final_msg)
                        active_closure_log_id = None
                    else:
                        await asyncio.to_thread(_record_portal_warning_db, class_session_id, final_msg)
                await _broadcast_teacher_notification(
                    event="CLOSURE_DURATION",
                    student_name=user_name,
                    student_email=user_email,
                    user_id=user_id,
                    source="portal",
                    message=f"closed eyes for {completed_dur:.1f}s",
                )

            now = time.time()
            just_calibrated = was_calibrating and not payload["is_calibrating"]
            if just_calibrated:
                was_calibrating = False
                payload["calibration_completed"] = True
                await _broadcast_teacher_notification(
                    event="CALIBRATION_COMPLETE",
                    student_name=user_name,
                    student_email=user_email,
                    user_id=user_id,
                    source="portal",
                    message=f"baseline calibrated ({payload['baseline_blinks']} blinks / {payload['period_duration']}s)",
                )

            baseline_changed = payload.get("baseline_blinks") != last_baseline
            prolonged_tick = payload.get("eyes_closed") and payload.get("eye_closed_duration", 0.0) >= 2.0 and (now - last_sync_ts) >= 0.6
            if (
                just_calibrated
                or baseline_changed
                or prolonged_tick
                or completed_dur is not None
                or (now - last_sync_ts) >= 1.5
                or payload["current_state"] != last_state
                or new_alert
            ):
                await asyncio.to_thread(_sync_portal_monitoring_db, fatigue_session_id, processor.user, True)
                await _broadcast_overview_now()
                last_sync_ts = now
                last_state = payload["current_state"]
                last_baseline = payload.get("baseline_blinks")

            await websocket.send_text(json.dumps({
                "type": "FRAME_RESULT",
                "ready": True,
                "data": payload,
            }))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"type": "ERROR", "message": str(exc)}))
        except Exception:
            pass
    finally:
        if active_closure_log_id is not None and processor.user.closed_since_ts is not None:
            final_dur = round(max(10.0, time.time() - processor.user.closed_since_ts), 1)
            processor.user.last_eye_closed_duration = final_dur
            processor.user.max_eye_closed_duration = max(processor.user.max_eye_closed_duration, final_dur)
            processor.user.eye_closed_duration = 0.0
            ai_suffix = " (AI Verified)" if processor.user.ai_verified else ""
            await asyncio.to_thread(
                _update_portal_warning_db, active_closure_log_id, f"HIGHLY FATIGUED - Eyes Closed {final_dur:.1f}s{ai_suffix}"
            )
        await asyncio.to_thread(_sync_portal_monitoring_db, fatigue_session_id, processor.user, False)
        await asyncio.to_thread(_close_class_session_db, class_session_id)
        processor.close()
        await _broadcast_teacher_notification(
            event="CAMERA_STOPPED",
            student_name=user_name,
            student_email=user_email,
            user_id=user_id,
            source="portal",
            message="stopped camera monitoring",
        )
        await _broadcast_overview_now()


# --- Teacher Classroom Multi-Student Camera WebSocket (No Student Login Required) ---
@app.websocket("/ws/monitor/classroom")
async def classroom_camera_monitor_ws(websocket: WebSocket, max_faces: int = 5, period: int = 120):
    await websocket.accept()
    conn_id = str(uuid.uuid4())
    period_duration = 120
    processor = ClassroomMonitorProcessor(max_faces=max_faces, period_duration=period_duration)
    CLASSROOM_MONITORS[conn_id] = processor

    await _broadcast_teacher_notification(
        event="CLASSROOM_STARTED",
        student_name="Classroom Camera",
        source="classroom",
        message=f"started live classroom monitor (up to {processor.max_faces} students, {period_duration}s baseline)",
    )
    await _broadcast_overview_now()

    await websocket.send_text(json.dumps({
        "type": "ENGINE_STATUS",
        "ready": ENGINE_RUNTIME.is_mediapipe_ready,
        "message": "Classroom Monitor Ready" if ENGINE_RUNTIME.is_mediapipe_ready else "Initializing Multi-Face AI Tracker...",
    }))

    last_sync_ts = time.time()
    last_signature = ""

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "frame")

            if msg_type == "config":
                names = msg.get("names")
                mf = msg.get("max_faces")
                processor.configure(max_faces=mf, custom_names=names, period_duration=120)
                await _broadcast_overview_now()
                continue

            if msg_type != "frame":
                continue

            bgr_frame = await asyncio.to_thread(decode_jpeg_data_url, msg.get("image", ""))
            if bgr_frame is None:
                continue

            result, alerts = await asyncio.to_thread(processor.process_frame, bgr_frame)

            for alert in alerts:
                if "warning_type" in alert:
                    await manager.broadcast(json.dumps({
                        "type": "CRITICAL_ALERT",
                        "student_name": alert["student_name"],
                        "warning_count": alert["warning_count"],
                        "latest_warning": alert["warning_type"],
                        "source": "classroom",
                    }))
                elif "completed_closure_duration" in alert:
                    await _broadcast_teacher_notification(
                        event="CLOSURE_DURATION",
                        student_name=alert["student_name"],
                        source="classroom",
                        message=f"closed eyes for {alert['completed_closure_duration']:.1f}s",
                    )

            now = time.time()
            sig = "|".join(f"{s['name']}:{s['current_state']}:{s['is_calibrating']}" for s in result["students"])
            any_prolonged = any(s.get("eyes_closed") and s.get("eye_closed_duration", 0.0) >= 2.0 for s in result["students"])
            if (now - last_sync_ts) >= (0.6 if any_prolonged else 1.5) or sig != last_signature or alerts:
                await _broadcast_overview_now()
                last_sync_ts = now
                last_signature = sig

            await websocket.send_text(json.dumps({
                "type": "CLASSROOM_FRAME_RESULT",
                "ready": True,
                "data": result,
            }))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"type": "ERROR", "message": str(exc)}))
        except Exception:
            pass
    finally:
        CLASSROOM_MONITORS.pop(conn_id, None)
        processor.close()
        await _broadcast_teacher_notification(
            event="CLASSROOM_STOPPED",
            student_name="Classroom Camera",
            source="classroom",
            message="stopped classroom multi-student camera monitoring",
        )
        await _broadcast_overview_now()

# --- Authentication / Login Endpoint ---
@app.post("/api/auth/login", response_model=schemas.LoginResponse)
@app.post("/api/login", response_model=schemas.LoginResponse)
def login_or_register(req: schemas.LoginRequest, db: Session = Depends(get_db)):
    name = req.name.strip()
    email = req.email.strip().lower()
    role = req.role.strip().lower()
    
    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    if not email:
        raise HTTPException(status_code=400, detail="Gmail / Email is required")
    
    # 1. Search for existing user by email
    user = db.query(models.User).filter(models.User.email == email).first()
    
    # 2. If not found by email, search by name & role
    if not user:
        user = db.query(models.User).filter(models.User.name.ilike(name), models.User.role == role).first()
        
    if user:
        # Update user name & email
        user.name = name
        user.email = email
        user.role = role
        db.commit()
        db.refresh(user)
    else:
        # Create brand-new user with provided name and Gmail
        user = models.User(
            name=name,
            email=email,
            role=role,
            password_hash="auto"
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        
    redirect_url = f"/student/{user.id}" if role == "student" else "/teacher"
    return {
        "success": True,
        "user_id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "redirect_url": redirect_url
    }

# --- REST Endpoints ---

@app.post("/users/", response_model=schemas.UserResponse)
def create_user(user: schemas.UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(models.User).filter(models.User.name == user.name).first()
    if db_user:
        if user.email:
            db_user.email = user.email
        db.commit()
        db.refresh(db_user)
        return db_user
    db_user = models.User(name=user.name, email=user.email, role=user.role, password_hash=user.password or "auto")
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

@app.get("/users/{user_id}", response_model=schemas.UserResponse)
def get_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if not user:
         raise HTTPException(status_code=404, detail="User not found")
    return user

@app.post("/sessions/", response_model=schemas.SessionResponse)
def create_session(session: schemas.SessionCreate, db: Session = Depends(get_db)):
    db_session = models.ClassSession(student_id=session.student_id)
    db.add(db_session)
    db.commit()
    db.refresh(db_session)
    return db_session

@app.post("/logs/", response_model=schemas.FatigueLogResponse)
async def log_fatigue_event(log: schemas.FatigueLogCreate, db: Session = Depends(get_db)):
    # 1. Save Log permanently to SQLite
    db_log = models.FatigueLog(session_id=log.session_id, warning_type=log.warning_type)
    db.add(db_log)
    db.commit()
    db.refresh(db_log)

    # 2. Total Warnings Tracker
    # Count how many warnings this student has hit just for context
    warning_count = db.query(models.FatigueLog).filter(models.FatigueLog.session_id == log.session_id).count()

    # Get Student Name for the Alert
    session_info = db.query(models.ClassSession).filter(models.ClassSession.id == log.session_id).first()
    student_name = "Unknown"
    if session_info:
        student_info = db.query(models.User).filter(models.User.id == session_info.student_id).first()
        if student_info:
            student_name = student_info.name
    
    # 3. Fire WebSocket directly to Teacher's screen instantly for EVERY warning!
    alert_msg = {
        "type": "CRITICAL_ALERT",
        "student_name": student_name,
        "warning_count": warning_count,
        "latest_warning": log.warning_type
    }
    await manager.broadcast(json.dumps(alert_msg))

    return db_log

# --- Multi-User Registration Endpoint ---
@app.post("/api/register-users", response_model=schemas.RegisterUsersResponse)
def register_users(req: schemas.RegisterUsersRequest, db: Session = Depends(get_db)):
    """Register multiple users at once. Creates User + ClassSession + FatigueSession records.
    If a user with the same name exists, reuses them. Returns mapping of name → session_id."""
    
    result_users = []
    
    for name in req.names:
        # Check if user already exists
        existing_user = db.query(models.User).filter(models.User.name == name).first()
        
        if existing_user:
            user = existing_user
        else:
            user = models.User(name=name, role="student", password_hash="auto")
            db.add(user)
            db.commit()
            db.refresh(user)
        
        # Create a new ClassSession for this monitoring run
        session = models.ClassSession(student_id=user.id, status="active")
        db.add(session)
        db.commit()
        db.refresh(session)
        
        # Create a FatigueSession for tracking stats
        fatigue_session = models.FatigueSession(user_id=user.id, source="cli", display_name=user.name, is_active=True)
        db.add(fatigue_session)
        db.commit()
        db.refresh(fatigue_session)
        
        result_users.append(schemas.UserSessionMapping(
            user_id=user.id,
            session_id=session.id,
            name=user.name
        ))
    
    return schemas.RegisterUsersResponse(users=result_users)


# --- Stats Update Endpoint (called by detect_fatigue.py) ---
@app.post("/api/stats/update")
async def update_stats(bulk: schemas.BulkStatsUpdate, db: Session = Depends(get_db)):
    """Receive per-user frame stats from the detection engine and update the database."""
    
    for update in bulk.updates:
        fatigue_session = db.query(models.FatigueSession).filter(
            models.FatigueSession.user_id == update.user_id,
            models.FatigueSession.is_active == True
        ).first()
        
        if fatigue_session:
            fatigue_session.source = fatigue_session.source or "cli"
            fatigue_session.total_frames = update.total_frames
            fatigue_session.focused_frames = update.focused_frames
            fatigue_session.fatigued_frames = update.fatigued_frames
            fatigue_session.distracted_frames = update.distracted_frames
            fatigue_session.total_warnings = update.total_warnings
            fatigue_session.current_state = update.current_state
            fatigue_session.is_calibrating = (update.total_frames == 0)
            
            # Calculate percentages
            total = update.total_frames if update.total_frames > 0 else 1
            fatigue_session.focus_percentage = round((update.focused_frames / total) * 100, 1)
            fatigue_session.fatigue_percentage = round((update.fatigued_frames / total) * 100, 1)
            fatigue_session.distraction_percentage = round((update.distracted_frames / total) * 100, 1)
            
            db.commit()
    
    # Broadcast updated stats to teacher dashboard via WebSocket
    overview = _get_class_overview(db)
    await manager.broadcast(json.dumps({"type": "STATS_UPDATE", "data": overview}))
    
    return {"status": "ok"}


# --- Stats Overview Endpoint ---
@app.get("/api/stats/overview")
def get_stats_overview(db: Session = Depends(get_db)):
    """Returns class-wide analytics: per-user focus/fatigue percentages + overall averages."""
    return _get_class_overview(db)


@app.get("/api/stats/user/{user_id}")
def get_user_stats(user_id: int, db: Session = Depends(get_db)):
    """Returns detailed fatigue & biometric stats plus alert history for a single student."""
    fatigue_session = db.query(models.FatigueSession).filter(
        models.FatigueSession.user_id == user_id,
        models.FatigueSession.is_active == True
    ).first()
    
    if not fatigue_session:
        fatigue_session = db.query(models.FatigueSession).filter(
            models.FatigueSession.user_id == user_id
        ).order_by(models.FatigueSession.id.desc()).first()

    user = db.query(models.User).filter(models.User.id == user_id).first()
    user_name = user.name if user else f"Student #{user_id}"

    # Recent alert logs for this student across recent sessions
    session_ids = [
        cs.id for cs in db.query(models.ClassSession.id).filter(
            models.ClassSession.student_id == user_id
        ).order_by(models.ClassSession.id.desc()).limit(10).all()
    ]
    recent_logs = []
    if session_ids:
        logs = db.query(models.FatigueLog).filter(
            models.FatigueLog.session_id.in_(session_ids)
        ).order_by(models.FatigueLog.id.desc()).limit(20).all()
        recent_logs = [
            {
                "id": l.id,
                "warning_type": l.warning_type,
                "timestamp": (l.timestamp.isoformat() + "Z") if l.timestamp else "",
            }
            for l in logs
        ]

    if fatigue_session:
        is_calibrating = bool(fatigue_session.is_calibrating)
        has_calculated = (fatigue_session.total_frames > 0) and (not is_calibrating)
        is_active = bool(fatigue_session.is_active)

        if has_calculated:
            closed_dur_db = round(fatigue_session.eye_closed_duration or 0.0, 1)
            live_attn = (
                f"STATE: EYES CLOSED ({closed_dur_db:.1f}s)" if fatigue_session.eyes_closed
                else "STATE: DISTRACTED (LOOKING AWAY)" if fatigue_session.current_state == "DISTRACTED"
                else "STATE: NO FACE DETECTED" if fatigue_session.current_state == "NO_FACE"
                else "STATE: FOCUSED"
            )
            return {
                "user_id": user_id,
                "user_name": user_name,
                "has_data": True,
                "is_calibrating": False,
                "calibration_remaining": 0,
                "calibration_elapsed": 120,
                "period_duration": 120,
                "phase": "Monitoring Active (120s)" if is_active else "Last Session Recorded",
                "focus_pct": fatigue_session.focus_percentage,
                "fatigue_pct": fatigue_session.fatigue_percentage,
                "distraction_pct": fatigue_session.distraction_percentage,
                "total_warnings": fatigue_session.total_warnings,
                "current_state": fatigue_session.current_state,
                "live_attention_state": live_attn,
                "total_frames": fatigue_session.total_frames,
                "focused_frames": fatigue_session.focused_frames,
                "fatigued_frames": fatigue_session.fatigued_frames,
                "distracted_frames": fatigue_session.distracted_frames,
                "current_blinks": fatigue_session.current_blinks or 0,
                "baseline_blinks": fatigue_session.baseline_blinks or 0,
                "eyes_closed": bool(fatigue_session.eyes_closed),
                "eye_closed_duration": closed_dur_db,
                "last_eye_closed_duration": round(fatigue_session.last_eye_closed_duration or 0.0, 1),
                "max_eye_closed_duration": round(fatigue_session.max_eye_closed_duration or 0.0, 1),
                "prolonged_closures_count": fatigue_session.prolonged_closures_count or 0,
                "alert_msg": fatigue_session.alert_message or "Normal",
                "ai_verified": bool(fatigue_session.ai_verified),
                "source": fatigue_session.source or "portal",
                "is_active": is_active,
                "recent_logs": recent_logs,
            }

        if is_active:
            rem = fatigue_session.calibration_remaining or 0
            closed_dur_db = round(fatigue_session.eye_closed_duration or 0.0, 1)
            live_attn = (
                f"STATE: EYES CLOSED ({closed_dur_db:.1f}s)" if fatigue_session.eyes_closed
                else "STATE: DISTRACTED (LOOKING AWAY)" if fatigue_session.current_state == "DISTRACTED"
                else "STATE: NO FACE DETECTED" if fatigue_session.current_state == "NO_FACE"
                else "STATE: FOCUSED"
            )
            return {
                "user_id": user_id,
                "user_name": user_name,
                "has_data": False,
                "is_calibrating": is_calibrating,
                "calibration_remaining": rem,
                "calibration_elapsed": max(0, 120 - rem),
                "period_duration": 120,
                "phase": "Calibration (0-120s)" if is_calibrating else "Monitoring Active (120s)",
                "focus_pct": None,
                "fatigue_pct": None,
                "distraction_pct": None,
                "total_warnings": fatigue_session.total_warnings or 0,
                "current_state": fatigue_session.current_state or "CALIBRATING",
                "live_attention_state": live_attn,
                "total_frames": fatigue_session.total_frames or 0,
                "focused_frames": fatigue_session.focused_frames or 0,
                "fatigued_frames": fatigue_session.fatigued_frames or 0,
                "distracted_frames": fatigue_session.distracted_frames or 0,
                "current_blinks": fatigue_session.current_blinks or 0,
                "baseline_blinks": fatigue_session.baseline_blinks or 0,
                "eyes_closed": bool(fatigue_session.eyes_closed),
                "eye_closed_duration": closed_dur_db,
                "last_eye_closed_duration": round(fatigue_session.last_eye_closed_duration or 0.0, 1),
                "max_eye_closed_duration": round(fatigue_session.max_eye_closed_duration or 0.0, 1),
                "prolonged_closures_count": fatigue_session.prolonged_closures_count or 0,
                "alert_msg": fatigue_session.alert_message or "Calibrating baseline (0-120s)...",
                "ai_verified": bool(fatigue_session.ai_verified),
                "source": fatigue_session.source or "portal",
                "is_active": True,
                "recent_logs": recent_logs,
            }

    return {
        "user_id": user_id,
        "user_name": user_name,
        "has_data": False,
        "is_calibrating": False,
        "calibration_remaining": 0,
        "calibration_elapsed": 0,
        "period_duration": 120,
        "phase": "Standby",
        "focus_pct": None,
        "fatigue_pct": None,
        "distraction_pct": None,
        "total_warnings": 0,
        "current_state": "Not Monitored",
        "live_attention_state": "Standby",
        "total_frames": 0,
        "focused_frames": 0,
        "fatigued_frames": 0,
        "distracted_frames": 0,
        "current_blinks": 0,
        "baseline_blinks": 0,
        "eyes_closed": False,
        "eye_closed_duration": 0.0,
        "last_eye_closed_duration": 0.0,
        "max_eye_closed_duration": 0.0,
        "prolonged_closures_count": 0,
        "alert_msg": "",
        "ai_verified": False,
        "source": "portal",
        "is_active": False,
        "recent_logs": recent_logs,
    }


def _get_class_overview(db: Session) -> dict:
    """Build combined class overview from logged-in portal/CLI students + unlinked classroom camera faces."""
    active_sessions = db.query(models.FatigueSession).filter(
        models.FatigueSession.is_active == True
    ).all()

    users_data = []

    for fs in active_sessions:
        user = db.query(models.User).filter(models.User.id == fs.user_id).first() if fs.user_id else None
        display_name = (user.name if user else None) or fs.display_name or f"Student #{fs.user_id}"
        is_cal = bool(fs.is_calibrating) or (fs.total_frames == 0)
        rem = fs.calibration_remaining or 0
        closed_dur_db = round(fs.eye_closed_duration or 0.0, 1)
        live_attn = (
            f"EYES CLOSED ({closed_dur_db:.1f}s)" if fs.eyes_closed
            else "DISTRACTED" if fs.current_state == "DISTRACTED"
            else "NO FACE" if fs.current_state == "NO_FACE"
            else "FOCUSED"
        )

        users_data.append({
            "user_id": fs.user_id,
            "user_name": display_name,
            "source": fs.source or "portal",
            "is_calibrating": is_cal,
            "calibration_remaining": rem,
            "calibration_elapsed": max(0, 120 - rem) if is_cal else 0,
            "period_duration": 120,
            "focus_pct": None if is_cal else fs.focus_percentage,
            "fatigue_pct": None if is_cal else fs.fatigue_percentage,
            "distraction_pct": None if is_cal else fs.distraction_percentage,
            "total_warnings": fs.total_warnings or 0,
            "current_state": fs.current_state or "CALIBRATING",
            "live_attention_state": live_attn,
            "current_blinks": fs.current_blinks or 0,
            "baseline_blinks": fs.baseline_blinks or 0,
            "eyes_closed": bool(fs.eyes_closed),
            "eye_closed_duration": closed_dur_db,
            "last_eye_closed_duration": round(fs.last_eye_closed_duration or 0.0, 1),
            "max_eye_closed_duration": round(fs.max_eye_closed_duration or 0.0, 1),
            "prolonged_closures_count": fs.prolonged_closures_count or 0,
            "alert_message": fs.alert_message or "",
            "ai_verified": bool(fs.ai_verified),
            "total_frames": fs.total_frames or 0,
        })

    # Merge active unlinked Classroom Multi-Student faces
    for processor in list(CLASSROOM_MONITORS.values()):
        for s in processor.get_snapshot():
            users_data.append({
                "user_id": None,
                "track_id": s["track_id"],
                "user_name": s["name"],
                "source": "classroom",
                "color": s["color"],
                "is_calibrating": s["is_calibrating"],
                "calibration_remaining": s["calibration_remaining"],
                "calibration_elapsed": s["calibration_elapsed"],
                "period_duration": s["period_duration"],
                "focus_pct": s["focus_pct"],
                "fatigue_pct": s["fatigue_pct"],
                "distraction_pct": s["distraction_pct"],
                "total_warnings": s["total_warnings"],
                "current_state": s["current_state"],
                "live_attention_state": s["live_attention_state"],
                "current_blinks": s["current_blinks"],
                "baseline_blinks": s["baseline_blinks"],
                "eyes_closed": s["eyes_closed"],
                "eye_closed_duration": s["eye_closed_duration"],
                "last_eye_closed_duration": s["last_eye_closed_duration"],
                "max_eye_closed_duration": s["max_eye_closed_duration"],
                "prolonged_closures_count": s["prolonged_closures_count"],
                "alert_message": s["alert_msg"],
                "ai_verified": s["ai_verified"],
                "total_frames": s["total_frames"],
            })

    calibrated = [u for u in users_data if u["focus_pct"] is not None]
    if calibrated:
        n = len(calibrated)
        avg_focus = round(sum(u["focus_pct"] for u in calibrated) / n, 1)
        avg_fatigue = round(sum(u["fatigue_pct"] for u in calibrated) / n, 1)
        avg_distraction = round(sum(u["distraction_pct"] for u in calibrated) / n, 1)
        has_data = True
    else:
        avg_focus = None
        avg_fatigue = None
        avg_distraction = None
        has_data = False

    return {
        "total_users": len(users_data),
        "has_data": has_data,
        "avg_focus_pct": avg_focus,
        "avg_fatigue_pct": avg_fatigue,
        "avg_distraction_pct": avg_distraction,
        "users": users_data,
    }


@app.get("/reset-database")
async def clear_all_logs(db: Session = Depends(get_db)):
    try:
        db.execute(text("DELETE FROM fatigue_logs"))
        db.execute(text("DELETE FROM fatigue_sessions"))
        db.commit()
        await _broadcast_overview_now()
        return RedirectResponse(url="/teacher", status_code=303)
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))
