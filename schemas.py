from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional

class UserCreate(BaseModel):
    name: str
    role: str
    password: Optional[str] = "auto"
    email: Optional[str] = None

class UserResponse(BaseModel):
    id: int
    name: str
    role: str
    email: Optional[str] = None

    class Config:
        from_attributes = True

class LoginRequest(BaseModel):
    name: str
    email: str
    role: str = "student"

class LoginResponse(BaseModel):
    success: bool
    user_id: int
    name: str
    email: Optional[str] = None
    role: str
    redirect_url: str

class SessionCreate(BaseModel):
    student_id: int

class SessionResponse(BaseModel):
    id: int
    student_id: int
    status: str
    start_time: datetime

    class Config:
        from_attributes = True

class FatigueLogCreate(BaseModel):
    session_id: int
    warning_type: str

class FatigueLogResponse(BaseModel):
    id: int
    session_id: int
    warning_type: str
    timestamp: datetime

    class Config:
        from_attributes = True

# --- Multi-User Registration ---
class RegisterUsersRequest(BaseModel):
    names: List[str]

class UserSessionMapping(BaseModel):
    user_id: int
    session_id: int
    name: str

class RegisterUsersResponse(BaseModel):
    users: List[UserSessionMapping]

# --- Per-User Stats Update (from detect_fatigue.py) ---
class UserStatsUpdate(BaseModel):
    user_id: int
    total_frames: int
    focused_frames: int
    fatigued_frames: int
    distracted_frames: int
    current_state: str
    total_warnings: int

class BulkStatsUpdate(BaseModel):
    updates: List[UserStatsUpdate]

# --- Analytics Responses ---
class UserStatsResponse(BaseModel):
    user_id: Optional[int] = None
    user_name: str
    focus_pct: Optional[float] = None
    fatigue_pct: Optional[float] = None
    distraction_pct: Optional[float] = None
    total_warnings: int = 0
    current_state: str = "Not Monitored"
    source: Optional[str] = "portal"
    is_calibrating: bool = False

class ClassOverviewResponse(BaseModel):
    total_users: int
    has_data: bool = False
    avg_focus_pct: Optional[float] = None
    avg_fatigue_pct: Optional[float] = None
    avg_distraction_pct: Optional[float] = None
    users: List[UserStatsResponse]
