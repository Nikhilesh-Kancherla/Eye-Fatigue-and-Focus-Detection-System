# FocusAI – Eye Fatigue & Focus Detection System with AI Learning Platform

A full-stack educational and wellness platform combining real-time computer vision eye-fatigue and gaze monitoring with an integrated AI-powered study suite (Document RAG, Study Summaries & Exam Prep, Quizzes, and Flashcards).

Built with Python, FastAPI, WebSockets, TensorFlow (MobileNetV2), Google MediaPipe FaceMesh, SQLite + SQLAlchemy, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, and local Ollama (`qwen3:4b`).

---

## 1. Core Architecture & Features

![FocusAI System Architecture](focusai_architecture.png)

### A. Real-Time Eye Fatigue & Focus Detection
Supports both **browser webcam streaming** (via WebSockets inside the Student and Teacher dashboards) and a **standalone multi-user OpenCV desktop window** (`detect_fatigue.py`, up to 5 simultaneous faces):

- **MediaPipe FaceMesh + MobileNetV2 (`best_mobilenet_model.keras`):** Computes Eye Aspect Ratio (EAR) and verifies eye closure with the trained MobileNetV2 eye-state classifier (`96x96` eye crops).
- **120-Second Dynamic Calibration:** Establishes each user's natural baseline blink rate during the first 120 seconds, then evaluates blink-rate windows every 120 seconds.
- **>2s Eye Closure Duration Timer:** Tracks and displays how long a user's eyes remain closed once closure exceeds **2.0 seconds** (live badge, completed closure duration readout, and biometric telemetry), without falsely inflating fatigue warning counts for brief 2s–9.9s closures.
- **10s Prolonged Closure Fatigue Rule:** Triggers a formal `FATIGUE DETECTED` warning alert and increments fatigue warning counts when eyes remain continuously closed for **>= 10.0 seconds** (in addition to abnormal 120s blink-rate fatigue and >5s gaze-away distraction warnings).
- **Live Telemetry & Teacher Classroom View:** Streams real-time focus scores, blink counts, eye-closure durations, distraction logs, and wellness guidance to the Teacher Dashboard over WebSockets (`/ws/teacher`, `/ws/monitor/{user_id}`, `/ws/classroom`).

### B. AI Learning Suite (FastAPI + RAG + Ollama `qwen3:4b`)
1. **AI Learning Assistant (Chat):**
   - Powered by local Ollama `qwen3:4b` with full-page reconstructed context for attached or indexed study materials and strict relevance filtering so unrelated materials do not hijack general questions.
   - Clean reasoning-tag stripping (`<think>...</think>`), live elapsed timer in UI, persistent SQLite chat history, and automatic extractive offline fallback if Ollama is stopped.
2. **Document RAG Knowledge Base:**
   - Upload PDF (`PyMuPDF`), DOCX (`python-docx`), and TXT study files with folder organization.
   - Reconstructs stacked PDF formulas/equations cleanly, embeds chunks with `all-MiniLM-L6-v2`, indexes into local FAISS stores, and supports hybrid dense + stem-aware lexical retrieval with source/page citations.
3. **Unified Study Summary & Exam Prep Generator:**
   - Consolidated **Generate Study Summary** workflow supporting 5 modes: **Concise**, **Detailed**, **Key Concepts**, **Key Points & Formulas**, and **Exam Prep** (with KaTeX mathematical formula rendering).
4. **AI Quiz Generator & Player:**
   - Generates Multiple-Choice (MCQ), True/False, and Short-Answer quizzes by topic and difficulty (Easy, Medium, Hard) with instant grading, explanations, and attempt history.
5. **AI Flashcard Generator:**
   - Extracts study flashcards with interactive flip cards and "Know" / "Need Revision" mastery tracking.

### C. Offline vs Network Behavior
- **Works Offline:** Eye fatigue & focus detection (browser & OpenCV webcam), local FastAPI server, SQLite login/attendance/logs, document upload/indexing (once `all-MiniLM-L6-v2` is cached locally), quizzes, flashcards, and rule-based summary/extractive assistant fallbacks.
- **Requires Ollama (`qwen3:4b` running locally, no cloud API needed):** Full generative AI Assistant answers after initial `ollama pull qwen3:4b`.
- **Requires Internet only on first setup / UI CDN icons:** `pip install`, first-time HuggingFace `all-MiniLM-L6-v2` download, and KaTeX CDN script rendering in the browser UI.

---

## 2. Requirements & Setup

### Hardware Configuration
- Tuned for CPU/consumer hardware (`num_gpu: 0` in `ai_services/llm_client.py` prevents CUDA out-of-memory crashes on 2 GB VRAM laptops such as NVIDIA MX450; runs Qwen3-4B reliably on CPU).

### Prerequisites
- Python **3.10+**
- Optional (for local LLM chat): [Ollama](https://ollama.com/) installed locally:
  ```bash
  ollama pull qwen3:4b
  ```

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Nikhilesh-Kancherla/Eye-Fatigue-and-Focus-Detection-System.git
   cd Eye-Fatigue-and-Focus-Detection-System
   ```
2. (Recommended) Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Copy environment template if you want to customize settings:
   ```bash
   cp .env.example .env
   ```

---

## 3. Running the Project

### Option 1: One-Click Windows Launch
```bat
run_server.bat
```
Then open **`http://localhost:8000`** in your browser.  
*(Note: When Uvicorn prints `http://0.0.0.0:8000`, use `http://localhost:8000` in Windows browsers.)*

### Option 2: Cross-Platform Command Line
1. (Optional, for full AI Chat) Start Ollama in one terminal:
   ```bash
   ollama serve
   ```
2. Start the FastAPI web portal:
   ```bash
   python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. (Optional) Launch the standalone OpenCV multi-user camera detector:
   ```bash
   python detect_fatigue.py
   ```
   *(Or double-click `run_camera.bat` on Windows.)*

---

## 4. Web Portals & Default Demo Accounts

Navigate to `http://localhost:8000`:

| Portal | URL | Description |
|---|---|---|
| **Login Portal** | `http://localhost:8000/` | Unified authentication for Students and Teachers (stored in local SQLite `fatigue_portal.db`) |
| **Student Dashboard** | `http://localhost:8000/student/1` | Live eye monitor, focus stats, AI Assistant, Documents, Study Summaries, Quizzes, and Flashcards |
| **Teacher Dashboard** | `http://localhost:8000/teacher` | Live multi-student classroom webcam monitor, real-time alert feed, attendance, and AI class material generator |

On a fresh database, startup seeds demo users (`teacher` / `teacher123`, `student` / `student123`, plus sample students) in `fatigue_portal.db`.

---

## 5. Project Structure

```
Eye-Fatigue-and-Focus-Detection-System/
├── ai_services/
│   ├── config.py               # Environment settings and defaults
│   ├── llm_client.py           # Ollama client (CPU-safe, <think> stripping)
│   ├── document_processor.py   # PDF, DOCX, TXT extraction & chunking
│   ├── knowledge_extractor.py  # Formula reconstruction & study structure extraction
│   ├── embeddings.py           # all-MiniLM-L6-v2 dense + stem lexical FAISS search
│   ├── rag.py                  # Grounded document QA retrieval
│   ├── chat_assistant.py       # AI Learning Assistant (full-page context + fallback)
│   ├── summarizer.py           # Study summaries & exam prep synthesis
│   ├── quiz_generator.py       # Quiz generation & grading
│   └── flashcard_generator.py  # Flashcard deck synthesis & revision state
├── templates/
│   ├── login.html
│   ├── student_dashboard.html
│   └── teacher_dashboard_new.html
├── plots/                      # Training & evaluation accuracy/loss charts
├── focusai_architecture.png    # System architecture diagram
├── main.py                     # FastAPI app, auth, monitoring APIs & WebSockets
├── fatigue_engine.py           # Shared MediaPipe + MobileNetV2 eye-fatigue engine
├── detect_fatigue.py           # Standalone OpenCV multi-user webcam detector
├── train_mobilenetv2.py        # MobileNetV2 training script (expects data/ dataset)
├── best_mobilenet_model.keras  # Pre-trained MobileNetV2 eye-state classifier
├── database.py                 # SQLite SQLAlchemy engine/session setup
├── models.py                   # User, ClassSession, FatigueLog, FatigueSession tables
├── ai_models.py                # Chat, Document, Summary, Note, Quiz, Flashcard tables
├── schemas.py                  # Core Pydantic schemas
├── ai_schemas.py               # AI feature Pydantic schemas
├── ai_routes.py                # FastAPI /api/ai/* router
├── requirements.txt            # Pinned Python dependencies
├── .env.example                # Example environment configuration
├── run_server.bat              # Windows 1-click portal + Ollama launcher
└── run_camera.bat              # Windows 1-click OpenCV camera launcher
```
