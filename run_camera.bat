@echo off
title Eye Fatigue Detection - Camera Monitor
echo.
echo ============================================================
echo   EYE FATIGUE ^& FOCUS DETECTION SYSTEM
echo   Camera Monitor - Starting...
echo ============================================================
echo.

:: Suppress MediaPipe and TensorFlow verbose C++ logging
set GLOG_minloglevel=2
set GLOG_logtostderr=0
set TF_CPP_MIN_LOG_LEVEL=3
set TF_ENABLE_ONEDNN_OPTS=0
set MEDIAPIPE_DISABLE_GPU=1

:: Navigate to project directory
cd /d "%~dp0"

:: Run the detection script
python detect_fatigue.py

echo.
echo ============================================================
echo   Camera Monitor exited.
echo   Press any key to close this window...
echo ============================================================
pause
