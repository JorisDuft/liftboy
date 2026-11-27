#!/usr/bin/env python3
"""
start_liftboy.py — Master-Skript zum Starten des Lift-Systems.
Startet System-Monitor, Detector, Kamera und LLM-Daemon parallel.
"""
import subprocess
import sys
import time
import argparse
from pathlib import Path

# ======================================================================
# KONFIGURATION
# ======================================================================
BASE_DIR = Path(__file__).resolve().parent

# Pfade zu den Unterordnern und Skripten
SUBDIR_DETECTOR = BASE_DIR / "EmergencyStopDetection"
SUBDIR_IMAGE = BASE_DIR / "ImageRecognition"
SUBDIR_LLM = BASE_DIR / "LLM_QWEN"

DETECTOR_SCRIPT = SUBDIR_DETECTOR / "live_event_detector.py"
CAMERA_SCRIPT = SUBDIR_IMAGE / "capture_images.py"
PERSON_SCRIPT = SUBDIR_IMAGE / "person_detection.py"
DOOR_SCRIPT = SUBDIR_IMAGE / "door_detection.py"
LLM_SCRIPT = SUBDIR_LLM / "llm_daemon.py"
MONITOR_SCRIPT = BASE_DIR / "system_monitor.py"

# Pfad zum Qwen GGUF-Modell
MODEL_PATH = str(BASE_DIR / "models" / "LLM" / "qwen2-0_5b-instruct-q4_k_m.gguf")

# Event-Log Pfad (WICHTIG: Ohne .parent, damit er im Prototyp-Ordner sucht)
EVENTS_FILE = str(BASE_DIR / "live_data" / "raw" / "events.jsonl")
# ======================================================================

sys.path.insert(0, str(SUBDIR_DETECTOR))

def check_environment(skip_llm=False, skip_monitor=False):
    print("=" * 62)
    print("  Lift-System Check")
    print("=" * 62)
    
    # 1. Dateien prüfen
    if not DETECTOR_SCRIPT.exists():
        print(f"[!] Fehler: {DETECTOR_SCRIPT.name} nicht gefunden!")
        sys.exit(1)
    print(f"[✓] Detector gefunden: {DETECTOR_SCRIPT.name}")

    if not CAMERA_SCRIPT.exists():
        print(f"[!] Fehler: {CAMERA_SCRIPT.name} nicht gefunden!")
        sys.exit(1)
    print(f"[✓] Kamera-Skript gefunden: {CAMERA_SCRIPT.name}")
    
    if not DOOR_SCRIPT.exists() or not PERSON_SCRIPT.exists():
        print(f"[!] Fehler: Bildverarbeitungs-Module (Tür/Person) fehlen!")
        sys.exit(1)
    print(f"[✓] Bildverarbeitungs-Module gefunden.")

    if not skip_llm:
        if not LLM_SCRIPT.exists():
            print(f"[!] Fehler: {LLM_SCRIPT.name} nicht gefunden!")
            sys.exit(1)
        if not Path(MODEL_PATH).exists():
            print(f"[!] Fehler: Qwen Modell nicht gefunden unter {MODEL_PATH}")
            sys.exit(1)
        print(f"[✓] LLM-Daemon & Modell gefunden.")
    
    if not skip_monitor:
        if not MONITOR_SCRIPT.exists():
            print(f"[!] Fehler: {MONITOR_SCRIPT.name} nicht gefunden!")
            sys.exit(1)
        print(f"[✓] System-Monitor gefunden.")

    # 2. Python-Bibliotheken prüfen
    try:
        import torch
        import ultralytics
        import cv2
        import numpy
        print("[✓] PyTorch, YOLO, OpenCV, NumPy geladen.")
    except ImportError as e:
        print(f"[!] Fehlende Bibliothek: {e}")
        sys.exit(1)
        
    if not skip_llm:
        try:
            import llama_cpp
            print("[✓] llama-cpp-python geladen.")
        except ImportError:
            print("[!] llama-cpp-python fehlt! Bitte installieren.")
            sys.exit(1)
            
    if not skip_monitor:
        try:
            import psutil
            print("[✓] psutil (System-Monitor) geladen.")
        except ImportError:
            print("[!] psutil fehlt! Bitte installieren: pip install psutil")
            sys.exit(1)
        
    print("=" * 62)
    print("  Starte System...")
    print("=" * 62 + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="Startet ohne Qwen.")
    ap.add_argument("--no-monitor", action="store_true", help="Startet ohne System-Monitor.")
    args = ap.parse_args()

    check_environment(skip_llm=args.no_llm, skip_monitor=args.no_monitor)
    
    processes = []
    
    try:
        # 1. System-Monitor starten (falls nicht deaktiviert)
        if not args.no_monitor:
            print("[i] Start System-Monitor (CPU, RAM, Temp)...")
            monitor_proc = subprocess.Popen([sys.executable, str(MONITOR_SCRIPT)])
            processes.append(monitor_proc)

        # 2. Detector starten
        print("[i] Start Emergency Stop Detector...")
        detector_proc = subprocess.Popen([
            sys.executable, str(DETECTOR_SCRIPT),
            "--no-buttons",
            "--threshold-factor", "80.0",
            "--events-jsonl", EVENTS_FILE
        ], stdin=sys.stdin) # stdin, damit 'p' funktioniert
        processes.append(detector_proc)

        time.sleep(2.0) # Kurz warten, bis events.jsonl existiert

        # 3. Kamera starten
        print("[i] Start Camera (Tür- & Personenerkennung)...")
        camera_proc = subprocess.Popen([sys.executable, str(CAMERA_SCRIPT)])
        processes.append(camera_proc)

        # 4. LLM-Daemon starten (falls nicht deaktiviert)
        if not args.no_llm:
            print("[i] Start LLM-Daemon...")
            llm_proc = subprocess.Popen([
                sys.executable, str(LLM_SCRIPT),
                "--model-path", MODEL_PATH,
                "--events-jsonl", EVENTS_FILE
            ])
            processes.append(llm_proc)

        # Warten, bis einer der Prozesse beendet wird (oder Strg+C)
        for p in processes:
            p.wait()

    except KeyboardInterrupt:
        print("\n\n[i] Strg+C empfangen. Beende alle Prozesse sauber...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.wait()
        print("[✓] System komplett heruntergefahren.")