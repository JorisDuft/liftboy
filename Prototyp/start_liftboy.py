#!/usr/bin/env python3
import subprocess
import sys
import time
import argparse
from pathlib import Path

# ======================================================================
# CONFIGURATION
# ======================================================================
BASE_DIR = Path(__file__).resolve().parent

SUBDIR_DETECTOR = BASE_DIR / "EmergencyStopDetection"
SUBDIR_IMAGE = BASE_DIR / "ImageRecognition"
SUBDIR_LLM = BASE_DIR / "LLM_QWEN"

DETECTOR_SCRIPT = SUBDIR_DETECTOR / "live_event_detector.py"
CAMERA_SCRIPT = SUBDIR_IMAGE / "capture_images.py"
PERSON_SCRIPT = SUBDIR_IMAGE / "person_detection.py"
DOOR_SCRIPT = SUBDIR_IMAGE / "door_detection.py"
LLM_SCRIPT = SUBDIR_LLM / "llm_daemon.py"

#MODEL_PATH = "Qwen/Qwen2-0.5B-Instruct"
MODEL_PATH = str(BASE_DIR / "models" / "LLM" / "qwen2-0_5b-instruct-q4_k_m.gguf")
# ======================================================================

sys.path.insert(0, str(SUBDIR_DETECTOR))

def check_environment(skip_llm=False):
    print("=" * 62)
    print("  Lift-System Check")
    print("=" * 62)
    
    if not DETECTOR_SCRIPT.exists():
        print(f"[!] Fehler: {DETECTOR_SCRIPT.name} nicht gefunden!")
        sys.exit(1)
    print(f"[✓] Detector gefunden: {DETECTOR_SCRIPT.name}")

    if not CAMERA_SCRIPT.exists():
        print(f"[!] Fehler: {CAMERA_SCRIPT.name} nicht gefunden in {SUBDIR_IMAGE}!")
        sys.exit(1)
    print(f"[✓] Kamera-Skript gefunden: {CAMERA_SCRIPT.name}")
    
    if not DOOR_SCRIPT.exists() or not PERSON_SCRIPT.exists():
        print(f"[!] Fehler: door_detection.py oder person_detection.py fehlt in {SUBDIR_IMAGE}!")
        sys.exit(1)
    print(f"[✓] Bildverarbeitungs-Module (Tür & Personen) gefunden.")

    if not skip_llm:
        if not LLM_SCRIPT.exists():
            print(f"[!] Fehler: {LLM_SCRIPT.name} nicht gefunden in {SUBDIR_LLM}!")
            sys.exit(1)
        print(f"[✓] LLM-Daemon gefunden: {LLM_SCRIPT.name}")
    else:
        print("[i] LLM-Daemon wird übersprungen (--no-llm).")
    
    try:
        import torch
        import ultralytics
        import live_anomaly
        print("[✓] Alle Python-Bibliotheken (PyTorch, YOLO, Anomaly) geladen.")
    except ImportError as e:
        print(f"[!] Fehlende Bibliothek: {e}")
        sys.exit(1)
        
    print("=" * 62)
    print("  Starte System...")
    print("=" * 62 + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="Startet nur Detector und Kamera.")
    args = ap.parse_args()

    check_environment(skip_llm=args.no_llm)
    
    processes = []
    
    try:
        EVENTS_FILE = str(BASE_DIR / "live_data" / "raw" / "events.jsonl")

        # 1. Detector starten
        detector_proc = subprocess.Popen([
            sys.executable, str(DETECTOR_SCRIPT),
            "--no-buttons",
            "--threshold-factor", "80.0"  # Massiv erhöht, um Fehlalarme zu verhindern
        ])

        time.sleep(2.0) 

        # 2. Kamera starten
        print("[i] Start Camera")
        camera_proc = subprocess.Popen([sys.executable, str(CAMERA_SCRIPT)])
        processes.append(camera_proc)

        # 3. LLM starten
        if not args.no_llm:
            print("[i] Start LLM-Daemon")
            llm_proc = subprocess.Popen([
                sys.executable, str(LLM_SCRIPT),
                "--model-path", MODEL_PATH,
                "--events-jsonl", EVENTS_FILE  # Der korrigierte Pfad!
            ])
            processes.append(llm_proc)

        for p in processes:
            p.wait()

    except KeyboardInterrupt:
        print("\n\n[i] Ctrl+C --> end all processes clean")
        for p in processes:
            p.terminate()
        for p in processes:
            p.wait()
        print("[✓] System cleanly terminated")