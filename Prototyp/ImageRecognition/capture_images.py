#!/usr/bin/env python3
"""
capture_images.py — Captures images and triggers door and person detection.
Writes an event to the JSONL file only when the number of detected persons changes.
"""
import time
import os
import json
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from picamera2 import Picamera2
from libcamera import controls

from door_detection import detect_door_state, ROTATE_IMAGE
from person_detection import detect_person_count

# ======================================================================
# CONFIGURATION
# ======================================================================
BASE_DIR = Path(__file__).resolve().parent
PICTURES_DIR = BASE_DIR / "Pictures"
EVENTS_JSONL = BASE_DIR.parent / "live_data" / "raw" / "events.jsonl"

CAPTURE_INTERVAL_S = 1.0
MAX_IMAGES_TO_KEEP = 5

CAPTURE_INTERVAL_S = 1.0
MAX_IMAGES_TO_KEEP = 5
DEBOUNCE_FRAMES_PERSON = 2


# Global state variables
_last_person_count = -1
_pending_person_count = -1
_pending_count_frames = 0
DEBOUNCE_FRAMES = 2


def log_event(kind, status, details):
    """Writes an event to the JSONL file for the LLM."""
    EVENTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "kind": kind,
        "timestamp_unix": time.time(),
        "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
        "status": status,
        "reason": details.get("reason", ""),
        "brightness": round(details.get("brightness", 0), 1)
    }
    try:
        with open(EVENTS_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    except Exception as e:
        print(f"[!] Error writing to JSONL: {e}")

def trigger_image_recognition(image_path: Path):
    global _last_person_count, _pending_person_count, _pending_count_frames
    
    now_str = datetime.now().strftime('%H:%M:%S')

    door_state, door_details = detect_door_state(image_path)
    
    if door_state is not None:
        log_event("door_event", door_state, door_details)
        print(f"  [{now_str}] Door-change: {door_state.upper():<12} | Reason: {door_details['reason']}")

    current_count = detect_person_count(image_path)
    
    if current_count != _last_person_count:
        if current_count == _pending_person_count:
            _pending_count_frames += 1
        else:
            _pending_person_count = current_count
            _pending_count_frames = 1
            
        if _pending_count_frames >= DEBOUNCE_FRAMES_PERSON:
            print(f"  [{now_str}] Person-count: {_last_person_count} -> {current_count}")
            log_event("person_event", str(current_count), {"reason": "person count changed"})
            _last_person_count = current_count
            _pending_count_frames = 0
    else:
        _pending_count_frames = 0
        _pending_person_count = current_count

def cleanup_old_images():
    images = sorted(PICTURES_DIR.glob("*.jpg"), key=os.path.getmtime)
    if len(images) > MAX_IMAGES_TO_KEEP:
        for i in range(len(images) - MAX_IMAGES_TO_KEEP):
            try:
                images[i].unlink()
            except Exception:
                pass

def main():
    PICTURES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[i] Pictures saved in: {PICTURES_DIR}")

    print("[i] Initialise Camera")
    try:
        picam2 = Picamera2()
        config = picam2.create_still_configuration(main={"size": (1920, 1080)})
        picam2.configure(config)
        try:
            picam2.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        except Exception:
            pass
        picam2.start()
        time.sleep(2)
    except Exception as e:
        print(f"[!] Error initialising camera: {e}")
        return

    print("[i] Start capturing images (1 image/second). Press Ctrl+C to stop")

    try:
        while True:
            now = datetime.now()
            filename = now.strftime("%Y-%m-%d_%H-%M-%S") + ".jpg"
            filepath = PICTURES_DIR / filename

            # Bild aufnehmen
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            if ROTATE_IMAGE:
                frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
                
            cv2.imwrite(str(filepath), frame_bgr)

            trigger_image_recognition(filepath)
            
            cleanup_old_images()

            time.sleep(CAPTURE_INTERVAL_S)

    except KeyboardInterrupt:
        print("\n[i] Capture stopped.")
    finally:
        picam2.stop()
        picam2.close()
        print("[✓] Camera closed cleanly.")

if __name__ == "__main__":
    main()