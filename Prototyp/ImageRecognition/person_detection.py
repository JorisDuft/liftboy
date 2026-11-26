#!/usr/bin/env python3
"""
person_detection.py — Counts the number of people in an image using YOLOv8.
"""
import cv2
from pathlib import Path
from ultralytics import YOLO

_model = None

def get_model():
    global _model
    if _model is None:
        print("[i] Lade YOLOv8 Modell für Personenerkennung...")
        _model = YOLO("yolov8n.pt") 
    return _model

def detect_person_count(image_path: Path) -> int:
    img = cv2.imread(str(image_path))
    if img is None:
        return 0

    model = get_model()
    
    # Inferenz ausführen (verbose=False unterdrückt die langen Log-Ausgaben)
    results = model(img, verbose=False, conf=0.4) # conf=0.4 (40% Sicherheit)
    
    person_count = 0
    # results[0].boxes enthält alle gefundenen Objekte
    for box in results[0].boxes:
        # class 0 ist in COCO-Datensätzen immer "person"
        if int(box.cls[0]) == 0:
            person_count += 1
            
    return person_count