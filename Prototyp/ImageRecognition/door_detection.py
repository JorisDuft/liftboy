#!/usr/bin/env python3
"""
door_detection.py — Intelligente Türerkennung via Licht + Farbe.
Kombiniert die Deckenlampe (Licht aus = Zu) mit der Farbe der Tür.
"""
import cv2
import numpy as np
from pathlib import Path

# ======================================================================
# KONFIGURATION
# ======================================================================
ROTATE_IMAGE = False 
BASE_DIR = Path(__file__).resolve().parent
PICTURES_DIR = BASE_DIR / "Pictures"

# 1. Die Deckenlampe (x1, y1, x2, y2)
# Exakt auf der sichtbaren Leuchte
LAMP_ROI = (0.53, 0.24, 0.58, 0.27)

# Linker Türflügel
LEFT_DOOR_REGIONS = [
    (0.22, 0.29, 0.26, 0.33),  # Kästchen 1
    (0.36, 0.29, 0.39, 0.33),  # Kästchen 2
]

# Rechter Türflügel
RIGHT_DOOR_REGIONS = [
    (0.44, 0.29, 0.48, 0.33),  # Neues Kästchen 3
]


# Schwellenwerte
LAMP_ON_THRESHOLD = 100   # Ab welcher Helligkeit (0-255) die Lampe als "AN" gilt
BLUE_RATIO_CLOSED = 0.40  # Wie viel Prozent der Kästchen blau/dunkel sein müssen (Tür zu)

DEBOUNCE_FRAMES = 2 
# ======================================================================

_last_door_state = None
_pending_door_state = None
_pending_door_frames = 0


def detect_door_state(image_path: Path):
    global _last_door_state, _pending_door_state, _pending_door_frames

    img = cv2.imread(str(image_path))
    if img is None:
        return None, {}

    if ROTATE_IMAGE:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    h, w = img.shape[:2]

    # ==================================================================
    # SCHRITT 1: Ist das Licht an?
    # ==================================================================

    lx1, ly1 = int(w * LAMP_ROI[0]), int(h * LAMP_ROI[1])
    lx2, ly2 = int(w * LAMP_ROI[2]), int(h * LAMP_ROI[3])

    lamp_area = img[ly1:ly2, lx1:lx2]
    lamp_gray = cv2.cvtColor(lamp_area, cv2.COLOR_BGR2GRAY)
    lamp_brightness = np.mean(lamp_gray)

    debug_img = img.copy()

    lamp_color = (0, 255, 255) if lamp_brightness >= LAMP_ON_THRESHOLD else (100, 100, 100)

    cv2.rectangle(debug_img, (lx1, ly1), (lx2, ly2), lamp_color, 2)
    cv2.putText(
        debug_img,
        f"Licht: {lamp_brightness:.0f}",
        (lx1, ly1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        lamp_color,
        1
    )

    def check_door(regions, label):

        dark_pixels = 0
        total_pixels = 0

        for coords in regions:

            x1, y1 = int(w * coords[0]), int(h * coords[1])
            x2, y2 = int(w * coords[2]), int(h * coords[3])

            crop = img[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # HSV-Farbraum
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            # Dunkle Pixel erkennen
            lower_bound = np.array([0, 0, 0])
            upper_bound = np.array([179, 255, 80])

            mask = cv2.inRange(hsv, lower_bound, upper_bound)

            dark_pixels += np.sum(mask > 0)
            total_pixels += mask.size

            # Erkennungsbereich markieren
            cv2.rectangle(
                debug_img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Anteil dunkler Pixel berechnen
        ratio = dark_pixels / total_pixels if total_pixels > 0 else 0

        # Türflügel geschlossen?
        is_closed = ratio >= BLUE_RATIO_CLOSED

        return is_closed, ratio

    if lamp_brightness < LAMP_ON_THRESHOLD:

        # Licht aus = Türe geschlossen
        current_state = "geschlossen"
        reason = "Licht aus (Tür zu)"

        # Erkennungsbereiche grau markieren
        for regions in [LEFT_DOOR_REGIONS, RIGHT_DOOR_REGIONS]:
            for coords in regions:
                x1, y1 = int(w * coords[0]), int(h * coords[1])
                x2, y2 = int(w * coords[2]), int(h * coords[3])

                cv2.rectangle(
                    debug_img,
                    (x1, y1),
                    (x2, y2),
                    (100, 100, 100),
                    2
                )

    else:

        # Linken und rechten Türflügel separat prüfen
        left_closed, left_ratio = check_door(
            LEFT_DOOR_REGIONS, "Links"
        )

        right_closed, right_ratio = check_door(
            RIGHT_DOOR_REGIONS, "Rechts"
        )

        if left_closed and right_closed:

            current_state = "geschlossen"
            reason = "Beide Türflügel geschlossen"

        else:

            current_state = "offen"

            if not left_closed and not right_closed:
                reason = "Beide Türflügel offen"

            elif not left_closed:
                reason = "Linker Türflügel offen"

            else:
                reason = "Rechter Türflügel offen"

        # Debug-Informationen anzeigen
        cv2.putText(
            debug_img,
            f"Links: {left_ratio * 100:.0f}%",
            (int(w * 0.20), int(h * 0.38)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if left_closed else (0, 0, 255),
            2
        )

        cv2.putText(
            debug_img,
            f"Rechts: {right_ratio * 100:.0f}%",
            (int(w * 0.44), int(h * 0.38)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if right_closed else (0, 0, 255),
            2
        )

    details = {"reason": reason}

    color_main = (0, 0, 255) if current_state == "geschlossen" else (0, 255, 0)

    cv2.putText(
        debug_img,
        f"{current_state.upper()}",
        (int(w * 0.20), int(h * 0.15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color_main,
        2
    )

    cv2.imwrite(str(PICTURES_DIR / "debug_door.jpg"), debug_img)

    if current_state == _pending_door_state:
        _pending_door_frames += 1
    else:
        _pending_door_state = current_state
        _pending_door_frames = 1

    if _pending_door_frames >= DEBOUNCE_FRAMES and current_state != _last_door_state:

        _last_door_state = current_state
        _pending_door_frames = 0

        return current_state, details

    return None, details
