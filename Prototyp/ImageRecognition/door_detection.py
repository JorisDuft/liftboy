#!/usr/bin/env python3
import cv2
import numpy as np
from pathlib import Path

# ======================================================================
# KONFIGURATION
# ======================================================================
ROTATE_IMAGE = False 
BASE_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = BASE_DIR / "reference_door.jpg" 
PICTURES_DIR = BASE_DIR / "Pictures"
TÜR_ROI = (0.40, 0.15, 0.90, 0.85)

# Wie viele strukturelle Übereinstimmungen (Inliers) brauchen wir?
# Bei geschlossener Tür oft 30-100. Bei offener Tür meist unter 10.
MATCH_THRESHOLD = 15 
DEBOUNCE_FRAMES = 2 
# ======================================================================

_last_door_state = None
_pending_door_state = None
_pending_door_frames = 0
_ref_kp = None
_ref_des = None
_orb = cv2.ORB_create(nfeatures=1500)

def load_reference():
    global _ref_kp, _ref_des
    if not REFERENCE_PATH.exists(): return False
    ref_img = cv2.imread(str(REFERENCE_PATH))
    if ref_img is None: return False
    if ROTATE_IMAGE: ref_img = cv2.rotate(ref_img, cv2.ROTATE_90_CLOCKWISE)
        
    h, w = ref_img.shape[:2]
    t_x1, t_y1 = int(w * TÜR_ROI[0]), int(h * TÜR_ROI[1])
    t_x2, t_y2 = int(w * TÜR_ROI[2]), int(h * TÜR_ROI[3])
    
    ref_roi = ref_img[t_y1:t_y2, t_x1:t_x2]
    ref_gray = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2GRAY)
    
    # ORB-Deskriptoren für die Referenz extrahieren
    _ref_kp, _ref_des = _orb.detectAndCompute(ref_gray, None)
    print(f"[i] Referenz (ORB) geladen: {len(_ref_kp)} Merkmale.")
    return True

def detect_door_state(image_path: Path):
    global _last_door_state, _pending_door_state, _pending_door_frames
    
    if _ref_des is None: load_reference()

    img = cv2.imread(str(image_path))
    if img is None: return None, {}

    if ROTATE_IMAGE: img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    h, w = img.shape[:2]
    t_x1, t_y1 = int(w * TÜR_ROI[0]), int(h * TÜR_ROI[1])
    t_x2, t_y2 = int(w * TÜR_ROI[2]), int(h * TÜR_ROI[3])
    
    current_roi = img[t_y1:t_y2, t_x1:t_x2]
    current_gray = cv2.cvtColor(current_roi, cv2.COLOR_BGR2GRAY)

    kp, des = _orb.detectAndCompute(current_gray, None)
    
    inliers_count = 0
    if des is not None and _ref_des is not None:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        try:
            matches = bf.knnMatch(_ref_des, des, k=2)
        except Exception:
            matches = []
            
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                # Strikter Ratio-Test: Nur sehr sichere Matches zulassen
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # RANSAC-Homographie: Zwingt die Punkte, ein Rechteck (die Tür) zu bilden
        if len(good_matches) >= 10:
            src_pts = np.float32([_ref_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if M is not None:
                inliers_count = int(np.sum(mask)) # Zählt nur die "echten" Tür-Punkte

    # --- ENTSCHEIDUNGS-LOGIK ---
    if inliers_count >= MATCH_THRESHOLD:
        current_state = "geschlossen"
        reason = f"Struktur erkannt ({inliers_count} Inliers)"
    else:
        current_state = "offen"
        reason = f"Struktur weg ({inliers_count} Inliers)"

    details = {"reason": reason, "inliers": inliers_count}
    
    # Debug-Bild
    debug_img = img.copy()
    color = (0, 0, 255) if current_state == "geschlossen" else (0, 255, 0)
    cv2.rectangle(debug_img, (t_x1, t_y1), (t_x2, t_y2), color, 3)
    cv2.putText(debug_img, f"{current_state.upper()} ({inliers_count} Inliers)", (t_x1, t_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imwrite(str(PICTURES_DIR / "debug_door.jpg"), debug_img)

    # Debounce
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