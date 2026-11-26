#!/usr/bin/env python3
"""
door_sensor.py — Liest den VL53L1X ToF-Sensor aus.
Ausgabe NUR bei Zustandswechsel. Nutzt eine Debounce-Logik (2 Messungen),
damit die Tür beim Öffnen/Schließen nicht fälschlicherweise als zu/offen erkannt wird.
"""
import time
import json
import adafruit_vl53l1x
from adafruit_extended_bus import ExtendedI2C as I2C

# ======================================================================
# KONFIGURATION
# ======================================================================
DOOR_CLOSED_MIN_MM = 6
DOOR_CLOSED_MAX_MM = 8
TOLERANCE_MM = 1.0

# Wie viele Messungen hintereinander müssen den neuen Zustand bestätigen?
DEBOUNCE_READINGS = 2 

SENSOR_I2C_ADDRESS = 0x29
# ======================================================================

def main():
    print("[i] Initialisiere Software-I2C Bus 3 (SCL=GPIO24, SDA=GPIO23)...")
    
    try:
        i2c = I2C(3)
    except Exception as e:
        print(f"[!] Fehler beim Initialisieren des Software-I2C-Busses: {e}")
        return

    print(f"[i] Initialisiere VL53L1X (Adresse 0x{SENSOR_I2C_ADDRESS:02X})...")
    try:
        vl53 = adafruit_vl53l1x.VL53L1X(i2c)
    except ValueError:
        print("[!] Sensor nicht gefunden. Prüfe Verkabelung und die config.txt.")
        return
    except Exception as e:
        print(f"[!] Fehler bei der Sensor-Initialisierung: {e}")
        return

    vl53.distance_mode = 1  # SHORT
    vl53.timing_budget = 100

    print(f"[i] Starte Distanzmessung. Debounce: {DEBOUNCE_READINGS} Messungen.")
    vl53.start_ranging()

    # Variablen für den State-Tracking
    current_state = None       # Der "stabile" Zustand
    state_start_time = None    # Wann hat der stabile Zustand begonnen?
    
    last_raw_state = None      # Was war die letzte einzelne Messung?
    raw_streak = 0             # Wie oft hintereinander kam dieser Roh-Zustand?
    raw_start_time = None      # Wann war die erste Messung dieses Roh-Zustands?

    try:
        while True:
            if vl53.data_ready:
                distance_mm = int(vl53.distance)
                vl53.clear_interrupt()

                if distance_mm <= 0:
                    continue

                # Aktuellen Roh-Zustand bestimmen
                closed_min = DOOR_CLOSED_MIN_MM - TOLERANCE_MM
                closed_max = DOOR_CLOSED_MAX_MM + TOLERANCE_MM
                is_closed_raw = (closed_min <= distance_mm <= closed_max)
                raw_state = "geschlossen" if is_closed_raw else "offen"
                
                now = time.time()

                # 1. Streak (Serie) aktualisieren
                if raw_state == last_raw_state:
                    raw_streak += 1
                else:
                    last_raw_state = raw_state
                    raw_streak = 1
                    raw_start_time = now  # Zeitpunkt der ERSTEN Messung dieses neuen Zustands

                # 2. Initialisierung beim allerersten Start
                if current_state is None:
                    if raw_streak >= DEBOUNCE_READINGS:
                        current_state = raw_state
                        state_start_time = raw_start_time
                        print(f"[{time.strftime('%H:%M:%S')}] [i] Initialer Status: {current_state.upper()} ({distance_mm} mm)")
                    continue

                # 3. Prüfen, ob wir den "stabilen" Zustand wechseln dürfen
                if raw_state != current_state and raw_streak >= DEBOUNCE_READINGS:
                    
                    # Dauer des ALTEN Zustands berechnen: 
                    # Vom Start des alten Zustands bis zur ERSTEN Messung des neuen Zustands
                    prev_duration = raw_start_time - state_start_time
                    
                    print(f"[{time.strftime('%H:%M:%S')}] 🔄 TÜR-WECHSEL: "
                          f"{current_state.upper()} -> {raw_state.upper()} "
                          f"(war {prev_duration:.1f}s {current_state})")
                    
                    # --- Übergabe an die LLM ---
                    llm_event = {
                        "kind": "event",
                        "sensor_type": "door",
                        "timestamp_unix": raw_start_time,
                        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(raw_start_time)),
                        "door_status": raw_state,
                        "previous_status": current_state,
                        "previous_duration_s": round(prev_duration, 1),
                        "distance_mm": distance_mm,
                        "threshold_mm": f"{closed_min}-{closed_max}"
                    }
                    
                    # Optional: Hier an die JSONL anhängen
                    # print(json.dumps(llm_event))

                    # Zustand wechseln und die Startzeit auf die ERSTE Messung setzen
                    current_state = raw_state
                    state_start_time = raw_start_time

            time.sleep(0.05)  # Kurze Pause, um CPU zu schonen

    except KeyboardInterrupt:
        print("\n[i] Beende Türsensor-Überwachung.")
    finally:
        vl53.stop_ranging()
        i2c.deinit()

if __name__ == "__main__":
    main()