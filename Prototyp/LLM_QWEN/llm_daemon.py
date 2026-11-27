#!/usr/bin/env python3
import argparse
import json
import time
import csv
from pathlib import Path
from datetime import datetime
from llama_cpp import Llama

def analyze_ride_with_llm(llm, ride_id, summary, timeline_events, system_prompt):
    print(f"\n[{time.strftime('%H:%M:%S')}] 🔔 TRIGGER: Fahrt #{ride_id} beendet")
    
    # 1. Fahrt-Status aus TranAD
    if summary:
        status = "anomal" if summary.get("alarmed") else "normal"
    else:
        status = "abgebrochen"

    # 2. Fakten aus der Timeline ermitteln (Tür & Personen)
    current_door = "geschlossen"
    current_persons = 0
    errors = []
    
    for ev in timeline_events:
        if "Türe:" in ev:
            current_door = "offen" if "OFFEN" in ev.upper() else "geschlossen"
        if "Personen:" in ev:
            try:
                current_persons = int(ev.split("Personen:")[1].strip())
            except ValueError:
                pass
        if "Fehler:" in ev:
            errors.append(ev)

    error_str = "Keine" if not errors else ", ".join(errors)

    # 3. Few-Shot Prompting für perfekte Formatierung
    messages = [
        {"role": "system", "content": "Du bist ein Aufzugs-Überwachungssystem. Formatiere die Daten exakt wie in den Beispielen. Erfinde keine Klammern."},
        {"role": "user", "content": "Fakten: Fahrt=normal, Türe=zu, Personen=2, Fehler=Keine."},
        {"role": "assistant", "content": "Fahrt: normal\nTüre: zu\nPersonen: 2\nBewertung: Alles in Ordnung."},
        {"role": "user", "content": "Fakten: Fahrt=anomal, Türe=offen, Personen=1, Fehler=Tür offen während Fahrt."},
        {"role": "assistant", "content": "Fahrt: anomal\nTüre: offen\nPersonen: 1\nBewertung: NOTFALL: Tür offen während der Fahrt!"},
        {"role": "user", "content": f"Fakten: Fahrt={status}, Türe={current_door}, Personen={current_persons}, Fehler={error_str}."}
    ]
    
    # --- TIMING START ---
    t_start = time.perf_counter()
    
    # 4. Inferenz (Qwen muss nur noch das Muster kopieren)
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=50,       
        temperature=0.0,     # 0.0 = Absolute Präzision, kein Raten
        stop=["\n\n", "<|im_end|>"], 
        stream=False
    )
    
    # --- TIMING ENDE ---
    t_end = time.perf_counter()
    latency = t_end - t_start
    
    print("\n" + "*"*50)
    print(f"  ANTWORT VON QWEN (⏱️ {latency:.2f} Sekunden):")
    print("*"*50)
    print(response['choices'][0]['message']['content'].strip())
    print("*"*50 + "\n")

    # 5. Latenz in CSV speichern (für deine Auswertung)
    metrics_dir = Path(__file__).resolve().parent.parent / "live_data" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "llm_latency.csv"
    
    # Header schreiben, falls Datei neu ist
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "ride_id", "latency_seconds"])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), ride_id, f"{latency:.2f}"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--events-jsonl", type=Path, required=True)
    ap.add_argument("--system-prompt", type=str, 
                    default="Du bist ein intelligenter Sicherheits-Analyst für einen Aufzug. "
                            "Deine Aufgabe ist es, die Ereignisse einer Fahrt logisch zu bewerten. "
                            "Ein Aufzug darf sich NIEMALS mit offener Tür bewegen. "
                            "Ein Nothalt mit Personen ist ein Notfall. Ein Nothalt ohne Personen ist ein technisches Problem.")
    
    args = ap.parse_args()

    print(f"[i] Lade GGUF-Modell von {args.model_path}...")
    # Wir lassen 2 Threads für das restliche System (Kamera, Detector) frei
    llm = Llama(
        model_path=args.model_path, 
        n_ctx=512, 
        n_threads=2, 
        n_batch=128, 
        verbose=False
    )
    print("[✓] Modell geladen. Warte auf Fahrt-Ende...\n")

    while not args.events_jsonl.exists():
        time.sleep(1)

    timeline_events = []
    ride_active = False

    with open(args.events_jsonl, "r", encoding="utf-8") as f:
        f.seek(0, 2) # Ans Ende der Datei springen
        
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            
            line = line.strip()
            if not line: continue

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            kind = rec.get("kind")
            t_str = datetime.fromtimestamp(rec.get("timestamp_unix", time.time())).strftime('%H:%M:%S')

            # Start der Fahrt
            if kind == "event" and rec.get("event_type") == "anfahren":
                ride_active = True
                timeline_events = [f"{t_str} - Fahrt startet (anfahren)"]

            # Events während der Fahrt sammeln
            elif ride_active:
                if kind == "event" and rec.get("event_type") in ["fahren", "abbremsen", "gestoppt"]:
                    timeline_events.append(f"{t_str} - {rec.get('event_type')}")
                    
                elif kind == "door_event":
                    status = rec.get("status")
                    timeline_events.append(f"{t_str} - Türe: {status.upper()}")
                    
                elif kind == "person_event":
                    count = rec.get("status")
                    timeline_events.append(f"{t_str} - Personen: {count}")

                elif kind == "ride_end":
                    ride_active = False
                    ride_id = rec.get("ride_id")
                    summary = rec.get("summary")
                    
                    timeline_events.append(f"{t_str} - Fahrt beendet.")
                    
                    # LLM triggern
                    analyze_ride_with_llm(llm, ride_id, summary, timeline_events, args.system_prompt)
                    
                    # Buffer für die nächste Fahrt leeren
                    timeline_events = []

if __name__ == "__main__":
    main()