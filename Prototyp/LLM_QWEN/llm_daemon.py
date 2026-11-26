#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path
from llama_cpp import Llama
from datetime import datetime

def analyze_ride_with_llm(llm, ride_id, summary, recent_events, system_prompt):
    print(f"\n[{time.strftime('%H:%M:%S')}] 🔔 TRIGGER: Fahrt #{ride_id} beendet")
    
    # 1. Fahrt-Status aus TranAD
    if summary:
        status = "ANOMAL (Nothalt)" if summary.get("alarmed") else "normal"
        base_context = f"Fahrt #{ride_id} beendet. Sensor-Bewertung: {status}.\n"
    else:
        base_context = f"Fahrt #{ride_id} wurde abgebrochen.\n"

    # 2. Ereignisse (Tür & Personen) chronologisch anhängen
    if recent_events:
        base_context += "Ereignisse während der Fahrt:\n"
        for ev in recent_events:
            base_context += f"- {ev}\n"
    else:
        base_context += "Keine besonderen Tür- oder Personenergebnisse.\n"

    # 3. Prompt für strukturierte Ausgabe
    user_prompt = (
        f"{base_context}\n"
        f"Analysiere die Situation. Antworte EXAKT in diesem Format:\n"
        f"Fahrt: [normal/anomal]\n"
        f"Türe: [zu/offen]\n"
        f"Personen: [Anzahl]\n"
        f"Bewertung: [Logik-Check]"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    # 4. Inferenz (Maximal schnell!)
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=60,       
        temperature=0.1,     
        stop=["\n\n", "<|im_end|>"], # Stoppt sofort, wenn Qwen fertig ist
        stream=False
    )
    
    print("\n" + "*"*50)
    print("  ANTWORT VON QWEN:")
    print("*"*50)
    print(response['choices'][0]['message']['content'].strip())
    print("*"*50 + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--events-jsonl", type=Path, required=True)
    # Der neue System-Prompt mit den logischen Regeln!
    ap.add_argument("--system-prompt", type=str, 
                    default="Du bist ein Sicherheits-System für einen Aufzug. "
                            "Befolge diese Regeln für die 'Bewertung':\n"
                            "1. Wenn Türe offen WÄHREND der Fahrt -> 'WARNUNG: Tür offen während Fahrt!'\n"
                            "2. Wenn Personen sich WÄHREND der Fahrt ändern -> 'WARNUNG: Personenwechsel während Fahrt!'\n"
                            "3. Wenn Fahrt anomal + Personen > 0 -> 'NOTFALL: Nothalt mit Personen im Lift!'\n"
                            "4. Wenn Fahrt anomal + Personen = 0 -> 'Technisches Problem: Nothalt ohne Personen.'\n"
                            "5. Wenn alles normal -> 'Alles in Ordnung.'\n"
                            "Antworte sachlich und kurz.")
    
    args = ap.parse_args()

    print(f"[i] Lade GGUF-Modell von {args.model_path}...")
    llm = Llama(
        model_path=args.model_path,
        n_ctx=1024,
        n_threads=4,
        n_batch=512,
        verbose=False
    )
    print("[✓] Modell geladen. Warte auf Fahrt-Ende...\n")

    while not args.events_jsonl.exists():
        time.sleep(1)

    current_events_buffer = []
    
    # Status der Fahrt tracken
    current_ride_active = False
    last_person_count = 0
    last_door_state = "geschlossen"

    with open(args.events_jsonl, "r", encoding="utf-8") as f:
        f.seek(0, 2)
        
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2) # Schnellere Poll-Rate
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
                current_ride_active = True
                current_events_buffer.append(f"{t_str} - Fahrt startet (anfahren)")

            # Tür-Events
            elif kind == "door_event":
                status = rec.get("status")
                last_door_state = status
                if current_ride_active:
                    current_events_buffer.append(f"{t_str} - Türe: {status.upper()}")

            # Personen-Events
            elif kind == "person_event":
                count = rec.get("status")
                last_person_count = count
                if current_ride_active:
                    current_events_buffer.append(f"{t_str} - Personen: {count}")

            # Fahrt beendet
            elif kind == "ride_end":
                current_ride_active = False
                ride_id = rec.get("ride_id")
                summary = rec.get("summary")
                
                # Am Ende der Fahrt die aktuellen Zustände erfassen
                current_events_buffer.append(f"{t_str} - Fahrt beendet. (Türe: {last_door_state.upper()}, Personen: {last_person_count})")
                
                # LLM triggern
                analyze_ride_with_llm(llm, ride_id, summary, current_events_buffer, args.system_prompt)
                
                # Buffer leeren
                current_events_buffer = []

if __name__ == "__main__":
    main()