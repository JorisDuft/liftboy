#!/usr/bin/env python3
"""
system_monitor.py — Überwacht CPU, RAM, Temperatur, Takt, Swap und Disk.
Gibt am Ende Min, Max und Durchschnitt aus.
"""
import time
import psutil
import csv
import os
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
METRICS_DIR = BASE_DIR / "live_data" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = METRICS_DIR / "system_load.csv"

def get_cpu_temp():
    """Liest die CPU-Temperatur (funktioniert auf dem Raspberry Pi)."""
    try:
        # Bei Raspberry Pi OS liegt die Temperatur oft in /sys/class/thermal/
        # oder wird von psutil über sensors_temperatures() bereitgestellt.
        temps = psutil.sensors_temperatures()
        if 'cpu_thermal' in temps:
            return temps['cpu_thermal'][0].current
        elif 'coretemp' in temps:
            return temps['coretemp'][0].current
        return 0.0
    except Exception:
        return 0.0

def main():
    print("[i] System-Monitor gestartet. Zeichne Daten auf...")
    
    # Initialisierung der CSV mit den neuen Spalten
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp", 
            "cpu_percent", 
            "cpu_temp_c", 
            "cpu_freq_mhz", 
            "ram_percent", 
            "ram_used_mb", 
            "swap_percent", 
            "disk_percent", 
            "load_avg_1m"
        ])

    # Listen für die Statistik am Ende
    history = {
        "cpu": [], "temp": [], "freq": [], "ram": [], 
        "swap": [], "disk": [], "load": []
    }
    
    try:
        while True:
            # 1. CPU & RAM
            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory()
            swap = psutil.swap_memory()
            
            # 2. Temperatur & Takt
            temp = get_cpu_temp()
            freq = psutil.cpu_freq()
            freq_mhz = freq.current if freq else 0.0
            
            # 3. Festplatte & Load Average
            disk = psutil.disk_usage('/')
            load_avg = psutil.getloadavg()[0] # 1-Minuten-Durchschnitt
            
            # Werte zur Historie hinzufügen
            history["cpu"].append(cpu)
            history["temp"].append(temp)
            history["freq"].append(freq_mhz)
            history["ram"].append(ram.percent)
            history["swap"].append(swap.percent)
            history["disk"].append(disk.percent)
            history["load"].append(load_avg)
            
            # In CSV schreiben
            with open(CSV_PATH, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(timespec='seconds'),
                    round(cpu, 1),
                    round(temp, 1),
                    round(freq_mhz, 0),
                    round(ram.percent, 1),
                    round(ram.used / (1024**2), 1),
                    round(swap.percent, 1),
                    round(disk.percent, 1),
                    round(load_avg, 2)
                ])
            
            time.sleep(1.0) # Jede Sekunde messen

    except KeyboardInterrupt:
        print("\n[i] System-Monitor beendet.")
        if history["cpu"]:
            print("=" * 65)
            print("  SYSTEM-STATISTIK (Zusammenfassung)")
            print("=" * 65)
            print(f"  {'Metrik':<20} | {'Min':<8} | {'Durchschnitt':<12} | {'Max':<8}")
            print("-" * 65)
            
            def print_stat(name, key, unit=""):
                if not history[key]: return
                mn = min(history[key])
                avg = sum(history[key]) / len(history[key])
                mx = max(history[key])
                print(f"  {name:<20} | {mn:>6.1f}{unit:<1} | {avg:>10.1f}{unit:<1} | {mx:>6.1f}{unit:<1}")

            print_stat("CPU Last", "cpu", "%")
            print_stat("CPU Temperatur", "temp", "°C")
            print_stat("CPU Takt", "freq", "MHz")
            print_stat("RAM Last", "ram", "%")
            print_stat("Swap Last", "swap", "%")
            print_stat("Festplatte", "disk", "%")
            print_stat("Load Average", "load", "")
            
            print("=" * 65)
            print(f"  Detaillierte Logs gespeichert in: {CSV_PATH}")
            print("=" * 65)

if __name__ == "__main__":
    main()