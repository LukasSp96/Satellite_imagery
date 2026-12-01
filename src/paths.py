# Zentrale Pfade des Projekts.
# Alle anderen Dateien importieren von hier, statt selbst mit __file__ zu rechnen.
# -> Wird eine Datei verschoben, stimmen die Pfade trotzdem.

import os

# src/paths.py -> eine Ebene hoch = Projektordner
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')      # in .gitignore
RUNS_DIR = os.path.join(OUTPUT_DIR, 'runs')             # ein Unterordner pro Trainingslauf
