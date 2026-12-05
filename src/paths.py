# Zentrale Pfade des Projekts.
# Alle anderen Dateien importieren von hier, statt selbst mit __file__ zu rechnen.
# -> Wird eine Datei verschoben, stimmen die Pfade trotzdem.
#
# Lokal:   Daten in <Projekt>/data/, Ausgaben in <Projekt>/outputs/
# Kaggle:  Daten im angehängten Datensatz unter /kaggle/input/... (nur lesbar, wird automatisch gesucht),
#          Ausgaben in /kaggle/working/outputs/ (wird bei "Save Version" mitgespeichert)

import os
from pathlib import Path

# src/paths.py -> eine Ebene hoch = Projektordner (auf Kaggle: der geklonte Repo-Ordner)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KAGGLE_INPUT = Path('/kaggle/input')
ON_KAGGLE = KAGGLE_INPUT.exists()


def find_kaggle_data_dir():
    """Sucht im angehängten Kaggle-Datensatz den Ordner, der BigEarthNet-S2-Metadata enthält.
    rglob sucht beliebig tief, weil Kaggle Datensätze je nach Version unterschiedlich verschachtelt einhängt
    (z. B. /kaggle/input/datasets/<nutzer>/<datensatz>/...)."""
    hits = sorted(KAGGLE_INPUT.rglob('BigEarthNet-S2-Metadata'))
    if not hits:
        raise FileNotFoundError('Kein Datensatz mit "BigEarthNet-S2-Metadata" unter /kaggle/input gefunden. '
                                'Datensatz über "Add Input" angehängt?')
    return str(hits[0].parent)


if ON_KAGGLE:
    DATA_DIR = find_kaggle_data_dir()
    OUTPUT_DIR = '/kaggle/working/outputs'                     # außerhalb des Repo-Ordners -> stört git pull nicht
else:
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')          # in .gitignore

RUNS_DIR = os.path.join(OUTPUT_DIR, 'runs')                     # ein Unterordner pro Trainingslauf

# Normalisierungswerte gehören zum Code (hängen von TILE ab) und liegen deshalb im Repo, nicht bei den Bilddaten.
# Auf Kaggle kommt die Datei so über "git clone" mit, der Kaggle-Datensatz enthält nur Rohdaten.
NORM_STATS_PATH = os.path.join(PROJECT_ROOT, 'data', 'norm_stats.json')
