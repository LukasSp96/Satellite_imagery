# Zentrale Pfade des Projekts.
# Alle anderen Dateien importieren von hier, statt selbst mit __file__ zu rechnen.
# -> Wird eine Datei verschoben, stimmen die Pfade trotzdem.
#
# Lokal:   Daten in <Projekt>/data/, Ausgaben in <Projekt>/outputs/
# Kaggle:  Daten im angehängten Datensatz unter /kaggle/input/... (nur lesbar, wird automatisch gesucht),
#          Ausgaben in /kaggle/working/outputs/ (wird bei "Save Version" mitgespeichert)

import os
import hashlib
import warnings
from pathlib import Path

# src/paths.py -> eine Ebene hoch = Projektordner (auf Kaggle: der geklonte Repo-Ordner)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KAGGLE_INPUT = Path('/kaggle/input')
ON_KAGGLE = KAGGLE_INPUT.exists()


def find_kaggle_data_dir(max_depth=5):
    """Sucht im angehängten Kaggle-Datensatz den Ordner, der BigEarthNet-S2-Metadata enthält.
    Kaggle hängt Datensätze je nach Version unterschiedlich tief ein (z. B. /kaggle/input/datasets/<nutzer>/<datensatz>/).
    Deshalb Ebene für Ebene suchen und beim ersten Treffer aufhören. NICHT rglob: das würde alle ~30.000
    Patch-Ordner durchlaufen und dauert auf dem Netzlaufwerk von Kaggle viele Minuten."""
    for depth in range(1, max_depth + 1):
        hits = sorted(KAGGLE_INPUT.glob('*/' * (depth - 1) + 'BigEarthNet-S2-Metadata'))
        if len(hits) > 1:
            # Mehrere Datensätze angehängt: gewählt wird der alphabetisch erste -> evtl. nicht der gewünschte
            found = '\n'.join(f'  {h.parent}' for h in hits)
            warnings.warn(f'Mehrere BigEarthNet-Datensätze gefunden:\n{found}\nVerwendet wird: {hits[0].parent}\n'
                          'Am besten nur den Datensatz mit den meisten Kacheln als Input anhängen.')
        if hits:
            return str(hits[0].parent)
    raise FileNotFoundError('Kein Datensatz mit "BigEarthNet-S2-Metadata" unter /kaggle/input gefunden '
                            f'(bis Tiefe {max_depth}). Datensatz über "Add Input" angehängt?')


if ON_KAGGLE:
    DATA_DIR = find_kaggle_data_dir()
    OUTPUT_DIR = '/kaggle/working/outputs'                     # außerhalb des Repo-Ordners -> stört git pull nicht
else:
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')          # in .gitignore

RUNS_DIR = os.path.join(OUTPUT_DIR, 'runs')                     # ein Unterordner pro Trainingslauf

# Normalisierungswerte gehören zum Code und liegen deshalb im Repo, nicht bei den Bilddaten.
# Auf Kaggle kommen sie so über "git clone" mit, der Kaggle-Datensatz enthält nur Rohdaten.
# Eine Datei pro Datenkonstellation (Kacheln + subset),
# z. B. data/norm_stats/T29SNB-20171201+T29UNB-20180529+T33UUP-20170613_clean.json
NORM_STATS_DIR = os.path.join(PROJECT_ROOT, 'data', 'norm_stats')
MAX_TILES_IN_NAME = 4       # bei mehr Kacheln würde der Dateiname zu lang -> Kurz-Hash statt Kachelliste


def tile_code(tile):
    """'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP' -> 'T33UUP' (Kachelkennung = letzter Namensteil).
    Achtung: nicht eindeutig, BigEarthNet enthält manche Kacheln mit mehreren Aufnahmedaten (z. B. T29SNB 3x)."""
    return tile.rsplit('_', 1)[-1]


def tile_label(tile):
    """'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP' -> 'T33UUP-20170613' (Kachel + Aufnahmedatum = eindeutig)"""
    return f'{tile_code(tile)}-{tile.split("_")[2][:8]}'


def norm_stats_name(tiles, subset):
    """Eindeutiger Name für eine Datenkonstellation, unabhängig von der Reihenfolge der Kacheln.
    ('...20170613..._T33UUP', '...20171201..._T29SNB'), 'clean' -> 'T29SNB-20171201+T33UUP-20170613_clean'
    Viele Kacheln: '12tiles-3f9a1c2e_clean' (Hash über die vollständigen, sortierten Kachelnamen)."""
    tiles = sorted(tiles)
    if len(tiles) <= MAX_TILES_IN_NAME:
        key = '+'.join(sorted(tile_label(t) for t in tiles))
    else:
        key = f'{len(tiles)}tiles-{hashlib.sha1(",".join(tiles).encode()).hexdigest()[:8]}'
    return f'{key}_{subset}'


def norm_stats_path(tiles, subset):
    """Pfad der Normalisierungswerte für diese Kacheln und dieses subset."""
    return os.path.join(NORM_STATS_DIR, f'{norm_stats_name(tiles, subset)}.json')
