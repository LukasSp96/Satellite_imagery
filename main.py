# Satellite Imagery – zentraler Einstiegspunkt
#
# 1. Trainiert alle Kombinationen aus dem gewählten Experiment (EXPERIMENT) nacheinander.
#    Jeder Lauf landet in outputs/runs/<EXPERIMENT>/<run_name>/ (config.json, history.csv, model.pth).
# 2. Wertet die neuen Läufe direkt aus: Tabelle + Plots in outputs/figures/<EXPERIMENT>/.
# Die komplette Konsolenausgabe wird zusätzlich in outputs/runs/<EXPERIMENT>/log_<zeitstempel>.txt gespeichert.
#
# Aufruf:  python main.py

import itertools
import os
import sys
import time
from datetime import datetime

import torch
import matplotlib.pyplot as plt

from src.early_fusion import DEFAULT_CONFIG, run_experiment, check_config
from src.paths import RUNS_DIR
from src.plotting import RunResults


#########################################################################
###   Experimente definieren                                          ###
###   Nur angeben, was sich gegenüber DEFAULT_CONFIG ändert.          ###
###   Jede Kombination der Listen wird trainiert.                     ###
#########################################################################

# Name aus dem, was GLEICH bleibt: EF/LF (Fusion), T<n> (Kacheln), E<n> (Epochen), optional aug, cld<p>, md<p>
EXPERIMENTS = {
    # 1) Overfitting-Test: Train-Loss muss gegen 0, Train-mAP gegen 1 gehen (sonst Fehler im Code)
    'DEBUG_overfit': {
        'modalities': [('s2', 's1')], 'overfit_test': [True], 'lr': [1e-3], 'epochs': [30], 'seed': [0],
    },
    # 2) Baselines
    'EF_T3_E15': {
        'modalities': [('s2', 's1'), ('s2',), ('s1',)], 'seed': [0, 1, 2],
    },
    # 3) Gegen Overfitting: nur Augmentation (direkt mit EF_T3_E15 vergleichbar)
    'EF_T3_E15_aug': {
        'modalities': [('s2', 's1'), ('s2',), ('s1',)], 'augment': [True], 'seed': [0, 1, 2],
    },
    # 4) Zusätzliche Regularisierung ausprobieren (2x2x2 = 8 Läufe, erst nur Seed 0)
    'EF_T3_E15_aug_reg': {
        'modalities': [('s2', 's1')], 'augment': [True],
        'weight_decay': [0.0, 0.05], 'dropout': [0.0, 0.3], 'label_smoothing': [0.0, 0.1], 'seed': [0],
    },
    # 5) Optional: Loss gegen Klassen-Ungleichgewicht (4 Läufe, Seed 0)
    'EF_T3_E15_aug_loss': {
        'modalities': [('s2', 's1')], 'augment': [True],
        'pos_weight': [None, 'sqrt'], 'focal_gamma': [0.0, 2.0], 'seed': [0],
    },
    # 6) Training mit synthetischen Wolken
    'EF_T3_E15_aug_cld100': {
        'modalities': [('s2', 's1'), ('s2',)], 'augment': [True], 'cloud_aug_max': [1.0], 'seed': [0, 1, 2],
    },
    # 7) Wolken + Modality Dropout
    'EF_T3_E15_aug_cld100_md30': {
        'modalities': [('s2', 's1')], 'augment': [True], 'cloud_aug_max': [1.0],
        'modality_dropout': [0.3], 'seed': [0, 1, 2],
    },
    # 8) Dual-Encoder (Late Fusion)
    'LF_T3_E15_aug_cld100_md30': {
        'modalities': [('s2', 's1')], 'fusion': ['concat', 'gated'], 'augment': [True],
        'cloud_aug_max': [1.0], 'modality_dropout': [0.3], 'seed': [0, 1, 2],
    },
}

# <<< HIER auswählen, welches Experiment jetzt trainiert wird >>>
EXPERIMENT = 'DEBUG_overfit'

ALLOW_CPU = False       # True = auch ohne GPU trainieren (sehr langsam)

GRID = EXPERIMENTS[EXPERIMENT]


def expand_grid(grid):
    """{'a': [1, 2], 'b': [3]}  ->  [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]   (alle Kombinationen)"""
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


class Tee:
    """Schreibt alles, was sonst nur in der Konsole landet, zusätzlich in eine Datei."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):            # alles andere (z. B. isatty) an die Konsole weiterreichen
        return getattr(self.stream, name)


def start_log(experiment):
    """Leitet stdout und stderr (print, Warnungen, Tracebacks) zusätzlich in
    outputs/runs/<experiment>/log_<zeitstempel>.txt um. Gibt den Pfad zurück."""
    log_dir = os.path.join(RUNS_DIR, experiment)
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f'log_{datetime.now():%Y%m%d-%H%M%S}.txt')
    log_file = open(path, 'a', encoding='utf-8', buffering=1)    # buffering=1: jede Zeile sofort schreiben
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    return path


if __name__ == "__main__":    # nötig wegen num_workers > 0 unter Windows

    if not torch.cuda.is_available() and not ALLOW_CPU:
        raise SystemExit('Keine GPU gefunden. Prüfen: python -c "import torch; print(torch.__version__, '
                         'torch.cuda.is_available())"  (oder ALLOW_CPU = True setzen)')

    log_path = start_log(EXPERIMENT)
    print(f'Log: {log_path}')

    #########################################################################
    ###   1. Training                                                     ###
    #########################################################################

    experiments = expand_grid(GRID)
    for overrides in experiments:           # alle Läufe VOR dem Training prüfen (Tippfehler, falsche Kombinationen)
        check_config({**DEFAULT_CONFIG, 'experiment': EXPERIMENT, **overrides})
    print(f'{len(experiments)} Läufe geplant -> outputs/runs/{EXPERIMENT}/\n')

    # Variierte Hyperparameter (außer Modalität und Seed, die stehen immer drin) kommen in den Laufnamen
    name_params = [k for k, v in GRID.items() if k not in ('modalities', 'seed') and len(v) > 1]

    start = time.time()
    new_runs = []
    for i, overrides in enumerate(experiments, start=1):
        # Standardwerte, überschrieben durch Experimentnamen und Grid-Werte
        config = {**DEFAULT_CONFIG, 'experiment': EXPERIMENT, **overrides}
        print(f'##### Lauf {i}/{len(experiments)}: {overrides} #####')
        run_dir = run_experiment(config, name_params)
        new_runs.append(os.path.basename(run_dir))

    print(f'Alle Läufe fertig in {(time.time() - start) / 60:.1f} min\n')

    #########################################################################
    ###   2. Auswertung (nur die Läufe von gerade eben)                   ###
    #########################################################################

    results = RunResults(EXPERIMENT).only_runs(new_runs)
    print(results.summary_table('mAP_micro').round(4).to_string(), '\n')
    print(results.summary_table('mAP_macro').round(4).to_string(), '\n')
    results.plot_learning_curves('mAP_micro')
    results.plot_learning_curves('loss')
    results.plot_comparison('mAP_micro')
    plt.show()
