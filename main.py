# Satellite Imagery – zentraler Einstiegspunkt
#
# 1. Trainiert alle Kombinationen aus GRID nacheinander.
#    Jeder Lauf landet in outputs/runs/<EXPERIMENT>/<run_name>/ (config.json, history.csv, model.pth).
# 2. Wertet die neuen Läufe direkt aus: Tabelle + Plots in outputs/figures/<EXPERIMENT>/.
#    (Alle Läufe eines Experiments auswerten: python -m src.plotting <EXPERIMENT>)
#
# Aufruf:  python main.py

import itertools
import os
import time

import matplotlib.pyplot as plt

from src.early_fusion import DEFAULT_CONFIG, run_experiment
from src.plotting import RunResults


#########################################################################
###   Experimente definieren                                          ###
###   Nur angeben, was sich gegenüber DEFAULT_CONFIG ändert.          ###
#########################################################################

# Ordner für alle Läufe dieses GRID: outputs/runs/<EXPERIMENT>/
# Name aus dem, was GLEICH bleibt: EF/LF (Fusion), T<n> (Kacheln), E<n> (Epochen), optional aug, cld<p>, md<p>
EXPERIMENT = 'EF_T3_E4'

# Jede Kombination wird trainiert: hier 3 Modalitäten x 3 Seeds = 9 Läufe
GRID = {
    'modalities': [('s2', 's1'), ('s2',), ('s1',)],
    'seed': [0, 1, 2],
}

# Beispiel für später (Lernrate variieren, z. B. EXPERIMENT = 'EF_T3_E15_lrsweep'):
# GRID = {
#     'modalities': [('s2', 's1')],
#     'lr': [1e-3, 1e-4, 1e-5],     # variiert -> steht automatisch im Laufnamen (s2_s1_lr0.001_seed0_...)
#     'seed': [0, 1, 2],
# }


def expand_grid(grid):
    """{'a': [1, 2], 'b': [3]}  ->  [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]   (alle Kombinationen)"""
    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


if __name__ == "__main__":    # nötig wegen num_workers > 0 unter Windows

    #########################################################################
    ###   1. Training                                                     ###
    #########################################################################

    experiments = expand_grid(GRID)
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
    results.plot_learning_curves('mAP_micro')
    results.plot_learning_curves('loss')
    results.plot_comparison('mAP_micro')
    plt.show()
