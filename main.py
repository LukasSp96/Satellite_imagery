# Satellite Imagery – zentraler Einstiegspunkt
#
# 1. Trainiert alle Kombinationen aus GRID nacheinander.
#    Jeder Lauf landet in outputs/runs/<run_name>/ (config.json, history.csv, model.pth).
# 2. Wertet die neuen Läufe direkt aus: Tabelle + Plots in outputs/figures/.
#    (Alle bisherigen Läufe zusammen auswerten: python src/plotting.py)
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

# Jede Kombination wird trainiert: hier 3 Modalitäten x 3 Seeds = 9 Läufe
GRID = {
    'modalities': [('s2', 's1'), ('s2',), ('s1',)],
    'seed': [0, 1, 2],
}

# Beispiel für später (Lernrate variieren):
# GRID = {
#     'modalities': [('s2', 's1')],
#     'lr': [1e-3, 1e-4, 1e-5],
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
    print(f'{len(experiments)} Läufe geplant\n')

    start = time.time()
    new_runs = []
    for i, overrides in enumerate(experiments, start=1):
        config = {**DEFAULT_CONFIG, **overrides}       # Standardwerte, überschrieben durch die Grid-Werte
        print(f'##### Lauf {i}/{len(experiments)}: {overrides} #####')
        run_dir = run_experiment(config)
        new_runs.append(os.path.basename(run_dir))

    print(f'Alle Läufe fertig in {(time.time() - start) / 60:.1f} min\n')

    #########################################################################
    ###   2. Auswertung (nur die Läufe von gerade eben)                   ###
    #########################################################################

    results = RunResults().only_runs(new_runs)
    print(results.summary_table('mAP_micro').round(4).to_string(), '\n')
    results.plot_learning_curves('mAP_micro')
    results.plot_learning_curves('loss')
    results.plot_comparison('mAP_micro')
    plt.show()
