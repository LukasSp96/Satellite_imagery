# Satellite Imagery
#
# Startet mehrere Trainingsläufe nacheinander. Jeder Lauf landet in outputs/runs/<run_name>/
# (config.json, history.csv, model.pth) und kann später mit results.py ausgewertet werden.
#
# Aufruf vom Projektordner aus:  python -m scripts.run_experiments

import itertools
import os
import time

import pandas as pd

from src.early_fusion import DEFAULT_CONFIG, run_experiment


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

    experiments = expand_grid(GRID)
    print(f'{len(experiments)} Läufe geplant\n')

    start = time.time()
    summary = []
    for i, overrides in enumerate(experiments, start=1):
        config = {**DEFAULT_CONFIG, **overrides}       # Standardwerte, überschrieben durch die Grid-Werte
        print(f'##### Lauf {i}/{len(experiments)}: {overrides} #####')

        run_dir = run_experiment(config)

        # Kurze Zusammenfassung: bester Validation-Wert dieses Laufs
        history = pd.read_csv(os.path.join(run_dir, 'history.csv'))
        val = history[history['phase'] == 'validation']
        best = val.loc[val[config['selection_metric']].idxmax()]
        summary.append({**overrides, 'best_epoch': int(best['epoch']),
                        'mAP_micro': best['mAP_micro'], 'mAP_macro': best['mAP_macro'],
                        'run': os.path.basename(run_dir)})

    print(f'Alle Läufe fertig in {(time.time() - start) / 60:.1f} min\n')
    print(pd.DataFrame(summary).to_string(index=False))
