# Satellite Imagery
#
# Training für alle Fusionsarten (early / concat / gated, siehe src/models.py).
#
# Aufruf vom Projektordner aus:
#   Einzelner Lauf:    python -m src.early_fusion    (nutzt DEFAULT_CONFIG)
#   Mehrere Läufe:     python main.py                (ruft run_experiment() mit verschiedenen Configs auf)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchmetrics import MetricCollection
from torchmetrics.classification import MultilabelAveragePrecision, MultilabelF1Score

from src.dataset import BigEarthNetDataset
from src.paths import RUNS_DIR, tile_code
from src.models import build_model

import time
import copy
import os
import json
import warnings
from datetime import datetime

import pandas as pd


# Alles, was sich zwischen Experimenten ändern kann, steht in der Config.
# main.py überschreibt nur die Einträge, die sich ändern sollen (GRID).
DEFAULT_CONFIG = {
    # Experiment = Gruppe von Läufen, die zusammen verglichen werden -> Ordner outputs/runs/<experiment>/
    # Name aus dem, was im Experiment GLEICH bleibt: EF/LF (Fusion), T<n> (Kacheln), E<n> (Epochen),
    # optional aug, cld<p>, md<p>; lr/bs nur, wenn vom Standard abweichend. Beispiel: 'EF_T3_E15_aug'
    'experiment': 'EF_T3_E15',
    'model': 'resnet18',
    'modalities': ('s2', 's1'),     # ('s2', 's1') = Early Fusion, ('s2',) / ('s1',) = Baselines
    'fusion': 'early',              # 'early' | 'concat' | 'gated'
    'init_conv1': True,             # ImageNet-Filter für RGB in conv1 übernehmen
    # Daten: Kacheln als volle Namen oder Kurzform, z. B. ('T33UUP',) oder ('T33UUP', 'T29SNB', 'T29UNB') -> Name T<n>
    'tiles': BigEarthNetDataset.TILE,
    # 'clean' = ohne Patches mit Wolken/Schnee (Empfehlung BigEarthNet), 'cloudy', 'all'
    'subset': 'clean',
    # Robustheits-Training (src/clouds.py) - wirkt NUR auf den Train-Split, Validation bleibt unverändert:
    'cloud_aug_max': 0.0,           # zufällige synthetische Wolken bis zu diesem Anteil (0..1), 0 = aus  -> Name cld<p>
    'cloud_aug_prob': 0.5,          # Anteil der Trainingsbilder, die überhaupt Wolken bekommen
    'modality_dropout': 0.0,        # Wahrscheinlichkeit, S2 komplett auszublenden (nur S2+S1), 0 = aus -> Name md<p>
    # NEU: gegen Overfitting (alles 0/False = wie bisher)
    'augment': False,               # zufällige Flips/90°-Rotationen im Training -> Name aug
    'weight_decay': 0.0,            # AdamW-Regularisierung, z. B. 0.05
    'dropout': 0.0,                 # Dropout vor dem Klassifikator, z. B. 0.3
    'label_smoothing': 0.0,         # z. B. 0.1: Ziele 0.05/0.95 statt 0/1
    # NEU: Klassen-Ungleichgewicht (Standard = normales BCEWithLogitsLoss)
    'pos_weight': None,             # None | 'sqrt' | 'linear': seltene Klassen stärker gewichten
    'pos_weight_max': 10.0,         # Obergrenze der Gewichte
    'focal_gamma': 0.0,             # Focal Loss, z. B. 2.0 (0.0 = aus)
    'lr': 0.0001,
    'scheduler': 'cosine',          # 'cosine' (fällt über alle Epochen auf ~0) | 'step' (alle 7 Epochen x0,1)
    'batch_size': 32,
    'epochs': 15,
    'seed': 0,                      # gleicher Seed = gleiche Initialisierung und Batch-Reihenfolge -> reproduzierbar
    # Nach dieser Validation-Metrik wird das beste Modell (= beste Epoche) ausgewählt.
    # micro statt macro: macro wird durch Klassen verzerrt, die in der Kachel gar nicht vorkommen.
    'selection_metric': 'mAP_micro',
    # Overfitting-Test: nur 64 Train-Patches -> Train-Loss muss gegen 0 gehen, sonst steckt ein Fehler im Code
    'overfit_test': False,
}

# Feste Einstellungen (ändern sich nicht zwischen Experimenten)
NUM_CLASSES = 19
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_WORKERS = 4
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True       # NEU: schnellere Faltungen bei fester Bildgröße (120x120)


class MultiLabelLoss(nn.Module):
    """NEU: BCE mit optional pos_weight, Focal Loss und Label Smoothing.
    Mit pos_weight=None, gamma=0, smoothing=0 identisch zu nn.BCEWithLogitsLoss()."""

    def __init__(self, pos_weight=None, gamma=0.0, smoothing=0.0):
        super().__init__()
        self.register_buffer('pos_weight', pos_weight)     # wandert mit .to(DEVICE) auf die GPU
        self.gamma, self.smoothing = gamma, smoothing

    def forward(self, logits, targets):
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight, reduction='none')
        if self.gamma > 0:
            p = torch.sigmoid(logits)
            p_t = p * targets + (1 - p) * (1 - targets)       # Wahrscheinlichkeit für die richtige Antwort
            loss = (1 - p_t) ** self.gamma * loss             # sichere Treffer zählen weniger
        return loss.mean()


def compute_pos_weight(counts, n_samples, mode, max_weight):
    """NEU: Gewicht pro Klasse = negative / positive Beispiele, optional Wurzel, gedeckelt.
    Klassen ohne Train-Beispiele bekommen 1 (sonst Division durch 0)."""
    w = (n_samples - counts) / counts.clamp(min=1)
    if mode == 'sqrt':
        w = w.sqrt()
    w = w.clamp(min=1.0, max=max_weight)
    w[counts == 0] = 1.0
    return w


def train_model(model, criterion, optimizer, scheduler, dataloaders, dataset_sizes, num_epochs, selection_metric):
    since = time.time()

    # Multi-Label-Metriken (wie im reBEN-Paper: AP und F1, jeweils macro und micro)
    # macro = Mittel über die Klassen (jede Klasse zählt gleich), micro = über alle Einzelentscheidungen
    metrics = MetricCollection({
        'mAP_macro': MultilabelAveragePrecision(num_labels=NUM_CLASSES, average='macro'),
        'mAP_micro': MultilabelAveragePrecision(num_labels=NUM_CLASSES, average='micro'),
        'F1_macro':  MultilabelF1Score(num_labels=NUM_CLASSES, average='macro'),     # Schwelle 0.5
        'F1_micro':  MultilabelF1Score(num_labels=NUM_CLASSES, average='micro'),
    }).to(DEVICE)

    best_model_wts = copy.deepcopy(model.state_dict())
    best_score = -1.0

    # Eine Zeile pro Epoche und Phase -> wird in run_experiment() als history.csv gespeichert
    history = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()      # Spitzenwert ab hier messen
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'validation']:
            if phase == 'train':
                model.train()   # Set model to training mode
            else:
                model.eval()    # Set model to evaluate mode

            running_loss = 0.0
            phase_start = time.time()
            lr = optimizer.param_groups[0]['lr']    # vor scheduler.step() auslesen = Lernrate, mit der diese Epoche lief

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE, non_blocking=True)      # NEU: non_blocking (mit pin_memory schneller)
                labels = labels.to(DEVICE, non_blocking=True)

                # forward pass
                # track history only if in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)                   # Logits [B, 19]
                    loss = criterion(outputs, labels)         # enthält das Sigmoid selbst

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)

                probabilities = torch.sigmoid(outputs)        # Wahrscheinlichkeit pro Klasse, unabhängig voneinander
                # detach: Rechengraph nicht mitspeichern | int: Metriken erwarten Labels als 0/1-Ganzzahlen
                metrics.update(probabilities.detach(), labels.int())

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            results = metrics.compute()
            metrics.reset()             # WICHTIG: sonst mischen sich Train- und Validation-Werte

            print(f"{phase:10s} Loss: {epoch_loss:.4f}  "
                  f"mAP macro/micro: {results['mAP_macro']:.4f}/{results['mAP_micro']:.4f}  "
                  f"F1 macro/micro: {results['F1_macro']:.4f}/{results['F1_micro']:.4f}")

            # Logging: .item() macht aus den GPU-Tensoren normale Python-Zahlen
            history.append({
                'epoch': epoch,
                'phase': phase,
                'loss': epoch_loss,
                **{name: value.item() for name, value in results.items()},   # mAP_macro, mAP_micro, F1_macro, F1_micro
                'lr': lr,
                'seconds': time.time() - phase_start,
                'gpu_mem_gb': torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
            })

            # deep copy the model
            if phase == 'validation' and results[selection_metric] > best_score:
                best_score = results[selection_metric].item()
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best validation {selection_metric}: {best_score:.4f}')

    # load best model weights
    # (welche Epoche das war, steht in der History: max. selection_metric in den Validation-Zeilen)
    model.load_state_dict(best_model_wts)
    return model, history


def check_config(config):
    """Bricht ab, wenn die Config Einträge enthält, die es in DEFAULT_CONFIG nicht gibt,
    oder wenn Werte nicht zusammenpassen. Sonst würde ein Tippfehler nur in config.json landen, aber nie wirken."""
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f'Unbekannte Config-Einträge: {sorted(unknown)}. Erlaubt sind: {sorted(DEFAULT_CONFIG)}')
    if config['scheduler'] not in ('cosine', 'step'):
        raise ValueError(f"scheduler muss 'cosine' oder 'step' sein, nicht {config['scheduler']!r}")
    if config['modality_dropout'] > 0 and set(config['modalities']) != {'s2', 's1'}:
        warnings.warn('modality_dropout wirkt nur bei modalities=(s2, s1) und wird hier ignoriert')
    if config['cloud_aug_max'] > 0 and 's2' not in config['modalities']:
        warnings.warn('cloud_aug_max wirkt nur mit S2 und wird hier ignoriert')
    # NEU
    if config['fusion'] not in ('early', 'concat', 'gated'):
        raise ValueError(f"fusion muss 'early', 'concat' oder 'gated' sein, nicht {config['fusion']!r}")
    if config['fusion'] != 'early' and set(config['modalities']) != {'s2', 's1'}:
        raise ValueError(f"fusion={config['fusion']!r} braucht modalities=(s2, s1), nicht {config['modalities']}")
    if config['pos_weight'] not in (None, 'sqrt', 'linear'):
        raise ValueError(f"pos_weight muss None, 'sqrt' oder 'linear' sein, nicht {config['pos_weight']!r}")


def check_experiment_name(config):
    """Warnt, wenn T<n> / E<n> / cld<p> / md<p> / aug im Experimentnamen nicht zur Config passen."""
    parts = config['experiment'].split('_')
    expected = {
        'T': 1 if isinstance(config['tiles'], str) else len(set(config['tiles'])),   # Anzahl Kacheln
        'E': config['epochs'],
        'cld': round(config['cloud_aug_max'] * 100),       # cld100 = Wolken bis 100 %
        'md': round(config['modality_dropout'] * 100),     # md30 = 30 % Modality Dropout
    }
    for prefix, value in expected.items():
        in_name = [p for p in parts if p.startswith(prefix) and p[len(prefix):].isdigit()]
        for p in in_name:
            if int(p[len(prefix):]) != value:
                warnings.warn(f"Experiment '{config['experiment']}': {p} passt nicht zu {prefix}{value}")
        if prefix in ('cld', 'md') and value > 0 and not in_name:
            warnings.warn(f"Experiment '{config['experiment']}': {prefix}{value} ist aktiv, fehlt aber im Namen")
    # NEU
    if 'aug' in parts and not config['augment']:
        warnings.warn(f"Experiment '{config['experiment']}': 'aug' im Namen, aber augment=False")
    if config['augment'] and 'aug' not in parts:
        warnings.warn(f"Experiment '{config['experiment']}': augment ist aktiv, 'aug' fehlt aber im Namen")


def make_run_name(config, name_params=()):
    """z. B. 's2_s1_lr0.001_seed0_20261205-153012'
    name_params: Hyperparameter, die im Experiment variieren (außer modalities/seed) -> kommen in den Namen.
    Zeitstempel am Ende, damit eine Wiederholung nichts überschreibt."""
    parts = ['_'.join(config['modalities'])]
    parts += [format_param(k, config[k]) for k in name_params]
    parts += [f"seed{config['seed']}", f'{datetime.now():%Y%m%d-%H%M%S}']
    return '_'.join(parts)


def format_param(key, value):
    """Ein Hyperparameter als Teil des Laufnamens: lr 0.001 -> 'lr0.001', tiles -> 'T29SNB-T33UUP' (Kurzformen)."""
    if key == 'tiles':
        tiles = (value,) if isinstance(value, str) else value
        return '-'.join(sorted(tile_code(t) for t in tiles))
    if isinstance(value, float):
        return f'{key}{value:g}'
    return f'{key}{value}'


def run_experiment(config, name_params=()):
    """Ein kompletter Lauf: Daten laden, Modell bauen, trainieren,
    alles in outputs/runs/<experiment>/<run_name>/ speichern.
    config: Dictionary wie DEFAULT_CONFIG. name_params: siehe make_run_name. Gibt den Run-Ordner zurück.
    """
    modalities = tuple(config['modalities'])
    check_config(config)
    check_experiment_name(config)

    # Seed VOR Modell und DataLoadern setzen: beeinflusst Gewichtsinitialisierung und Shuffle-Reihenfolge
    torch.manual_seed(config['seed'])

    # Eigener Ordner pro Lauf innerhalb des Experiments, z. B. outputs/runs/EF_T3_E15/s2_s1_seed0_20261205-153012/
    run_name = make_run_name(config, name_params)
    run_dir = os.path.join(RUNS_DIR, config['experiment'], run_name)
    os.makedirs(run_dir, exist_ok=True)

    #########################################################################
    ###                     Dataset Loading                               ###
    #########################################################################

    sets = ['train', 'validation']
    # Wolken, Modality Dropout und Augmentation nur im Training: Validation misst immer auf denselben Bildern
    train_augment = {
        'cloud_aug_max': config['cloud_aug_max'],
        'cloud_aug_prob': config['cloud_aug_prob'],
        'modality_dropout': config['modality_dropout'],
        'augment': config['augment'],                       # NEU
    }
    image_datasets = {
        x: BigEarthNetDataset(split=x, modalities=modalities, tiles=config['tiles'], subset=config['subset'],
                              **(train_augment if x == 'train' else {}))
        for x in sets
    }
    in_channels = len(image_datasets['train'].band_names)   # 12, 10 oder 2, je nach modalities

    # NEU: Klassen-Häufigkeiten im Train-Split -> optionale Gewichte für die Loss
    pos_weight = None
    if config['pos_weight']:
        counts = image_datasets['train'].label_counts()
        pos_weight = compute_pos_weight(counts, len(image_datasets['train']),
                                        config['pos_weight'], config['pos_weight_max'])
        print('pos_weight:', ', '.join(f'{c[:12]}={w:.1f}' for c, w in
                                       zip(BigEarthNetDataset.CLASSES, pos_weight.tolist())))

    if config['overfit_test']:
        image_datasets['train'] = Subset(image_datasets['train'], range(64))

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=config['batch_size'], shuffle=(x == 'train'),
                      num_workers=NUM_WORKERS, persistent_workers=True,
                      pin_memory=(DEVICE.type == 'cuda'))          # NEU: schnelleres Kopieren zur GPU
        for x in sets
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in sets}
    print(f'=== {run_name}: {in_channels} Kanäle, Train {dataset_sizes["train"]}, Val {dataset_sizes["validation"]} ===')
    print(f'Gerät: {torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU (sehr langsam!)"}')   # NEU

    #########################################################################
    ###                      Model, Loss, Optimizer                       ###
    #########################################################################

    model = build_model(modalities, config['fusion'], config['init_conv1'], config['dropout']).to(DEVICE)

    # NEU: mit Standardwerten identisch zu nn.BCEWithLogitsLoss()
    criterion = MultiLabelLoss(pos_weight, config['focal_gamma'], config['label_smoothing']).to(DEVICE)
    # NEU: AdamW mit weight_decay=0.0 rechnet genau wie Adam -> alte Läufe bleiben vergleichbar
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    # scheduler
    if config['scheduler'] == 'cosine':   # Lernrate fällt sanft (Kosinus) auf ~0, passt sich an 'epochs' an
        step_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    else:                                 # 'step': alter Stand, alle 7 Epochen x0,1
        step_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    #########################################################################
    ###          Config speichern (VOR dem Training)                      ###
    ###   -> auch ein abgebrochener Lauf zeigt, was gestartet wurde       ###
    #########################################################################

    run_config = {
        'run_name': run_name,
        **config,
        'modalities': list(modalities),
        'tiles': list(image_datasets['validation'].tiles),  # volle Kachelnamen (Kurzformen aufgelöst)
        'n_train': dataset_sizes['train'],
        'n_val': dataset_sizes['validation'],
    }
    with open(os.path.join(run_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(run_config, f, indent=2)

    #########################################################################
    ###                      Training                                     ###
    #########################################################################

    model, history = train_model(model=model, criterion=criterion, optimizer=optimizer, scheduler=step_lr_scheduler,
                                 dataloaders=dataloaders, dataset_sizes=dataset_sizes,
                                 num_epochs=config['epochs'], selection_metric=config['selection_metric'])

    #########################################################################
    ###          History und bestes Modell speichern                      ###
    #########################################################################

    pd.DataFrame(history).to_csv(os.path.join(run_dir, 'history.csv'), index=False)
    torch.save(model.state_dict(), os.path.join(run_dir, 'model.pth'))
    print(f'Gespeichert in: {run_dir}\n')

    # GPU-Speicher freigeben, damit mehrere Läufe hintereinander im selben Prozess nicht volllaufen
    del model, optimizer
    torch.cuda.empty_cache()

    return run_dir


if __name__ == "__main__":
    run_experiment(DEFAULT_CONFIG)