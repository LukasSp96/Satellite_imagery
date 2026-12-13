import os
import json
import argparse
import torch
import numpy as np
from src.dataset import BigEarthNetDataset
from src.paths import norm_stats_path
from torch.utils.data import DataLoader


###########################################################################################
###     Mittelwert und Standardabweichung über alle Pixel aller Train-Patches           ###
###     -> data/norm_stats/<kacheln>_<subset>.json (eine Datei pro Datenkonstellation)  ###
###     Aufruf vom Projektordner aus:                                                   ###
###        python -m scripts.compute_norm_stats                  (subset 'clean')       ###
###        python -m scripts.compute_norm_stats --subset all                            ###
###        python -m scripts.compute_norm_stats --tiles T33UUP T29SNB  (andere Kacheln) ###
###     Danach die neue Datei committen, damit alle im Team dieselben Werte nutzen.     ###
###########################################################################################

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Normalisierungswerte für eine Datenkonstellation berechnen')
    parser.add_argument('--subset', default='clean', choices=['clean', 'all', 'cloudy'],
                        help="welche Patches: 'clean' (ohne Wolken/Schnee), 'all', 'cloudy'")
    parser.add_argument('--tiles', nargs='+', default=None,
                        help="Kacheln (volle Namen oder Kurzform wie T33UUP); ohne Angabe: TILE aus dataset.py")
    args = parser.parse_args()

    # Only train data - to prevent data leakage
    dataset = BigEarthNetDataset(split='train', normalize=False, subset=args.subset, tiles=args.tiles)
    out_path = norm_stats_path(dataset.tiles, args.subset)
    print(f'Berechne {out_path} aus {len(dataset)} Train-Patches ...')

    dataloader = DataLoader(dataset=dataset, batch_size=64, shuffle=False, num_workers=4)

    band_names = dataset.S2_BANDS + dataset.S1_BANDS            # Reihenfolge wie in __getitem__: erst S2, dann S1
    n_channels = len(band_names)                                # 12

    # float64: bei ~20 Mio. Pixeln mit Werten bis ~10000 wird float32 beim Aufsummieren ungenau
    channel_sum = torch.zeros(n_channels, dtype=torch.float64)      # sum of pixel values per channel
    channel_sq_sum = torch.zeros(n_channels, dtype=torch.float64)   # squared sum of pixel values per channel
    n_pixels = 0                                                    # total number of pixels per channel

    # ---------------------------------------------------------------
    # Schritt 2: Summen pro Kanal sammeln
    # ---------------------------------------------------------------
    for i, (inputs, _) in enumerate(dataloader):            # Labels werden hier nicht gebraucht -> _
        inputs = inputs.double()                            # [B, 12, 120, 120] in float64

        # über Batch (0), Höhe (2) und Breite (3) summieren -> bleibt nur die Kanal-Dimension [12] übrig
        channel_sum += inputs.sum(dim=(0, 2, 3))
        channel_sq_sum += (inputs ** 2).sum(dim=(0, 2, 3))

        # Pixel pro Kanal in diesem Batch: B * 120 * 120 (letzter Batch kann kleiner sein!)
        n_pixels += inputs.shape[0] * inputs.shape[2] * inputs.shape[3]

        print(f'Batch {i + 1}/{len(dataloader)}', end='\r')
    print()

    # ---------------------------------------------------------------
    # Schritt 3: Mittelwert und Standardabweichung ausrechnen
    #   Var(X) = E[X²] - E[X]²
    # ---------------------------------------------------------------
    mean = channel_sum / n_pixels
    std = torch.sqrt(channel_sq_sum / n_pixels - mean ** 2)

    print(f'{len(dataset)} Patches, {n_pixels} Pixel pro Kanal\n')
    print(f'{"Band":5s} {"mean":>10s} {"std":>10s}')
    for name, m, s in zip(band_names, mean.tolist(), std.tolist()):
        print(f'{name:5s} {m:10.2f} {s:10.2f}')

    # ---------------------------------------------------------------
    # Schritt 4: als JSON speichern (pro Bandname, plus Herkunft der Werte)
    # ---------------------------------------------------------------
    stats = {
        'source': {
            'tiles': list(dataset.tiles),       # aus welchen Kacheln die Werte stammen (volle Namen)
            'subset': args.subset,              # welche Patches (clean / all / cloudy)
            'split': 'train',
            'n_patches': len(dataset),
            'n_pixels_per_channel': n_pixels,
        },
        'bands': {
            name: {'mean': m, 'std': s}
            for name, m, s in zip(band_names, mean.tolist(), std.tolist())
        },
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f'\nGespeichert: {out_path}')