import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math

import pandas as pd
import rasterio
import os
import sys
import json
import warnings

from src.paths import DATA_DIR, NORM_STATS_PATH
from src.clouds import cloud_mask, add_clouds, random_clouds

class BigEarthNetDataset(Dataset):

    CLASSES = [ #### Die 19 Klassennamen, feste Reihenfolge
        'Arable land',
        'Broad-leaved forest',
        'Mixed forest',
        'Pastures',
        'Inland waters',
        'Coniferous forest',
        'Complex cultivation patterns',
        'Land principally occupied by agriculture, with significant areas of natural vegetation',
        'Urban fabric',
        'Industrial or commercial units',
        'Inland wetlands',
        'Transitional woodland, shrub',
        'Natural grassland and sparsely vegetated areas',
        'Moors, heathland and sclerophyllous vegetation',
        'Marine waters',
        'Coastal wetlands',
        'Permanent crops',
        'Beaches, dunes, sands',
        'Agro-forestry areas'
    ]
    S2_BANDS = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12']  
    ### 01 und 09 fehlen:
    ### Das reBEN-Paper (S. 3) lässt B01 und B09 weg, weil sie 60 m Auflösung haben und vor allem für Atmosphäre und Wolkenerkennung gedacht sind.
    S1_BANDS = ['VV', 'VH']

    # DATA_DIR und NORM_STATS_PATH kommen aus src/paths.py (lokal oder Kaggle)
    META_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2-Metadata')
    S1_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S1')
    S2_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2')
    # Verwendete Kacheln (je ein Aufnahmedatum pro Ort). Nach Änderung: python -m scripts.compute_norm_stats
    TILE = (
        'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP',     # Österreich,  3.305 Patches
        'S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB',     # Portugal,    8.011 Patches (Meer, Küste, Strand, Dauerkulturen, Agroforst)
        'S2A_MSIL2A_20180529T115401_N9999_R023_T29UNB',     # Irland,      3.899 Patches
    )
    NORM_STATS_PATH = NORM_STATS_PATH       # liegt im Repo (data/norm_stats.json), nicht bei den Bilddaten

    def __init__(self, split='train', modalities=('s2', 's1'), normalize=True,
                 subset='clean', cloud_coverage=0.0, cloud_aug_max=0.0, cloud_aug_prob=0.5,
                 modality_dropout=0.0):
        """subset:           'clean' (ohne Wolken/Schnee), 'cloudy' (echte Wolken), 'all'
        cloud_coverage:   AUSWERTUNG  feste synthetische Wolke pro Patch (seed=index), 0..1
        cloud_aug_max:    TRAINING  zufällige Wolken bis zu dieser Bedeckung (mit Wahrscheinlichkeit cloud_aug_prob)
        modality_dropout: TRAINING  Wahrscheinlichkeit, S2 komplett auszublenden (nur bei S2+S1)"""
        self.modalities = modalities
        self.cloud_coverage = cloud_coverage          # NEU
        self.cloud_aug_max = cloud_aug_max            # NEU
        self.cloud_aug_prob = cloud_aug_prob          # NEU
        self.modality_dropout = modality_dropout      # NEU
        self.class_to_idx = {name: i for i, name in enumerate(self.CLASSES)}

        self.band_names = []
        if 's2' in modalities:
            self.band_names.extend(self.S2_BANDS)
        if 's1' in modalities:
            self.band_names.extend(self.S1_BANDS)

        self.normalize = normalize
        if normalize:
            # Normalization File with Std and Mean values
            normalization_json_path = self.NORM_STATS_PATH
            with open(normalization_json_path, 'r', encoding='utf-8') as file:
                norm_json = json.load(file)

            # Passen die Normalisierungswerte zu den verwendeten Kacheln? Sonst: compute_norm_stats neu laufen lassen
            stats_tiles = set(norm_json['source']['tiles'])
            if stats_tiles != set(self.TILE):
                warnings.warn(f'norm_stats.json wurde mit anderen Kacheln berechnet als TILE '
                              f'({len(stats_tiles)} statt {len(self.TILE)}). '
                              f'Neu berechnen: python -m scripts.compute_norm_stats')

            band_stats = norm_json['bands']
            self.mean = torch.tensor([band_stats[b]['mean'] for b in self.band_names], dtype=torch.float32)
            self.std = torch.tensor([band_stats[b]['std'] for b in self.band_names], dtype=torch.float32)

        # Metadaten laden, filtern, self.df speichern
        clean = pd.read_parquet(os.path.join(self.META_DIR, 'metadata.parquet'))
        cloudy = pd.read_parquet(os.path.join(self.META_DIR, 'metadata_for_patches_with_snow_cloud_or_shadow.parquet'))

        ######## Beide Parquet-Dateien laden und zusammenfügen, wie in explore_data.py
        df_all = pd.concat([clean, cloudy], ignore_index=True)

        # NEU: Wolken-/Schnee-Filter
        for c in ['contains_cloud_or_shadow', 'contains_seasonal_snow']:
            df_all[c] = df_all[c].fillna(False).astype(bool)
        if subset == 'clean':        # Training/Validierung: ohne Wolken und Schnee
            df_all = df_all[~(df_all['contains_cloud_or_shadow'] | df_all['contains_seasonal_snow'])]
        elif subset == 'cloudy':     # echte Wolken als eigenes Testset (ohne Schnee)
            df_all = df_all[df_all['contains_cloud_or_shadow'] & ~df_all['contains_seasonal_snow']]
        # subset == 'all': keine Filterung

        if len(self.TILE) > 0:
            df_tile = df_all[df_all['patch_id'].str.startswith(self.TILE)]
            self.data_metadata = df_tile[df_tile['split']==split].reset_index(drop=True)
        else:
            self.data_metadata = df_all[df_all['split']==split].reset_index(drop=True)

        # Labels ---> X, Y Labels werden von __getitem__ geladen
        self.n_samples = self.data_metadata.shape[0]

    def __getitem__(self, index):
        # .tif-Dateien eines Patches einlesen (alle)
        row = self.data_metadata.iloc[index]
        s2, s1 = row['patch_id'], row['s1_name']

        ##### Sentinel 1 & Sentinel 2 Channels
        channels = []
        if 's2' in self.modalities:
            bands = []
            for s2band in self.S2_BANDS:
                temp = torch.from_numpy(self.read_band(self.S2_DIR, s2, s2band).astype(np.float32))
                ## Bänder die als 60x60 Bild kommen
                if temp.shape != (120, 120):
                    temp = torch.nn.functional.interpolate(temp[None, None], size=(120, 120), mode='nearest')[0, 0]
                    # [1,1,60,60] -> [1,1,120,120] -> [120,120]
                bands.append(temp)
            channels.append(torch.stack(bands))

        if 's1' in self.modalities:
            bands = []
            for s1band in self.S1_BANDS:
                temp = torch.from_numpy(self.read_band(self.S1_DIR, s1, s1band).astype(np.float32))
                bands.append(temp)
            channels.append(torch.stack(bands))

        x = torch.cat(channels, dim=0)

        # NEU: Wolken auf ROHWERTE (S2 = erste 10 Kanäle)
        if 's2' in self.modalities:
            if self.cloud_coverage > 0:                       # Auswertung: für jedes Modell dieselbe Wolke
                x[:10] = add_clouds(x[:10], cloud_mask(self.cloud_coverage, seed=index))
            elif self.cloud_aug_max > 0 and torch.rand(1).item() < self.cloud_aug_prob:
                x[:10] = random_clouds(x[:10], self.cloud_aug_max)     # Training: zufällige Wolke

        if self.normalize:
            x = (x - self.mean[:, None, None]) / self.std[:, None, None]

        # NEU: Modality Dropout NACH der Normalisierung: 0 = Mittelwert = "keine Information"
        if (self.modality_dropout > 0 and 's2' in self.modalities and 's1' in self.modalities
                and torch.rand(1).item() < self.modality_dropout):
            x[:10] = 0

        ##### Labels
        y = torch.zeros(len(self.CLASSES), dtype=torch.float32)
        for name in row['labels']:
            y[self.class_to_idx[name]] = 1.0

        return x, y

    def __len__(self):
        # len(Dataset) -- Anzahl Patches in der Liste
        return self.n_samples


    def read_band(self, base_dir, patch_name, band):
        """Liest ein einzelnes Band (eine .tif-Datei) als 2D-NumPy-Array."""
        path = os.path.join(base_dir, self.patch_folder(patch_name), patch_name, f'{patch_name}_{band}.tif')
        with rasterio.open(path) as f:
            return f.read(1)

    def patch_folder(self, name):
        """Name des Aufnahme-Ordners, in dem der Patch liegt.
        S2: 'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57' -> 'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP'  (letzte 2 Teile weg)
        S1: 'S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57'      -> 'S1B_IW_GRDH_1SDV_20170612T165809'            (letzte 3 Teile weg)
        """
        n_cut = 3 if name.startswith('S1') else 2
        return name.rsplit('_', n_cut)[0]



if __name__ == "__main__":
    # Tests starten vom Projektordner aus:  python -m src.dataset
    import time

    # ---------------------------------------------------------------
    # Test 1: Anzahl Patches pro Split  (erwartet für die 3 Kacheln: 7038 / 3848 / 4329; nur T33UUP: 1440 / 841 / 1024)
    # ---------------------------------------------------------------
    print('--- Test 1: Splits ---')
    for split in ['train', 'validation', 'test']:
        print(f'{split:10s}: {len(BigEarthNetDataset(split=split))}')

    # ---------------------------------------------------------------
    # Test 2: Shapes je Modalität  (erwartet: 12 / 10 / 2 Kanäle)
    # ---------------------------------------------------------------
    print('\n--- Test 2: Modalitäten ---')
    for mods in [('s2', 's1'), ('s2',), ('s1',)]:
        x, y = BigEarthNetDataset(modalities=mods)[0]
        print(f'{str(mods):14s} x: {tuple(x.shape)} {x.dtype}   y: {tuple(y.shape)} {y.dtype}')

    # ---------------------------------------------------------------
    # Test 3: Multi-Hot-Labels  (Einsen müssen zu den Klassennamen passen)
    # ---------------------------------------------------------------
    print('\n--- Test 3: Labels ---')
    dataset = BigEarthNetDataset(normalize=False)   # Rohwerte, damit die Wertebereiche unten stimmen
    x, y = dataset[0]
    row = dataset.data_metadata.iloc[0]
    print('Metadaten :', list(row['labels']))
    print('Multi-Hot :', y.int().tolist())
    print('zurück    :', [dataset.CLASSES[i] for i in torch.where(y == 1)[0].tolist()])
    print('Anzahl ok :', int(y.sum()) == len(row['labels']))

    # Wertebereiche: S2 sind Reflexionswerte (0 .. ~10000), S1 sind dB-Werte (negativ)
    print(f'S2 min/max: {x[:10].min():.1f} / {x[:10].max():.1f}')
    print(f'S1 min/max: {x[10:].min():.1f} / {x[10:].max():.1f}')

    # ---------------------------------------------------------------
    # Test 4: DataLoader, eine Epoche mit Zeitmessung
    # (num_workers > 0 funktioniert unter Windows nur dank des __main__-Blocks)
    # ---------------------------------------------------------------
    print('\n--- Test 4: DataLoader ---')
    batch_size = 32
    for n_workers in [0, 4]:
        dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, num_workers=n_workers)
        n_iterations = math.ceil(len(dataset) / batch_size)

        start = time.time()
        for i, (inputs, labels) in enumerate(dataloader):
            if i == 0:
                print(f'num_workers={n_workers}: inputs {tuple(inputs.shape)}, labels {tuple(labels.shape)}')
        duration = time.time() - start
        print(f'num_workers={n_workers}: {n_iterations} Batches in {duration:.1f} s')

    # ---------------------------------------------------------------
    # Test 5: Normalisierung
    # ---------------------------------------------------------------
    print('\n--- Test 5: Normalisierung ---')

    # 5a) Bandliste und mean/std passen zu den Modalitäten
    for mods in [('s2', 's1'), ('s2',), ('s1',)]:
        ds = BigEarthNetDataset(modalities=mods)
        print(f'{str(mods):14s} {len(ds.band_names):2d} Bänder, mean {tuple(ds.mean.shape)}, std {tuple(ds.std.shape)}')
    print('S1 mean:', ds.mean.tolist(), '(muss den VV/VH-Werten in data/norm_stats.json entsprechen)')

    # 5b) Ein Patch roh vs. normalisiert
    x_raw, _ = BigEarthNetDataset(normalize=False)[0]
    dataset_norm = BigEarthNetDataset(normalize=True)
    x_norm, _ = dataset_norm[0]
    print(f'\n{"Band":5s} {"roh":>9s} {"normalisiert":>13s}')
    for name, r, n in zip(dataset_norm.band_names, x_raw.mean(dim=(1, 2)).tolist(), x_norm.mean(dim=(1, 2)).tolist()):
        print(f'{name:5s} {r:9.1f} {n:13.2f}')

    # 5c) Rückrechnung: x_norm * std + mean muss wieder die Rohwerte ergeben
    x_back = x_norm * dataset_norm.std[:, None, None] + dataset_norm.mean[:, None, None]
    print('Rückrechnung ok:', torch.allclose(x_back, x_raw, atol=1e-2))

    # 5d) Über den ganzen Train-Split: mean ≈ 0 und std ≈ 1 pro Kanal
    #     (gleiche Summen-Methode wie in normalization_std_mean.py)
    loader = DataLoader(dataset_norm, batch_size=64, num_workers=4)
    s = torch.zeros(len(dataset_norm.band_names), dtype=torch.float64)
    sq = torch.zeros_like(s)
    n = 0
    for inputs, _ in loader:
        inputs = inputs.double()
        s += inputs.sum(dim=(0, 2, 3))
        sq += (inputs ** 2).sum(dim=(0, 2, 3))
        n += inputs.shape[0] * inputs.shape[2] * inputs.shape[3]
    mean = s / n
    std = torch.sqrt(sq / n - mean ** 2)
    print(f'\nTrain-Split normalisiert:  mean {mean.min():+.4f} .. {mean.max():+.4f}   std {std.min():.4f} .. {std.max():.4f}')