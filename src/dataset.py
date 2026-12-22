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

from src.paths import DATA_DIR, norm_stats_path, tile_code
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

    # DATA_DIR kommt aus src/paths.py (lokal oder Kaggle)
    META_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2-Metadata')
    S1_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S1')
    S2_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2')
    # Standard-Kacheln (je ein Aufnahmedatum pro Ort), wenn beim Erzeugen keine tiles angegeben werden.
    # Pro Lauf wählbar über config['tiles'] bzw. BigEarthNetDataset(tiles=...), auch als Kurzform ('T33UUP', ...).
    # Für neue Kombinationen Normalisierungswerte berechnen: python -m scripts.compute_norm_stats --tiles ...
    TILE = (
        'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP',     # Österreich,  3.305 Patches
        'S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB',     # Portugal,    8.011 Patches (Meer, Küste, Strand, Dauerkulturen, Agroforst)
        'S2A_MSIL2A_20180529T115401_N9999_R023_T29UNB',     # Irland,      3.899 Patches
    )

    def __init__(self, split='train', modalities=('s2', 's1'), normalize=True,
                 subset='clean', cloud_coverage=0.0, cloud_aug_max=0.0, cloud_aug_prob=0.5,
                 modality_dropout=0.0, tiles=None, norm_subset=None, augment=False):
        """tiles:            Kacheln, volle Namen oder Kurzform ('T33UUP'); None = TILE (Standard)
        subset:           'clean' (ohne Wolken/Schnee), 'cloudy' (echte Wolken), 'all'
        norm_subset:      mit den Normalisierungswerten welches subsets normalisieren? None = wie subset.
                          Für die Auswertung: immer die Werte aus dem TRAINING des Modells, z. B.
                          subset='cloudy', norm_subset='clean' (echte Wolkenbilder, Normalisierung wie im Training)
        cloud_coverage:   AUSWERTUNG  feste synthetische Wolke pro Patch (seed=index), 0..1
        cloud_aug_max:    TRAINING  zufällige Wolken bis zu dieser Bedeckung (mit Wahrscheinlichkeit cloud_aug_prob)
        modality_dropout: TRAINING  Wahrscheinlichkeit, S2 komplett auszublenden (nur bei S2+S1)"""
        self.modalities = modalities
        self.cloud_coverage = cloud_coverage          # NEU
        self.cloud_aug_max = cloud_aug_max            # NEU
        self.cloud_aug_prob = cloud_aug_prob          # NEU
        self.modality_dropout = modality_dropout      # NEU
        self.augment = augment                        # TRAINING: zufällige Flips und 90°-Rotationen
        self.class_to_idx = {name: i for i, name in enumerate(self.CLASSES)}

        self.band_names = []
        if 's2' in modalities:
            self.band_names.extend(self.S2_BANDS)
        if 's1' in modalities:
            self.band_names.extend(self.S1_BANDS)

        self.tiles = self.resolve_tiles(self.TILE if tiles is None else tiles)

        self.subset = subset
        self.norm_subset = subset if norm_subset is None else norm_subset
        self.normalize = normalize
        if normalize:
            # Normalisierungswerte passend zu Kacheln + subset, z. B. data/norm_stats/T29SNB-...+T33UUP-20170613_clean.json
            norm_sub = self.norm_subset
            self.norm_stats_path = norm_stats_path(self.tiles, norm_sub)
            # Befehl zum Nachberechnen (volle Namen, weil Kurzformen mehrdeutig sein können)
            compute_cmd = f'python -m scripts.compute_norm_stats --subset {norm_sub} --tiles {" ".join(self.tiles)}'
            if not os.path.exists(self.norm_stats_path):
                raise FileNotFoundError(
                    f'Keine Normalisierungswerte für diese Kacheln und subset={norm_sub!r}: {self.norm_stats_path}\n'
                    f'Berechnen und committen: {compute_cmd}')
            with open(self.norm_stats_path, 'r', encoding='utf-8') as file:
                norm_json = json.load(file)

            # Zweite Absicherung: passt der INHALT zum Namen? (z. B. Datei von Hand kopiert/umbenannt)
            source = norm_json['source']
            if set(source['tiles']) != set(self.tiles) or source.get('subset') != norm_sub:
                raise ValueError(f'{self.norm_stats_path} wurde für andere Daten berechnet '
                                 f'(subset={source.get("subset")!r}, {len(source["tiles"])} Kacheln). '
                                 f'Neu berechnen: {compute_cmd}')

            band_stats = norm_json['bands']
            self.mean = torch.tensor([band_stats[b]['mean'] for b in self.band_names], dtype=torch.float32)
            self.std = torch.tensor([band_stats[b]['std'] for b in self.band_names], dtype=torch.float32)

        # Metadaten: beide Parquet-Dateien laden und zusammenfügen, wie in explore_data.py
        clean = pd.read_parquet(os.path.join(self.META_DIR, 'metadata.parquet'))
        cloudy = pd.read_parquet(os.path.join(self.META_DIR, 'metadata_for_patches_with_snow_cloud_or_shadow.parquet'))
        df_all = pd.concat([clean, cloudy], ignore_index=True)

        # NEU: Wolken-/Schnee-Filter
        for c in ['contains_cloud_or_shadow', 'contains_seasonal_snow']:
            df_all[c] = df_all[c].fillna(False).astype(bool)
        if subset == 'clean':        # Training/Validierung: ohne Wolken und Schnee
            df_all = df_all[~(df_all['contains_cloud_or_shadow'] | df_all['contains_seasonal_snow'])]
        elif subset == 'cloudy':     # echte Wolken als eigenes Testset (ohne Schnee)
            df_all = df_all[df_all['contains_cloud_or_shadow'] & ~df_all['contains_seasonal_snow']]
        # subset == 'all': keine Filterung

        # Nur Patches der gewählten Kacheln (patch_id = '<kachel>_<zeile>_<spalte>') und des gewünschten Splits
        df_tile = df_all[df_all['patch_id'].str.startswith(self.tiles)]
        self.data_metadata = df_tile[df_tile['split'] == split].reset_index(drop=True)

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

        # Augmentation: Spiegeln/Drehen ändert die Landbedeckung nicht -> Label bleibt gleich
        if self.augment:
            if torch.rand(1).item() < 0.5:
                x = x.flip(-1)
            if torch.rand(1).item() < 0.5:
                x = x.flip(-2)
            x = torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1)).contiguous()

        ##### Labels
        y = torch.zeros(len(self.CLASSES), dtype=torch.float32)
        for name in row['labels']:
            y[self.class_to_idx[name]] = 1.0

        return x, y

    def __len__(self):
        # len(Dataset) -- Anzahl Patches in der Liste
        return self.n_samples

    def label_counts(self):
        """Anzahl Patches pro Klasse (aus den Metadaten, ohne Bilder zu laden) -> Tensor [19]"""
        counts = torch.zeros(len(self.CLASSES))
        for labels in self.data_metadata['labels']:
            for name in labels:
                counts[self.class_to_idx[name]] += 1
        return counts

    @classmethod
    def resolve_tiles(cls, tiles):
        """Kurzformen in volle Kachelnamen übersetzen, sortiert und ohne Duplikate:
        ('T33UUP', 'S2A_..._T29SNB') -> ('S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB', 'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP')
        Gesucht wird unter den ENTPACKTEN Kacheln (Ordner in BigEarthNet-S2/): In den Metadaten gibt es manche
        Kacheln mit mehreren Aufnahmedaten (T29SNB 3x), entpackt ist pro Ort normalerweise nur eine.
        Fehler, wenn eine Kachel nicht entpackt ist oder die Kurzform trotzdem mehrdeutig ist."""
        if isinstance(tiles, str):
            tiles = (tiles,)            # ein einzelner String wäre sonst ein Tupel aus Buchstaben
        available = sorted(d for d in os.listdir(cls.S2_DIR) if os.path.isdir(os.path.join(cls.S2_DIR, d)))
        resolved = []
        for t in tiles:
            hits = [k for k in available if k == t or tile_code(k) == t]
            if len(hits) != 1:
                raise ValueError(f'Kachel {t!r}: {len(hits)} passende entpackte Kacheln in {cls.S2_DIR} '
                                 f'({hits if hits else "nicht entpackt"}). Vollen Kachelnamen angeben '
                                 f'oder Kachel entpacken (README). Vorhanden: {[tile_code(a) for a in available]}')
            resolved.append(hits[0])
        return tuple(sorted(set(resolved)))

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
    # Test 1: Anzahl Patches pro Split, 3 Kacheln  (erwartet subset='clean': 6845 / 3803 / 4322;
    #         subset='all': 7038 / 3848 / 4329; nur T33UUP, 'all': 1440 / 841 / 1024)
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
    print('S1 mean:', ds.mean.tolist(), f'(muss den VV/VH-Werten in {ds.norm_stats_path} entsprechen)')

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
    #     (gleiche Summen-Methode wie in scripts/compute_norm_stats.py)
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