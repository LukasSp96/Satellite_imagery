import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math

import pandas as pd
import rasterio
import os
import sys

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

    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    META_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2-Metadata')
    S1_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S1')
    S2_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2')
    TILE = (
        'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP',
    )

    def __init__(self, split='train', modalities=('s2', 's1')):
        self.modalities = modalities
        self.class_to_idx = {name: i for i, name in enumerate(self.CLASSES)}

        # Metadaten laden, filtern, self.df speichern
        clean = pd.read_parquet(os.path.join(self.META_DIR, 'metadata.parquet'))
        cloudy = pd.read_parquet(os.path.join(self.META_DIR, 'metadata_for_patches_with_snow_cloud_or_shadow.parquet'))

        ######## Beide Parquet-Dateien laden und zusammenfügen, wie in explore_data.py
        df_all = pd.concat([clean, cloudy], ignore_index=True)
        if len(self.TILE) > 0:
            df_tile = df_all[df_all['patch_id'].str.startswith(self.TILE)]
            self.data_metadata = df_tile[df_tile['split']==split].reset_index(drop=True)
        else:
            self.data_metadata = df_all[df_all['split']==split].reset_index(drop=True)

        # Labels ---> X, Y Labels werden von __getitem__ geladen
        # self.x = torch.from_numpy(xy[:, 1:])
        # self.y = torch.from_numpy(self.data_metadata[:, ['labels']])       # nur die Labels Spalte als True Label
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
    import time

    # ---------------------------------------------------------------
    # Test 1: Anzahl Patches pro Split  (erwartet für T33UUP: 1440 / 841 / 1024)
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
    dataset = BigEarthNetDataset()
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