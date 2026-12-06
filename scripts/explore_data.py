# Satellite Imagery
# Daten ansehen: ein Patch (S2 + S1) und die Label-Verteilung der entpackten Kacheln

import os
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import sys

from src.paths import DATA_DIR
from src.dataset import BigEarthNetDataset

# Aufruf vom Projektordner aus:  python -m scripts.explore_data
S2_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2')
S1_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S1')
META_DIR = os.path.join(DATA_DIR, 'BigEarthNet-S2-Metadata')

TILE = BigEarthNetDataset.TILE      # dieselben Kacheln wie im Dataset (Tupel)


def load_metadata():
    """Beide Parquet-Dateien zusammen (df_all) und nur die Patches der verwendeten Kacheln (df_tiles)."""
    clean = pd.read_parquet(os.path.join(META_DIR, 'metadata.parquet'))
    cloudy = pd.read_parquet(os.path.join(META_DIR, 'metadata_for_patches_with_snow_cloud_or_shadow.parquet'))
    df_all = pd.concat([clean, cloudy], ignore_index=True)
    df_tiles = df_all[df_all['patch_id'].str.startswith(TILE)].reset_index(drop=True)
    return df_all, df_tiles


def patch_folder(name):
    """Name des Aufnahme-Ordners, in dem der Patch liegt.
    S2: 'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57' -> 'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP'  (letzte 2 Teile weg)
    S1: 'S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57'      -> 'S1B_IW_GRDH_1SDV_20170612T165809'            (letzte 3 Teile weg)
    """
    n_cut = 3 if name.startswith('S1') else 2
    return name.rsplit('_', n_cut)[0]


def read_band(base_dir, patch_name, band):
    """Liest ein einzelnes Band (eine .tif-Datei) als 2D-NumPy-Array."""
    path = os.path.join(base_dir, patch_folder(patch_name), patch_name, f'{patch_name}_{band}.tif')
    with rasterio.open(path) as f:
        return f.read(1)


def to_display(img, low=2, high=98):
    """Streckt Werte für die Anzeige auf 0..1 (Ausreißer werden abgeschnitten)."""
    lo, hi = np.percentile(img, [low, high])
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)


def show_patch(row):
    s2, s1 = row['patch_id'], row['s1_name']

    # Echtfarben (Rot, Grün, Blau) und Falschfarben (Nahinfrarot, Rot, Grün)
    rgb = np.stack([read_band(S2_DIR, s2, b) for b in ['B04', 'B03', 'B02']], axis=-1).astype(np.float32)
    nir = np.stack([read_band(S2_DIR, s2, b) for b in ['B08', 'B04', 'B03']], axis=-1).astype(np.float32)
    vv = read_band(S1_DIR, s1, 'VV')
    vh = read_band(S1_DIR, s1, 'VH')

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    axes[0].imshow(to_display(rgb))
    axes[0].set_title('S2 Echtfarben (B04/B03/B02)')
    axes[1].imshow(to_display(nir))
    axes[1].set_title('S2 Falschfarben (B08/B04/B03)\nVegetation = rot')
    axes[2].imshow(to_display(vv), cmap='gray')
    axes[2].set_title('S1 VV (Radar)')
    axes[3].imshow(to_display(vh), cmap='gray')
    axes[3].set_title('S1 VH (Radar)')
    for ax in axes:
        ax.axis('off')

    info = f"{s2}\nsplit: {row['split']}   Wolke/Schatten: {row['contains_cloud_or_shadow']}   Schnee: {row['contains_seasonal_snow']}"
    labels = ', '.join(row['labels'])
    fig.suptitle(f'{info}\nLabels: {labels}', fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.82])   # oben Platz für die Überschrift lassen


def show_band_sizes(patch_name):
    """Gibt Größe, Datentyp und Wertebereich aller 12 S2-Bänder aus."""
    bands = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12']
    print(f'\nBänder von {patch_name}:')
    for b in bands:
        a = read_band(S2_DIR, patch_name, b)
        print(f'  {b}: {str(a.shape):10s} {a.dtype}  min {a.min():5d}  max {a.max():5d}')


def show_label_distribution(df_tile, df_all):
    counts_all = df_all['labels'].explode().value_counts()
    counts_tile = df_tile['labels'].explode().value_counts().reindex(counts_all.index, fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(counts_tile.index[::-1], counts_tile.values[::-1])
    ax.set_xlabel('Anzahl Patches mit diesem Label')
    n_tiles = df_tile['patch_id'].str.rsplit('_', n=2).str[0].nunique()
    ax.set_title(f'Label-Verteilung in {n_tiles} Kachel(n) ({len(df_tile)} Patches)')
    ax.tick_params(axis='y', labelsize=8)
    fig.tight_layout()


if __name__ == '__main__':
    ## df_tile: nur die Patches der Kacheln aus TILE (die wir entpackt haben)
    df_all, df_tile = load_metadata()

    print(df_all.shape)
    print(df_all.keys())
    print(df_all['labels'].explode().unique())

    print(f'Patches in den Kacheln: {len(df_tile)}')
    print(df_tile.groupby('country')['split'].value_counts().unstack().to_string())

    # Ein normaler Patch und einer mit Wolken/Schatten
    ## iloc := Integer Location   ## iloc[i] greift auf die position i zu
    ## df_tile['contains_cloud_or_shadow'] ist eine Boolsche Maske -> nur True Werte werden weiter verarbeitet
    ## ~ Tilde negiert Boolsche Werte
    print(df_tile[~df_tile['contains_cloud_or_shadow']].iloc[0])
    show_patch(df_tile[~df_tile['contains_cloud_or_shadow']].iloc[0])      ## Ohne Wolken
    show_patch(df_tile[df_tile['contains_cloud_or_shadow']].iloc[0])       ## Mit Wolken
    show_band_sizes(df_tile.iloc[0]['patch_id'])
    show_label_distribution(df_tile, df_all)

    plt.show()
