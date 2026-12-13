# Satellite Imagery – Multimodal Deep Learning

Projektseminar: Klassifikation von Satellitenbildern mit optischen Daten (Sentinel-2) und Radardaten (Sentinel-1).
Ziel ist, Regionen, die im optischen Bild von Wolken verdeckt sind, mithilfe von Radar besser zu klassifizieren.

Datensatz: [BigEarthNet v2.0](https://bigearth.net/)

## Einrichtung

Voraussetzung: [Anaconda/Miniconda](https://www.anaconda.com/download) und für GPU-Training eine NVIDIA-Grafikkarte mit aktuellem Treiber.

```powershell
conda create -n pytorch python=3.12
conda activate pytorch
pip install -r requirements.txt
```

Prüfen, ob PyTorch die GPU erkennt (sollte `True` ausgeben):

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Ohne NVIDIA-GPU: in `requirements.txt` die Zeile `--extra-index-url ...` und die Endungen `+cu132` an die passende Variante von
[pytorch.org](https://pytorch.org/get-started/locally/) anpassen.

### VS Code

`Strg+Shift+P` → **Python: Select Interpreter** → Umgebung `pytorch` auswählen.

## Projektstruktur

```
├── main.py                   Einstiegspunkt: Trainingsläufe laut GRID + direkte Auswertung
├── src/                      Code zum Importieren
│   ├── paths.py              zentrale Pfade (PROJECT_ROOT, DATA_DIR, OUTPUT_DIR, RUNS_DIR)
│   ├── dataset.py            BigEarthNetDataset (S1/S2-Kanäle, Multi-Hot-Labels, Normalisierung)
│   ├── early_fusion.py       Modell (ResNet18), Training, run_experiment(config)
│   └── plotting.py           RunResults: Läufe einlesen, Tabellen, Lernkurven, Vergleiche
├── scripts/                  Hilfsskripte (einmalig bzw. bei Bedarf)
│   ├── explore_data.py       Patches und Label-Verteilung anzeigen
│   └── compute_norm_stats.py Mittelwert/Std pro Kanal -> data/norm_stats/<kacheln>_<subset>.json
├── data/                     Metadaten + norm_stats/ im Repo, Bilddaten nicht (siehe unten)
└── outputs/                  nicht im Repo: Läufe unter outputs/runs/<experiment>/<lauf>/, Plots unter outputs/figures/<experiment>/
```

## Ausführen

Regulärer Start ist `main.py` im Projektordner (normal startbar, auch per „Run Python File" in VS Code):

```powershell
python main.py                          # Trainingsläufe laut GRID + Auswertung der neuen Läufe
```

Welche Läufe `main.py` trainiert, steht oben in der Datei im Dictionary `GRID` (alle Kombinationen werden trainiert).

Alle anderen Dateien **vom Projektordner aus als Modul** starten (`-m`, Punkt statt `/`, ohne `.py`),
damit Imports wie `from src.dataset import ...` funktionieren:

```powershell
python -m scripts.explore_data          # Daten ansehen
python -m scripts.compute_norm_stats    # Normalisierungswerte für neue Kacheln/subset berechnen (--subset clean|all|cloudy)
python -m src.dataset                   # Tests des Datasets
python -m src.early_fusion              # ein einzelner Trainingslauf mit DEFAULT_CONFIG
python -m src.plotting                  # jedes Experiment einzeln auswerten: Tabelle + Plots in outputs/figures/<experiment>/
python -m src.plotting EF_T3_E15 EF_T3_E15_aug   # mehrere Experimente gemeinsam vergleichen
```

Startet man diese Dateien direkt (`python src/plotting.py` oder „Run Python File"), kommt
`ModuleNotFoundError: No module named 'src'`.

Läufe sind nach **Experimenten** geordnet (`EXPERIMENT` in `main.py`). Der Experimentname enthält, was gleich bleibt:
`EF`/`LF` (Early/Late Fusion), `T<n>` (Anzahl Kacheln), `E<n>` (Epochen), optional `aug` (Augmentation),
`cld<p>` (Wolken-Training bis p %), `md<p>` (Modality Dropout p %); `lr`/`bs` nur, wenn sie vom Standard abweichen.
Der Laufname enthält, was variiert: Modalitäten, variierte Hyperparameter, Seed und Zeitstempel.

Jeder Trainingslauf speichert in `outputs/runs/<experiment>/<modalitäten>_seed<n>_<zeitstempel>/`, z. B. `outputs/runs/EF_T3_E15/s2_s1_seed0_20261205-153012/`:
`config.json` (alle Einstellungen), `history.csv` (Metriken pro Epoche) und `model.pth` (bestes Modell).

## Daten

Die Bilddaten sind nicht im Repository (zu groß). Im Repo enthalten sind nur die Metadaten und die leere Ordnerstruktur.
Die entpackten Patches in die vorhandenen Ordner legen, sodass die Struktur so aussieht:

```
data/
├── BigEarthNet-S1/
│   └── S1B_IW_GRDH_1SDV_20170612T165809/
│       └── S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57/
│           ├── ..._VH.tif
│           └── ..._VV.tif
├── BigEarthNet-S2/
│   └── S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP/
│       └── S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57/
│           ├── ..._B01.tif
│           ├── ...
│           └── ..._B8A.tif
└── BigEarthNet-S2-Metadata/
    ├── metadata.parquet
    └── metadata_for_patches_with_snow_cloud_or_shadow.parquet
```

Entpackt und standardmäßig verwendet (`TILE` in `src/dataset.py`), jeweils S1 und S2, zusammen 15.215 Patches mit allen 19 Klassen.
Pro Lauf lassen sich die Kacheln über `config['tiles']` wählen, auch als Kurzform, z. B. `'tiles': ('T33UUP',)` im `GRID`
(Kurzformen werden gegen die entpackten Kacheln aufgelöst):

| Kachel | Land | Aufnahme | Patches | train / validation / test |
|---|---|---|---:|---|
| `S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP` | Österreich | 13.06.2017 | 3.305 | 1440 / 841 / 1024 |
| `S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB` | Portugal | 01.12.2017 | 8.011 | 3847 / 2053 / 2111 |
| `S2A_MSIL2A_20180529T115401_N9999_R023_T29UNB` | Irland | 29.05.2018 | 3.899 | 1751 / 954 / 1194 |

Die Tabelle zählt alle Patches. Standardmäßig (`subset='clean'`) lässt das Dataset Patches mit Wolken, Schatten oder Schnee weg,
wie von BigEarthNet empfohlen: dann train / validation / test = 6845 / 3803 / 4322.

**Normalisierungswerte** liegen pro Datenkonstellation (Kacheln + subset) in `data/norm_stats/`, z. B.
`T29SNB-20171201+T29UNB-20180529+T33UUP-20170613_clean.json` (Kachel + Aufnahmedatum). Das Dataset wählt die passende Datei automatisch und bricht mit einer Meldung ab,
wenn sie fehlt. Für eine neue Konstellation einmal berechnen und die Datei committen:
`python -m scripts.compute_norm_stats --subset clean`

### Optional: Archive selbst herunterladen und entpacken

Download von <https://bigearth.net/#downloads> (S2: 63,3 GB, S1: 54,4 GB) nach `data/`.
Prüfsummen (MD5) zur Kontrolle:

```powershell
Get-FileHash data\BigEarthNet-S2.tar.zst -Algorithm MD5   # 2245ed2d1a93f6ce637d839bc856396e
Get-FileHash data\BigEarthNet-S1.tar.zst -Algorithm MD5   # a55eaa2cdf6a917e296bd6601ec1e348
```

S2-Kacheln entpacken (Windows-`tar` kann `.zst`; mehrere Kacheln in einem Durchlauf, ca. 3 min):

```powershell
cd data
tar -xf BigEarthNet-S2.tar.zst "BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP" "BigEarthNet-S2/S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB" "BigEarthNet-S2/S2A_MSIL2A_20180529T115401_N9999_R023_T29UNB"
```

S1: Die zugehörigen Patches stehen in der Spalte `s1_name` der Metadaten. Liste erzeugen und nur diese entpacken
(ca. 10 min):

```powershell
python -c "import pandas as pd; from src.dataset import BigEarthNetDataset as D; m='data/BigEarthNet-S2-Metadata/'; d=pd.concat([pd.read_parquet(m+f) for f in ['metadata.parquet','metadata_for_patches_with_snow_cloud_or_shadow.parquet']]); s=d[d.patch_id.str.startswith(D.TILE)].s1_name; open('s1_list.txt','w',newline='\n').write('\n'.join('BigEarthNet-S1/'+n.rsplit('_',3)[0]+'/'+n for n in s)+'\n')"
cd data
tar -xf BigEarthNet-S1.tar.zst -T ..\s1_list.txt
```
