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
│   └── compute_norm_stats.py Mittelwert/Std pro Kanal -> data/norm_stats.json
├── data/                     Metadaten + norm_stats.json im Repo, Bilddaten nicht (siehe unten)
└── outputs/                  nicht im Repo: Trainingsläufe unter outputs/runs/<run_name>/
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
python -m scripts.compute_norm_stats    # Normalisierungswerte neu berechnen (nach Änderung der Kacheln)
python -m src.dataset                   # Tests des Datasets
python -m src.early_fusion              # ein einzelner Trainingslauf mit DEFAULT_CONFIG
python -m src.plotting                  # ALLE bisherigen Läufe auswerten: Tabelle + Plots in outputs/figures/
```

Startet man diese Dateien direkt (`python src/plotting.py` oder „Run Python File"), kommt
`ModuleNotFoundError: No module named 'src'`.

Jeder Trainingslauf speichert in `outputs/runs/<datum>_<modalitäten>_seed<n>/`:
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

Aktuell verwendet: eine Kachel (T33UUP, Österreich, 13.06.2017) mit 3.305 Patches, jeweils S1 und S2.

### Optional: Archive selbst herunterladen und entpacken

Download von <https://bigearth.net/#downloads> (S2: 63,3 GB, S1: 54,4 GB) nach `data/`.
Prüfsummen (MD5) zur Kontrolle:

```powershell
Get-FileHash data\BigEarthNet-S2.tar.zst -Algorithm MD5   # 2245ed2d1a93f6ce637d839bc856396e
Get-FileHash data\BigEarthNet-S1.tar.zst -Algorithm MD5   # a55eaa2cdf6a917e296bd6601ec1e348
```

Eine einzelne S2-Kachel entpacken (Windows-`tar` kann `.zst`):

```powershell
cd data
tar -xf BigEarthNet-S2.tar.zst "BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP/*"
```

Die zugehörigen S1-Patches stehen in der Spalte `s1_name` von `metadata.parquet`.
