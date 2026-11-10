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
