# Satellite Imagery – Robustheit gegen Wolken
# Aufruf vom Projektordner aus:
#   python -m scripts.evaluate_clouds                                   -> alle Experimente
#   python -m scripts.evaluate_clouds EF_T3_E15 EF_T3_E15_cld100_md30   -> nur diese, gemeinsam geplottet
# Ergebnisse pro Lauf werden in <lauf>/cloud_eval_<split>.csv zwischengespeichert (beim nächsten Aufruf nicht neu gerechnet).
import os
import sys
import json
import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import multilabel_average_precision

from src.dataset import BigEarthNetDataset
from src.models import build_model
from src.early_fusion import DEVICE, NUM_WORKERS
from src.paths import RUNS_DIR
from src.plotting import FIGURES_DIR, PALETTE, modality_label, group_label, list_experiments, set_titles

SPLIT = 'validation'        # während der Entwicklung; 'test' NUR für die finalen Ergebnisse
COVERAGES = [0.0, 0.25, 0.5, 0.75, 1.0]


@torch.no_grad()
def evaluate(model, ds):
    probs, ys, gates = [], [], []
    for x, y in DataLoader(ds, batch_size=64, num_workers=NUM_WORKERS):
        probs.append(torch.sigmoid(model(x.to(DEVICE))).cpu())
        ys.append(y.int())
        if getattr(model, 'last_gate', None) is not None:
            gates.append(model.last_gate[:, 1].cpu())             # Gewicht für Radar
    p, y = torch.cat(probs), torch.cat(ys)
    ap = multilabel_average_precision(p, y, num_labels=19, average=None)
    present = y.sum(0) > 0                                        # macro nur über vorhandene Klassen
    out = {'mAP_micro': multilabel_average_precision(p, y, num_labels=19, average='micro').item(),
           'mAP_macro_present': ap[present].mean().item(),
           'n': len(y)}
    if gates:
        out['radar_weight'] = torch.cat(gates).mean().item()
    return out


def evaluate_run(run_dir):
    cache = os.path.join(run_dir, f'cloud_eval_{SPLIT}.csv')
    if os.path.exists(cache):
        return pd.read_csv(cache)

    cfg = json.load(open(os.path.join(run_dir, 'config.json'), encoding='utf-8'))
    mods = tuple(cfg['modalities'])
    model = build_model(mods, cfg.get('fusion', 'early'), init_conv1=False).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(run_dir, 'model.pth'), map_location=DEVICE))
    model.eval()

    tiles = cfg.get('tiles')            # dieselben Kacheln wie im Training (None = Standard)
    # Normalisierung wie im Training: Läufe ohne 'subset' in der config.json stammen aus der Zeit vor dem
    # Wolkenfilter und wurden auf allen Patches trainiert -> 'all'
    norm_subset = cfg.get('subset', 'all')
    rows = []
    for c in COVERAGES:             # synthetische Wolken auf wolkenfreien Patches
        ds = BigEarthNetDataset(split=SPLIT, modalities=mods, cloud_coverage=c, tiles=tiles,
                                subset='clean', norm_subset=norm_subset)
        rows.append({'kind': 'synthetic', 'coverage': c, **evaluate(model, ds)})
    ds = BigEarthNetDataset(split=SPLIT, modalities=mods, subset='cloudy', tiles=tiles, norm_subset=norm_subset)
    if len(ds) > 0:
        rows.append({'kind': 'real', 'coverage': None, **evaluate(model, ds)})

    df = pd.DataFrame(rows)
    df['seed'], df['modalities'] = cfg['seed'], modality_label(mods)
    df.to_csv(cache, index=False)
    return df


if __name__ == '__main__':
    experiments = sys.argv[1:] or list_experiments()
    frames = []
    for exp in experiments:
        exp_dir = os.path.join(RUNS_DIR, exp)
        for run in sorted(os.listdir(exp_dir)):
            run_dir = os.path.join(exp_dir, run)
            if not os.path.isfile(os.path.join(run_dir, 'model.pth')):
                continue
            cfg = json.load(open(os.path.join(run_dir, 'config.json'), encoding='utf-8'))
            if cfg.get('overfit_test'):
                continue
            df = evaluate_run(run_dir)
            df['modalities'] = group_label(cfg)
            df['experiment'], df['run'] = exp, run
            frames.append(df)
            print(f'fertig: {exp}/{run}')


    df = pd.concat(frames, ignore_index=True)
    df['group'] = df['experiment'] + ' · ' + df['modalities'] if len(experiments) > 1 else df['modalities']
    out_dir = os.path.join(FIGURES_DIR, 'cloud_eval', '+'.join(experiments))
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, f'cloud_eval_{SPLIT}.csv'), index=False)

    synth = df[df['kind'] == 'synthetic']
    groups = sorted(synth['group'].unique())
    colors = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}

    # Tabelle: Mittelwert ± Std pro Gruppe und Bedeckung, plus Mittel über alle Stufen (Robustheits-Kennzahl)
    stats = synth.groupby(['group', 'coverage'])['mAP_micro'].agg(['mean', 'std'])
    table = stats['mean'].unstack().round(4)
    table['Ø alle Stufen'] = table.mean(axis=1).round(4)
    print('\nmAP micro über Bewölkung (Mittel über Seeds):')
    print(table.sort_values('Ø alle Stufen', ascending=False).to_string())

    # Hauptplot
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for g in groups:
        s = stats.loc[g].fillna(0)
        ax.errorbar(s.index * 100, s['mean'], yerr=s['std'], fmt='-o', capsize=4,
                    linewidth=2, label=g, color=colors[g])
    set_titles(ax, 'Robustheit gegen synthetische Wolken', f'{SPLIT} · Mittelwert ± 1 Std über Seeds')
    ax.set_xlabel('Bewölkung des optischen Bildes (%)')
    ax.set_ylabel('mAP (micro)')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.savefig(os.path.join(out_dir, f'cloud_robustness_{SPLIT}.png'))

    # Gated Fusion: wie stark vertraut das Netz dem Radar?
    if 'radar_weight' in synth and synth['radar_weight'].notna().any():
        g_df = synth[synth['radar_weight'].notna()]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for g, d in g_df.groupby('group'):
            s = d.groupby('coverage')['radar_weight'].agg(['mean', 'std']).fillna(0)
            ax.errorbar(s.index * 100, s['mean'], yerr=s['std'], fmt='-o', capsize=4,
                        linewidth=2, label=g, color=colors[g])
        ax.axhline(0.5, color='#999999', linestyle=':', linewidth=1)
        set_titles(ax, 'Gewicht des Radars in der Gated Fusion', '0 = nur S2, 1 = nur S1')
        ax.set_xlabel('Bewölkung des optischen Bildes (%)')
        ax.set_ylabel('Gewicht S1')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
        fig.savefig(os.path.join(out_dir, f'gate_weights_{SPLIT}.png'))

    real = df[df['kind'] == 'real']
    if len(real):
        print('\nEchte Wolkenpatches (n beachten!):')
        print(real.groupby('group')[['mAP_micro', 'mAP_macro_present', 'n']].mean().round(4).to_string())
    print(f'\nGespeichert in {out_dir}')
    plt.show()