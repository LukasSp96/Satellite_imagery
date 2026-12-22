# Satellite Imagery
#
# Auswertung von Trainingsläufen aus outputs/runs/<experiment>/<run_name>/ (config.json + history.csv).
# Plots landen in outputs/figures/<experiment>/ (bei mehreren Experimenten: <exp1>+<exp2>/).
#
#   results = RunResults('EF_T3_E15')                   # ein Experiment einlesen
#   results = RunResults(['EF_T3_E15', 'EF_T3_E15_aug'])  # mehrere vergleichen (Gruppen = Experiment + Modalität)
#   results.summary_table()                             # Mittelwert ± Std je Modalität
#   results.plot_learning_curves('mAP_micro')           # Metrik über Epochen
#   results.plot_comparison('mAP_micro')                # bester Val-Wert je Gruppe, mit Einzel-Seeds
#   results.filter(lr=1e-4).plot_hparam('batch_size')   # Metrik über einem Hyperparameter
#   results.plot_data_scaling()                         # Metrik über Anzahl Trainingspatches (mehr Kacheln)
#
# Aufruf vom Projektordner aus:
#   python -m src.plotting                         -> jedes Experiment einzeln auswerten (Tabelle + Standard-Plots)
#   python -m src.plotting EF_T3_E15 EF_T3_E15_aug -> diese Experimente gemeinsam in einer Auswertung

import os
import sys
import json

import pandas as pd
import matplotlib.pyplot as plt

from src.paths import RUNS_DIR, OUTPUT_DIR

FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

#########################################################################
###   Farben und Stil                                                 ###
#########################################################################

# Feste Farbreihenfolge (farbenblind-geprüft). Farben hängen an der GRUPPE, nicht an der Position:
# S2+S1 ist immer blau, egal ob gerade 1 oder 3 Gruppen geplottet werden.
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
FIXED_COLORS = {'S2+S1': PALETTE[0], 'S2': PALETTE[1], 'S1': PALETTE[2]}

TEXT = '#191919'        # Haupttext
TEXT_2 = '#666666'      # Achsen, Legende, Untertitel
GRID = '#e5e5e5'

plt.rcParams.update({
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': TEXT_2, 'axes.labelcolor': TEXT_2, 'axes.titlecolor': TEXT,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 9,
    'xtick.color': TEXT_2, 'ytick.color': TEXT_2, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'legend.fontsize': 8, 'legend.labelcolor': TEXT_2,
    'figure.dpi': 110, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})

METRIC_LABELS = {
    'mAP_micro': 'mAP (micro)', 'mAP_macro': 'mAP (macro)',
    'F1_micro': 'F1 (micro)', 'F1_macro': 'F1 (macro)', 'loss': 'Loss',
}


def modality_label(modalities):
    """['s2', 's1'] -> 'S2+S1'"""
    return '+'.join(m.upper() for m in modalities)

def group_label(config):
    """Gruppe = Modalität, bei Dual-Encoder plus Fusionsart: 'S2+S1', 'S2+S1 (gated)'"""
    label = modality_label(config['modalities'])
    fusion = config.get('fusion', 'early')
    return label if fusion == 'early' else f'{label} ({fusion})'

def sort_groups(groups):
    """Bekannte Modalitäten in fester Reihenfolge (S2+S1, S2, S1), alles andere sortiert dahinter."""
    order = list(FIXED_COLORS)
    return sorted(groups, key=lambda g: (order.index(g) if g in order else len(order), str(g)))


def set_titles(ax, title, subtitle):
    """Titel links oben, Untertitel klein darunter (ohne Überlappung)."""
    ax.set_title(title, loc='left', pad=22)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=8, color=TEXT_2, va='bottom')


#########################################################################
###   Läufe einlesen                                                  ###
#########################################################################

class RunResults:
    """Alle Läufe als zwei pandas-DataFrames:
        self.history : eine Zeile pro Lauf, Epoche und Phase (+ alle Config-Spalten)  -> Lernkurven
        self.runs    : eine Zeile pro Lauf, Werte der besten Validation-Epoche        -> Vergleiche
    """

    def __init__(self, experiments, history=None, figures_dir=None):
        """experiments: Name eines Experiment-Ordners in outputs/runs/ oder Liste von Namen."""
        if isinstance(experiments, str):
            experiments = [experiments]
        self.experiments = list(experiments)
        if history is None:
            history = self._load(self.experiments)
        self.history = history
        self.runs = self._best_epochs(history)
        self.figures_dir = figures_dir or os.path.join(FIGURES_DIR, '+'.join(self.experiments))

    @staticmethod
    def _load(experiments):
        frames = []
        for experiment in experiments:
            exp_dir = os.path.join(RUNS_DIR, experiment)
            if not os.path.isdir(exp_dir):
                raise FileNotFoundError(f'Experiment-Ordner fehlt: {exp_dir}  (vorhanden: {list_experiments()})')
            for run_name in sorted(os.listdir(exp_dir)):
                if not os.path.isdir(os.path.join(exp_dir, run_name)):
                    continue                        # z. B. log_<zeitstempel>.txt von main.py
                config_path = os.path.join(exp_dir, run_name, 'config.json')
                history_path = os.path.join(exp_dir, run_name, 'history.csv')
                if not os.path.exists(history_path):
                    # z. B. abgebrochener Lauf: config.json da, history.csv fehlt
                    print(f'Übersprungen (keine history.csv): {experiment}/{run_name}')
                    continue

                with open(config_path, encoding='utf-8') as f:
                    config = json.load(f)
                df = pd.read_csv(history_path)

                # Config-Werte als zusätzliche Spalten an jede Zeile hängen (Long-Format)
                # Listen werden zu Text, damit man danach gruppieren kann
                for key, value in config.items():
                    df[key] = ','.join(map(str, value)) if isinstance(value, list) else value
                df['experiment'] = experiment       # maßgeblich ist der Ordner (ältere Läufe haben den Eintrag nicht)
                df['group'] = group_label(config)
                frames.append(df)

        if not frames:
            raise FileNotFoundError(f'Keine Läufe mit history.csv in {experiments}')
        history = pd.concat(frames, ignore_index=True)
        # Mehrere Experimente: Gruppe = Experiment + Modalität, damit nichts unbemerkt gemischt wird
        if len(experiments) > 1:
            history['group'] = history['experiment'] + ' · ' + history['group']
        return history

    @staticmethod
    def _best_epochs(history):
        """Pro Lauf die Validation-Zeile mit dem besten Wert der Auswahlmetrik (wie beim Speichern von model.pth)."""
        val = history[history['phase'] == 'validation']
        best_rows = []
        for _, run_val in val.groupby('run_name'):
            metric = run_val['selection_metric'].iloc[0]
            best_rows.append(run_val.loc[run_val[metric].idxmax()])
        return pd.DataFrame(best_rows).reset_index(drop=True)

    def filter(self, **conditions):
        """Teilmenge der Läufe, z. B. results.filter(lr=0.0001, modalities='s2,s1')"""
        mask = pd.Series(True, index=self.history.index)
        for key, value in conditions.items():
            mask &= self.history[key] == value
        return self._subset(mask)

    def only_runs(self, run_names):
        """Nur bestimmte Läufe (Ordnernamen), z. B. die gerade in main.py trainierten."""
        return self._subset(self.history['run_name'].isin(run_names))

    def _subset(self, mask):
        """Teilmenge mit denselben Experimenten und demselben Figures-Ordner."""
        return RunResults(self.experiments, history=self.history[mask].copy(), figures_dir=self.figures_dir)

    #########################################################################
    ###   Tabelle                                                         ###
    #########################################################################

    def summary_table(self, metric='mAP_micro', group_by='group'):
        """Mittelwert, Std und Anzahl Läufe (Seeds) der besten Validation-Epoche je Gruppe."""
        table = (self.runs.groupby(group_by)[metric]
                 .agg(['mean', 'std', 'count'])
                 .sort_values('mean', ascending=False))
        table.columns = [f'{metric} mean', f'{metric} std', 'runs']
        return table

    #########################################################################
    ###   Plots                                                           ###
    #########################################################################

    def _colors(self, groups):
        """Feste Farbe pro Gruppe: bekannte Modalitäten fest, sonst Palette in sortierter Reihenfolge."""
        others = sorted(g for g in groups if g not in FIXED_COLORS)
        colors = {g: PALETTE[(len(FIXED_COLORS) + i) % len(PALETTE)] for i, g in enumerate(others)}
        return {**colors, **{g: c for g, c in FIXED_COLORS.items() if g in groups}}

    def plot_learning_curves(self, metric='mAP_micro', group_by='group', save=True):
        """Metrik über den Epochen: Validation durchgezogen, Train gestrichelt, Band = ±1 Std über die Seeds."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        groups = sort_groups(self.history[group_by].unique())
        colors = self._colors(groups)

        for g in groups:
            for phase, style in [('train', '--'), ('validation', '-')]:
                d = self.history[(self.history[group_by] == g) & (self.history['phase'] == phase)]
                stats = d.groupby('epoch')[metric].agg(['mean', 'std']).fillna(0)
                ax.plot(stats.index, stats['mean'], style, color=colors[g], linewidth=2,
                        label=f'{g}' if phase == 'validation' else None)
                ax.fill_between(stats.index, stats['mean'] - stats['std'], stats['mean'] + stats['std'],
                                color=colors[g], alpha=0.12, linewidth=0)

        # Legendeneinträge für die Linienart (grau, damit sie keiner Gruppe zugeordnet werden)
        ax.plot([], [], '-', color=TEXT_2, linewidth=2, label='Validation')
        ax.plot([], [], '--', color=TEXT_2, linewidth=2, label='Train')

        n_runs = self.history['run_name'].nunique()
        set_titles(ax, f'Lernkurven: {METRIC_LABELS.get(metric, metric)}',
                   f'Mittelwert ± 1 Std über Seeds · {n_runs} Läufe')
        ax.set_xlabel('Epoche')
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.set_xticks(sorted(self.history['epoch'].unique()))
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))      # rechts neben dem Plot, verdeckt keine Linien
        return self._finish(fig, f'learning_curves_{metric}', save)

    def plot_comparison(self, metric='mAP_micro', group_by='group', save=True):
        """Bester Validation-Wert je Gruppe: Punkt = Mittelwert, Strich = ±1 Std, kleine Punkte = einzelne Seeds.
        Punktdiagramm statt Balken: die Unterschiede sind klein, und Balken müssten bei 0 beginnen."""
        fig, ax = plt.subplots(figsize=(6, 3.8))
        table = self.summary_table(metric, group_by)
        groups = list(table.index)                  # sortiert nach Mittelwert, bester zuerst
        colors = self._colors(groups)

        for x, g in enumerate(groups):
            values = self.runs[self.runs[group_by] == g][metric]
            mean, std = values.mean(), values.std() if len(values) > 1 else 0
            # Einzel-Seeds leicht links versetzt, damit der Fehlerbalken sie nicht verdeckt
            ax.scatter([x - 0.12] * len(values), values, s=22, color=colors[g], alpha=0.5, linewidths=0, zorder=2)
            ax.errorbar(x, mean, yerr=std, fmt='o', color=colors[g], markersize=9, capsize=5,
                        elinewidth=2, capthick=2, markeredgecolor='white', markeredgewidth=1.5, zorder=3)
            ax.annotate(f'{mean:.3f}', (x, mean), xytext=(14, 0), textcoords='offset points',
                        va='center', fontsize=9, color=TEXT)

        ax.set_xticks(range(len(groups)), [str(g) for g in groups])
        ax.set_xlim(-0.5, len(groups) - 0.3)
        ax.grid(axis='x', visible=False)
        set_titles(ax, f'Vergleich: beste Validation-{METRIC_LABELS.get(metric, metric)}',
                   'großer Punkt = Mittelwert ± 1 Std, kleine Punkte = einzelne Seeds')
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        return self._finish(fig, f'comparison_{metric}', save)

    def plot_hparam(self, param, metric='mAP_micro', group_by='group', log_x=None, save=True):
        """Metrik (beste Val-Epoche) über einem Hyperparameter, z. B. 'lr' oder 'n_train'. Eine Linie pro Gruppe."""
        fig, ax = plt.subplots(figsize=(6.5, 4))
        groups = sort_groups(self.runs[group_by].unique())
        colors = self._colors(groups)
        if log_x is None:
            log_x = param == 'lr'

        for g in groups:
            stats = self.runs[self.runs[group_by] == g].groupby(param)[metric].agg(['mean', 'std']).fillna(0)
            ax.errorbar(stats.index, stats['mean'], yerr=stats['std'], fmt='-o', color=colors[g],
                        linewidth=2, markersize=6, capsize=4, label=g)

        if log_x:
            ax.set_xscale('log')
        set_titles(ax, f'{METRIC_LABELS.get(metric, metric)} über {param}',
                   'beste Validation-Epoche, Mittelwert ± 1 Std über Seeds')
        ax.set_xlabel(param)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
        return self._finish(fig, f'hparam_{param}_{metric}', save)

    def plot_data_scaling(self, metric='mAP_micro', group_by='group', save=True):
        """Metrik über der Anzahl Trainingspatches -> Effekt weiterer Kacheln."""
        return self.plot_hparam('n_train', metric, group_by, log_x=False, save=save)

    def _finish(self, fig, name, save):
        fig.tight_layout()
        if save:
            os.makedirs(self.figures_dir, exist_ok=True)
            path = os.path.join(self.figures_dir, f'{name}.png')
            fig.savefig(path)
            print(f'Gespeichert: {path}')
        return fig


def list_experiments():
    """Alle Experiment-Ordner in outputs/runs/."""
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted(d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d)))


def report(results):
    """Standard-Auswertung: Tabellen + Lernkurven + Vergleich."""
    print(f"=== {' + '.join(results.experiments)}: {results.history['run_name'].nunique()} Läufe ===\n")
    print(results.summary_table('mAP_micro').round(4).to_string(), '\n')
    print(results.summary_table('mAP_macro').round(4).to_string(), '\n')
    results.plot_learning_curves('mAP_micro')
    results.plot_learning_curves('loss')
    results.plot_comparison('mAP_micro')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        report(RunResults(sys.argv[1:]))            # angegebene Experimente gemeinsam
    else:
        for experiment in list_experiments():       # jedes Experiment einzeln
            report(RunResults(experiment))
    plt.show()
