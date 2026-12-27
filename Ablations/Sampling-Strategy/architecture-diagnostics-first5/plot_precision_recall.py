"""Plot class-specific validation precision-recall curves from the saved sweep."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
SOURCE = RESULTS / 'threshold_analysis.csv'
OUTPUT = RESULTS / 'precision_recall_curves.png'


def main():
    with SOURCE.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    for row in rows:
        key = (row['run'], int(row['seed']))
        groups.setdefault(key, []).append(row)
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), dpi=160)
    class_settings = [
        (axes[0], 'forest', 'Forest', (0.35, 0.82), (0.35, 0.76)),
        (axes[1], 'non_forest', 'Non-forest', (0.70, 0.96), (0.78, 0.96)),
    ]
    standard_handles = []
    for index, ((run, seed), curve) in enumerate(groups.items()):
        curve.sort(key=lambda r: float(r['threshold']))
        color = colors[index % len(colors)]
        threshold_best_f1 = max(curve, key=lambda r: float(r['f1_forest']))['threshold']
        run_label = f'{run} s{seed}'
        for ax, class_key, class_label, xlim, ylim in class_settings:
            p_key = f'precision_{class_key}'
            r_key = f'recall_{class_key}'
            xs = [float(row[r_key]) for row in curve]
            ys = [float(row[p_key]) for row in curve]
            threshold_text = f"t*={float(threshold_best_f1):.2f}" if class_key == 'forest' else ''
            ax.plot(xs, ys, color=color, linewidth=2.1,
                    label=f'{run_label} {threshold_text}'.rstrip(), zorder=2)
            ax.scatter(xs, ys, color=color, s=22, alpha=.7, edgecolors='white', linewidths=.35, zorder=3)
            # The same 0.50 threshold as the default argmax decision.
            standard = next(r for r in curve if abs(float(r['threshold']) - .5) < 1e-8)
            ax.scatter(float(standard[r_key]), float(standard[p_key]), marker='o', s=90,
                       facecolors='white', edgecolors=color, linewidths=2.0, zorder=5)
            # Best class-specific F1 point on this threshold sweep.
            best_key = f'f1_{class_key}'
            best = max(curve, key=lambda r: float(r[best_key]))
            ax.scatter(float(best[r_key]), float(best[p_key]), marker='*', s=190,
                       facecolors=color, edgecolors='black', linewidths=.65, zorder=6)
        standard_handles.append(Line2D([0], [0], color=color, lw=2, label=run_label))

    for ax, class_key, class_label, xlim, ylim in class_settings:
        ax.set_title(f'{class_label} class', fontsize=14, weight='bold')
        ax.set_xlabel(f'{class_label} recall', fontsize=11)
        ax.set_ylabel(f'{class_label} precision', fontsize=11)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, alpha=.22)
        ax.set_axisbelow(True)
        # A light iso-F1 guide helps read the forest operating points.
        if class_key == 'forest':
            import numpy as np
            recall = np.linspace(xlim[0], xlim[1], 300)
            for score in (.45, .50, .55, .60):
                precision = score * recall / (2 * recall - score)
                valid = (precision >= ylim[0]) & (precision <= ylim[1])
                ax.plot(recall[valid], precision[valid], color='#777777', lw=.8,
                        ls=':', alpha=.45, zorder=1)
                if valid.any():
                    pos = int(np.flatnonzero(valid)[-1])
                    ax.text(recall[pos], precision[pos], f' F1 {score:.2f}', color='#666666', fontsize=7)

    fig.suptitle('Validation precision–recall curves across forest thresholds', fontsize=16, weight='bold', y=.99)
    fig.text(.5, .925,
             'Each curve sweeps forest probability threshold 0.05–0.95. ○ = threshold 0.50; ★ = best class F1 on this validation sweep. '
             'Forest legend includes its best-F1 threshold (t*).',
             ha='center', fontsize=9.5)
    fig.legend(handles=standard_handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5, .015), fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .89), w_pad=2.3)
    fig.savefig(OUTPUT, bbox_inches='tight')
    print(OUTPUT)


if __name__ == '__main__':
    main()
