"""Loss curves for the fine-tuning runs (step 5).

Reads experiments/train/<run>/train_iter_log.csv and train_epoch_log.csv and writes
  experiments/train/<run>/loss_curves.png   per run
  experiments/train/loss_curves_all.png     runs overlaid (same panels)
Iteration curves are shown as a moving average (window --smooth); raw values stay in the CSVs.

Usage: python scripts/plot_training.py [--runs ft_adv0 ft_adv0.01 ft_adv0.1]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600']  # fixed categorical order (dataviz default palette)
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def smooth(y, w):
    if len(y) < w:
        return np.asarray(y, float)
    k = np.ones(w) / w
    return np.convolve(y, k, mode='valid')


ENDS = {}


def place_end_labels(fig, min_gap_px=15):
    """Direct labels at line ends, nudged vertically so they never overlap."""
    fig.canvas.draw()
    for ax, items in ENDS.items():
        pts = sorted(((ax.transData.transform((x, y)), x, y, t) for x, y, t in items), key=lambda q: q[0][1])
        placed = []
        for (px, py), x, y, t in pts:
            ty = max(py, placed[-1] + min_gap_px) if placed else py
            placed.append(ty)
            ax.annotate(t, (x, y), xytext=(6, (ty - py) * 72 / fig.dpi), textcoords='offset points', color=INK2, fontsize=8,
                        va='center', annotation_clip=False)
    ENDS.clear()


def panels(axes, runs, root, smooth_w, label_ends):
    for idx, run in enumerate(runs):
        color = SERIES[idx % len(SERIES)]
        it = read(os.path.join(root, run, 'train_iter_log.csv'))
        ep = read(os.path.join(root, run, 'train_epoch_log.csv'))
        if not it:
            continue
        steps = np.array([int(r['step']) for r in it])
        n_per_ep = max(1, sum(1 for r in it if r['epoch'] == it[0]['epoch']))
        x_it = lambda y: (steps[len(steps) - len(y):]) / n_per_ep  # noqa: E731  (x in epochs)
        series = [
            ('Train content loss (smoothed)', [float(r['loss_content']) for r in it], True),
            ('Train weighted adv term  λ·L_adv (smoothed)', [float(r['loss_adv_weighted']) for r in it], True),
            ('Discriminator loss (smoothed)', [float(r['loss_D']) for r in it], True),
        ]
        for ax, (title, y, _) in zip(axes[:3], series):
            ys = smooth(y, smooth_w)
            ax.plot(x_it(ys), ys, color=color, lw=2, label=run)
            ax.set_title(title, color=INK, loc='left', fontsize=10)
            if label_ends and len(ys):
                ENDS.setdefault(ax, []).append((x_it(ys)[-1], ys[-1], run))
        if ep:
            e = np.array([int(r['epoch']) + 1 for r in ep])
            for ax, key, title in ((axes[3], 'val_loss_content', 'Validation content loss (per epoch)'),
                                   (axes[4], 'val_psnr', 'Validation PSNR, dB (per epoch, 256 center crop)')):
                y = np.array([float(r[key]) for r in ep])
                ax.plot(e, y, color=color, lw=2, marker='o', ms=4, label=run)
                ax.set_title(title, color=INK, loc='left', fontsize=10)
                if label_ends:
                    ENDS.setdefault(ax, []).append((e[-1], y[-1], run))
            if idx == 0:  # identical schedule in every run: draw it once
                lr = [float(r['lr']) for r in ep]
                axes[5].plot(e, lr, color=INK2, lw=2)
                axes[5].set_title('Learning rate, generator (same schedule in every run)', color=INK, loc='left',
                                  fontsize=10)
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel('epoch')


def figure(runs, root, out, smooth_w, title):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=130)
    axes = axes.ravel()
    panels(axes, runs, root, smooth_w, label_ends=len(runs) > 1)
    if len(runs) > 1:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper right', ncol=len(runs), frameon=False, labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    place_end_labels(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))  # second pass: make room for the end labels
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='experiments/train')
    ap.add_argument('--runs', nargs='+', default=['ft_adv0', 'ft_adv0.01', 'ft_adv0.1'])
    ap.add_argument('--smooth', type=int, default=50)
    a = ap.parse_args()
    runs = [r for r in a.runs if read(os.path.join(a.root, r, 'train_iter_log.csv'))]
    for r in runs:
        figure([r], a.root, os.path.join(a.root, r, 'loss_curves.png'), a.smooth,
               f'{r}: fine-tuning curves (iteration curves: moving average over {a.smooth} iterations)')
    if runs:
        figure(runs, a.root, os.path.join(a.root, 'loss_curves_all.png'), a.smooth,
               f'Fine-tuning curves, adv weight comparison (moving average over {a.smooth} iterations)')
    print('plotted:', runs)


if __name__ == '__main__':
    main()
