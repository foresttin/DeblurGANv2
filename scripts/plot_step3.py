"""Figures for step 3: trajectory-length calibration curve and blur examples with their kernels.

Usage: python scripts/plot_step3.py
Outputs: experiments/step3_data/calibration_curve.png, experiments/step3_data/blur_examples.png
"""
import csv
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DATA = 'experiments/data'
OUT = 'experiments/step3_data'
BLUE, INK, INK2, GRID = '#257de0', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False})


def calibration_curve():
    c = json.load(open(f'{DATA}/calibration/calibration.json'))
    g, p = np.array(c['grid']), np.array(c['traj_mean_psnr'])
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.plot(g, p, color=BLUE, lw=2, marker='o', ms=3.5, zorder=3)
    for lvl, d in c['levels'].items():
        t, m = d['linear_mean_psnr'], d['traj_max_len_px']
        ax.axhline(t, color=INK2, lw=1, ls='--', zorder=2)
        ax.text(g.max(), t + 0.15, f"linear {lvl}: L={d['linear_length_px']}px, {t:.2f} dB",
                ha='right', va='bottom', color=INK2, fontsize=10)
        ax.plot([m], [t], marker='o', ms=9, mfc='white', mec=BLUE, mew=2, zorder=4)
        ax.annotate(f'max_len = {m:.1f}px', (m, t), xytext=(8, -16), textcoords='offset points',
                    color=INK, fontsize=10)
    ax.set_xlabel('Trajectory length max_len (px)')
    ax.set_ylabel('Mean blur PSNR vs sharp (dB)')
    ax.set_title(f"Trajectory blur strength calibration (calib split, n={c['n_images']})",
                 color=INK, fontsize=12, loc='left')
    fig.tight_layout()
    fig.savefig(f'{OUT}/calibration_curve.png')
    plt.close(fig)


def blur_examples(n_images=3):
    meta = list(csv.DictReader(open(f'{DATA}/eval1000/meta.csv')))
    ks = np.load(f'{DATA}/eval1000/kernels.npz')
    files = sorted({r['file'] for r in meta})
    rng = np.random.default_rng(0)
    pick = [files[i] for i in rng.choice(len(files), n_images, replace=False)]
    conds = ['sharp', 'linear_mid', 'traj_mid', 'linear_strong', 'traj_strong']
    # common canvas so that kernel insets keep their true relative scale
    K = max(ks[f'{c}/{int(os.path.splitext(f)[0])}'].shape[0] for f in pick for c in conds[1:])

    def on_canvas(k):
        out = np.zeros((K, K), np.float32)
        o = (K - k.shape[0]) // 2
        out[o:o + k.shape[0], o:o + k.shape[1]] = k
        return out

    fig, axes = plt.subplots(n_images, len(conds), figsize=(3.2 * len(conds), 2.7 * n_images), dpi=130)
    for r, f in enumerate(pick):
        img_id = int(os.path.splitext(f)[0])
        for c, cond in enumerate(conds):
            im = cv2.cvtColor(cv2.imread(f'{DATA}/eval1000/{cond}/{f}'), cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            s = min(h, w, 320)
            y0, x0 = (h - s) // 2, (w - s) // 2
            crop = im[y0:y0 + s, x0:x0 + s].copy()
            title = cond
            if cond != 'sharp':
                k = on_canvas(ks[f'{cond}/{img_id}'].astype(np.float32))
                kk = cv2.resize(k / k.max(), (s // 3, s // 3), interpolation=cv2.INTER_NEAREST)
                kk = (np.stack([kk] * 3, -1) * 255).astype(np.uint8)
                kk[[0, -1], :] = kk[:, [0, -1]] = 255
                crop[-kk.shape[0]:, -kk.shape[1]:] = kk
                row = next(x for x in meta if x['file'] == f and x['condition'] == cond)
                title = f"{cond}  {float(row['psnr_blur']):.1f} dB"
            ax = axes[r, c]
            ax.imshow(crop)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(title, fontsize=10, color=INK)
    fig.suptitle(f'Eval-set examples (center crop; inset = blur kernel on a common {K}x{K}px canvas, enlarged)', color=INK, fontsize=12, x=0.01,
                 ha='left')
    fig.tight_layout()
    fig.savefig(f'{OUT}/blur_examples.png')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    calibration_curve()
    blur_examples()
    print('saved to', OUT)
