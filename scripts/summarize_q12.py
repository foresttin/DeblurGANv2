"""Tables and figures for the new questions 1 and 2 (direction change, 2026-12-14).

Every number comes from experiments/eval/results.csv (+ kernel sizes from experiments/q1_data/summary_5level.csv).
Derived values are plain arithmetic on those numbers:
  gap closed (mAP) = (mAP(method, cond) - mAP(none, cond)) / (mAP(none, sharp) - mAP(none, cond))
  For a noisy condition the reference "none, cond" is the noisy blurred image itself.

Outputs (experiments/eval/summary_q12/)
  q1_table.csv    one row per (blur, level, method)
  q2_table.csv    one row per (blur, noise type, noise level, method)
  scatter_corr.csv  correlation of restoration metrics with mAP50-95 over all evaluated (method, condition) rows
  q1_map.png      (1) mAP50-95 vs blur strength, one panel per blur type, one line per method
  q1_gap.png      (2) gap closed vs blur strength
  q2_map.png      (3) mAP50-95 vs noise strength, panels = blur type x noise type, one line per method
  scatter_restoration_vs_map.png  (4) PSNR / SSIM / LPIPS vs mAP50-95 over all conditions
  tables.md       markdown versions of the tables

The trajectory 20 dB level is marked as an EXTREME condition (kernel extent up to 157 px) everywhere.
Usage: python scripts/summarize_q12.py
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

INK, INK2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#f2f2f2'
GRAY = '#8c8c8c'  # no restoration (reference)
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'  # categorical slots 1-4
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})

LEVELS = [28, 26, 24, 22, 20]
BLURS = [('linear', 'Linear motion blur'), ('traj', 'Trajectory (camera-shake) blur')]
EXTREME = {'traj_20db'}
# tag, label, color, linestyle, marker
Q1_METHODS = [('none', 'No restoration', GRAY, '-', 'o'),
              ('v2_mobilenet', 'DeblurGAN-v2 MobileNet', BLUE, '-', 's'),
              ('v2_inception', 'DeblurGAN-v2 Inception', ORANGE, '-', 'D'),
              ('wiener_known', 'Wiener (true kernel given)', AQUA, '--', '^'),
              ('rl_known', 'Richardson-Lucy (true kernel given)', YELLOW, '--', 'v')]
Q2_METHODS = [('none', 'No processing', GRAY, '-', 'o'),
              ('v2_mobilenet', 'DeblurGAN-v2 MobileNet', BLUE, '-', 's'),
              ('median3_v2_mobilenet', 'Median 3x3 -> DeblurGAN-v2 MobileNet', BLUE, '--', 'P'),
              ('v2_inception', 'DeblurGAN-v2 Inception', ORANGE, '-', 'D'),
              ('median3_v2_inception', 'Median 3x3 -> DeblurGAN-v2 Inception', ORANGE, '--', 'X')]
NOISES = [('sp', 'Salt & pepper', 'density (% of pixels)', [0, 1, 3, 5]),
          ('g', 'Gaussian', 'sigma (0-255 scale)', [0, 5, 10, 15])]
METRICS = ['psnr', 'ssim', 'lpips', 'map50_95', 'map50', 'map_small', 'map_medium', 'map_large', 'ar100',
           'precision_c025', 'recall_c025', 'deblur_fwd_ms_mean', 'deblur_e2e_ms_mean']


def load(path):
    return {(r['model_tag'], r['condition']): r for r in csv.DictReader(open(path))}


def v(R, tag, cond, k):
    r = R.get((tag, cond))
    return float(r[k]) if r and r.get(k) not in (None, '') else None


def gap(R, tag, cond):
    m, n, s = v(R, tag, cond, 'map50_95'), v(R, 'none', cond, 'map50_95'), v(R, 'none', 'sharp', 'map50_95')
    if tag == 'none' or None in (m, n, s):
        return None
    return (m - n) / (s - n)


def noise_cond(blur, kind, level):
    return f'{blur}_24db' if level == 0 else f'{blur}_24db+{kind}{level:g}'


def write_csv(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def r4(x, nd=4):
    return '' if x is None else round(x, nd)


# ------------------------------------------------------------------------------------------------ tables
def q1_rows(R, K):
    rows = []
    for blur, _ in BLURS:
        for t in LEVELS:
            cond = f'{blur}_{t}db'
            k = K.get(cond, {})
            for tag, label, *_ in Q1_METHODS:
                if (tag, cond) not in R:
                    continue
                row = dict(condition=cond, blur=blur, target_db=t, extreme='yes' if cond in EXTREME else '',
                           blurred_psnr=r4(v(R, 'none', cond, 'psnr'), 3), kernel_param=k.get('param', ''),
                           kernel_extent_mean_px=k.get('kernel_extent_mean_px', ''),
                           kernel_extent_max_px=k.get('kernel_extent_max_px', ''), method=tag, method_label=label)
                row.update({m: r4(v(R, tag, cond, m)) for m in METRICS})
                row['gap_closed'] = r4(gap(R, tag, cond))
                rows.append(row)
    return rows


def q2_rows(R):
    rows = []
    for blur, _ in BLURS:
        for kind, kname, _, levels in NOISES:
            for lvl in levels:
                cond = noise_cond(blur, kind, lvl)
                for tag, label, *_ in Q2_METHODS:
                    if (tag, cond) not in R:
                        continue
                    row = dict(condition=cond, blur=blur, blur_level='24db', noise=kname, noise_level=lvl,
                               method=tag, method_label=label)
                    row.update({m: r4(v(R, tag, cond, m)) for m in METRICS})
                    row['gap_closed'] = r4(gap(R, tag, cond))
                    rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- figures
def _style(ax, title):
    ax.set_title(title, color=INK, loc='left', fontsize=11)
    ax.grid(True, axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _line(ax, xs, ys, color, ls, marker, label, hollow_idx=()):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pts:
        return
    x, y = zip(*pts)
    thin = marker in ('P', 'X')  # thin glyphs vanish under a white edge: outline them in the series color
    ax.plot(x, y, color=color, ls=ls, lw=2, marker=marker, ms=10 if thin else 8, mfc=color,
            mec=color if thin else 'white', mew=0.8 if thin else 1.5, label=label, zorder=3)
    for xi, yi in pts:  # extreme condition: hollow marker on top
        if xs.index(xi) in hollow_idx:
            ax.plot([xi], [yi], marker=marker, ms=8, mfc='white', mec=color, mew=2, ls='none', zorder=4)


def fig_q1(R, K, out, key, ylabel, fname, title, sharp_line):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150, sharey=True)
    for ax, (blur, bname) in zip(axes, BLURS):
        conds = [f'{blur}_{t}db' for t in LEVELS]
        xs = [v(R, 'none', c, 'psnr') or float(t) for c, t in zip(conds, LEVELS)]
        hollow = [i for i, c in enumerate(conds) if c in EXTREME]
        for i in hollow:
            ax.axvspan(xs[i] + 0.45, xs[i] - 0.45, color=BAND, zorder=0)
            km = K.get(conds[i], {}).get('kernel_extent_max_px', '')
            ax.annotate(f'EXTREME: kernel up to {km} px', (xs[i], 1.0), xycoords=('data', 'axes fraction'),
                        xytext=(0, 3), textcoords='offset points', ha='right', va='bottom', fontsize=8, color=INK2)
        for tag, label, color, ls, marker in Q1_METHODS:
            if key == 'gap_closed' and tag == 'none':
                continue
            ys = [gap(R, tag, c) * 100 if key == 'gap_closed' and gap(R, tag, c) is not None
                  else (None if key == 'gap_closed' else v(R, tag, c, key)) for c in conds]
            _line(ax, xs, ys, color, ls, marker, label, hollow)
        if sharp_line is not None:
            ax.axhline(sharp_line, color=INK2, lw=1, ls=':', zorder=2)
            ax.annotate('sharp images (no blur)', (xs[0], sharp_line), xytext=(0, 4), textcoords='offset points',
                        fontsize=8, color=INK2, ha='left')
        if key == 'gap_closed':
            ax.axhline(0, color=INK2, lw=1, zorder=2)
        ax.set_xticks(xs, [f'{x:.1f}\n({t} dB)' for x, t in zip(xs, LEVELS)])
        ax.invert_xaxis()
        ax.set_xlabel('mean PSNR of the blurred images, dB (target level)  →  stronger blur')
        _style(ax, bname)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=max(1, len(l)), frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha='left')
    fig.text(0.01, 0.905, 'Dashed lines: non-blind baselines that are given the true blur kernel. '
             'Hollow markers: extreme condition.', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def fig_q2(R, out):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), dpi=150, sharey=True)
    for i, (blur, bname) in enumerate(BLURS):
        for j, (kind, kname, xlabel, levels) in enumerate(NOISES):
            ax = axes[i, j]
            for tag, label, color, ls, marker in Q2_METHODS:
                ys = [v(R, tag, noise_cond(blur, kind, lvl), 'map50_95') for lvl in levels]
                _line(ax, levels, ys, color, ls, marker, label)
            s = v(R, 'none', 'sharp', 'map50_95')
            if s is not None:
                ax.axhline(s, color=INK2, lw=1, ls=':', zorder=2)
                ax.annotate('sharp images', (levels[-1], s), xytext=(0, 4), textcoords='offset points', fontsize=8,
                            color=INK2, ha='right')
            ax.set_xticks(levels)
            ax.set_xlabel(f'{kname} noise {xlabel}')
            _style(ax, f'{bname.split(" (")[0]} 24 dB + {kname.lower()} noise')
        axes[i, 0].set_ylabel('mAP50-95')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=max(1, min(3, len(l))), frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle('Question 2: detection under blur (24 dB level) + sensor noise, by processing method',
                 color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(os.path.join(out, 'q2_map.png'))
    plt.close(fig)


def fig_scatter(R, out):
    """(4) one point per evaluated (method, condition) of the new questions."""
    labels = {t: (lab, c, m) for t, lab, c, ls, m in Q1_METHODS + Q2_METHODS}
    pts = []
    for (tag, cond), r in R.items():
        if tag not in labels or not (cond.startswith('linear_') or cond.startswith('traj_')) or 'db' not in cond:
            continue
        if r.get('psnr') in (None, '') or r.get('map50_95') in (None, ''):
            continue
        pts.append(dict(tag=tag, cond=cond, q='2' if '+' in cond else '1',
                        **{k: float(r[k]) for k in ('psnr', 'ssim', 'lpips', 'map50_95')}))
    if not pts:
        return []
    corr = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=150, sharey=True)
    for ax, (k, xl) in zip(axes, (('psnr', 'PSNR (dB) ↑'), ('ssim', 'SSIM ↑'), ('lpips', 'LPIPS ↓'))):
        for tag in dict.fromkeys(p['tag'] for p in pts):
            lab, color, marker = labels[tag]
            for q, mfc in (('1', color), ('2', 'white')):
                sel = [p for p in pts if p['tag'] == tag and p['q'] == q]
                if sel:
                    ax.scatter([p[k] for p in sel], [p['map50_95'] for p in sel], s=34, marker=marker,
                               facecolor=mfc, edgecolor=color, lw=1.4, zorder=3,
                               label=f'{lab}' if q == '1' or not any(p['q'] == '1' and p['tag'] == tag for p in pts)
                               else None)
        x = np.array([p[k] for p in pts])
        y = np.array([p['map50_95'] for p in pts])
        pr = float(pearsonr(x, y)[0])
        sr = float(spearmanr(x, y)[0])
        corr.append(dict(metric=k, n_points=len(pts), pearson_r=round(pr, 4), spearman_rho=round(sr, 4)))
        ax.set_xlabel(xl)
        _style(ax, f'{k.upper()} vs mAP50-95\nn = {len(pts)},  Pearson r = {pr:.3f},  Spearman ρ = {sr:.3f}')
    axes[0].set_ylabel('mAP50-95')
    h, l = [], []
    for ax in axes[:1]:
        hh, ll = ax.get_legend_handles_labels()
        h += hh
        l += ll
    fig.legend(h, l, loc='lower center', ncol=max(1, min(4, len(l))), frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle('Restoration metrics vs detection, every evaluated (method, condition) of questions 1 and 2',
                 color=INK, fontsize=12, x=0.01, ha='left')
    fig.text(0.01, 0.905, 'Filled markers: question 1 (blur only). Hollow markers: question 2 (blur 24 dB + noise). '
             'Correlations use all points.', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 0.9))
    fig.savefig(os.path.join(out, 'scatter_restoration_vs_map.png'))
    plt.close(fig)
    return corr


def md_table(rows, cols, headers):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join('---' for _ in headers) + '|']
    out += ['| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='experiments/eval/results.csv')
    ap.add_argument('--kernels', default='experiments/q1_data/summary_5level.csv')
    ap.add_argument('--out', default='experiments/eval/summary_q12')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = load(a.results)
    K = {r['condition']: r for r in csv.DictReader(open(a.kernels))}
    sharp = v(R, 'none', 'sharp', 'map50_95')

    q1 = q1_rows(R, K)
    if q1:
        write_csv(os.path.join(a.out, 'q1_table.csv'), q1)
        fig_q1(R, K, a.out, 'map50_95', 'mAP50-95', 'q1_map.png',
               'Question 1: detection (YOLO11n mAP50-95) vs blur strength, by restoration method', sharp)
        fig_q1(R, K, a.out, 'gap_closed', 'gap closed (%)', 'q1_gap.png',
               'Question 1: share of the blur-induced mAP drop recovered ("gap closed")', None)
    q2 = q2_rows(R)
    if q2:
        write_csv(os.path.join(a.out, 'q2_table.csv'), q2)
        fig_q2(R, a.out)
    corr = fig_scatter(R, a.out)
    if corr:
        write_csv(os.path.join(a.out, 'scatter_corr.csv'), corr)

    md = []
    if q1:
        md += ['## Question 1', md_table(q1, ['condition', 'extreme', 'blurred_psnr', 'kernel_extent_mean_px',
                                              'kernel_extent_max_px', 'method', 'psnr', 'ssim', 'lpips', 'map50_95',
                                              'map50', 'precision_c025', 'recall_c025', 'gap_closed'],
                                         ['condition', 'extreme', 'blurred PSNR', 'kernel mean px', 'kernel max px',
                                          'method', 'PSNR', 'SSIM', 'LPIPS', 'mAP50-95', 'mAP50', 'P', 'R',
                                          'gap closed']), '']
    if q2:
        md += ['## Question 2', md_table(q2, ['condition', 'noise', 'noise_level', 'method', 'psnr', 'ssim', 'lpips',
                                              'map50_95', 'map50', 'precision_c025', 'recall_c025', 'gap_closed'],
                                         ['condition', 'noise', 'level', 'method', 'PSNR', 'SSIM', 'LPIPS',
                                          'mAP50-95', 'mAP50', 'P', 'R', 'gap closed']), '']
    if corr:
        md += ['## Restoration metric vs mAP50-95', md_table(corr, ['metric', 'n_points', 'pearson_r', 'spearman_rho'],
                                                              ['metric', 'n', 'Pearson r', 'Spearman ρ'])]
    open(os.path.join(a.out, 'tables.md'), 'w').write('\n'.join(md) + '\n')
    print(f'q1 rows {len(q1)}, q2 rows {len(q2)}, scatter points {corr[0]["n_points"] if corr else 0} -> {a.out}')


if __name__ == '__main__':
    main()
