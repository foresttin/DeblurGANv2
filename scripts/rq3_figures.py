"""RQ3 STEP 9: figures (PNG 200 dpi + SVG, white background). Every number is read from the RQ3 CSVs.

Colour = blur direction everywhere (0 deg blue, 45 deg aqua, 90 deg orange, 135 deg purple, sharp grey);
methods (blurred / MobileNet / Inception) are told apart by panel or position, blur length by grey shade.
Output: experiments/rq3/figures/
  fig1_log_ar_hist            (copied from eda/)
  fig2_heatmap_L{11,21,31}    recall per AR group x blur angle, plus recall minus the row mean
  fig3_recall_vs_log2ar_L21   recall vs log2 AR bin for 0 / 90 deg blur and sharp, 95% CI, n per bin
  fig4_dR_vs_log2ar           dR = R_0 - R_90 (top) and the 45 - 135 control (bottom) vs log2 AR bin
  fig5_gap_dumbbell           R_0 and R_90 per AR group for blurred / MobileNet / Inception (gap + absolute level)
  fig6_failure_vs_rbl[_restored]  blur-induced failure rate vs absolute L, L/sqrt(WH) and RBL, per angle
  fig7_within_class_flip_L21  size-matched dR for vertical-type and horizontal-type boxes of one class
  figS_image_metrics          PSNR / SSIM / mAP50-95 per angle (image-level)
"""
import os
import shutil
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import (ANGLE_COLOR, ANGLES, AR_GROUPS, AR_SHORT, GRID, INK, INK2, LENGTHS, METHODS, OUT,  # noqa
                        SHARP_COLOR, savefig, style)
from rq3_metrics import LOG2AR_EDGES, log2ar_bin  # noqa: E402

FIG = os.path.join(OUT, 'figures')
MET = os.path.join(OUT, 'metrics')
ST = os.path.join(OUT, 'statistics')
LEN_SHADE = {11: '#b5b5b5', 21: '#6b6b6b', 31: '#1a1a1a'}
LEN_MARK = {11: 's', 21: 'o', 31: 'D'}
SEQ = LinearSegmentedColormap.from_list('seq', ['#f5f7fa', '#2b3a55'])
DIV = LinearSegmentedColormap.from_list('div', ['#8c510a', '#f2f2f2', '#01665e'])
MNAME = dict(METHODS)
MSHORT = {'none': 'Blurred', 'v2_mobilenet': 'MobileNet', 'v2_inception': 'Inception'}
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelcolor': INK, 'text.color': INK,
                     'svg.fonttype': 'none'})

BIN_LABELS = log2ar_bin(pd.Series([0.0]))[1]


def bin_x(label):
    lo, hi = dict(zip(BIN_LABELS, zip(LOG2AR_EDGES[:-1], LOG2AR_EDGES[1:])))[label]
    return lo + 0.25 if hi == np.inf else (hi - 0.25 if lo == -np.inf else (lo + hi) / 2)


def ar_ticks(ax):
    t = [-2, -1, 0, 1, 2]
    ax.set_xticks(t)
    ax.set_xticklabels(['-2\n(1:4)', '-1\n(1:2)', '0\n(1:1)', '1\n(2:1)', '2\n(4:1)'])
    ax.set_xlim(-2.6, 2.6)


def angle_legend():
    return [Line2D([], [], color=ANGLE_COLOR[a], marker='o', lw=2, label=lab) for a, lab in
            ((0, '0° horizontal blur'), (90, '90° vertical blur'))] + \
           [Line2D([], [], color=SHARP_COLOR, ls='--', marker='o', mfc='white', lw=1.5, label='sharp (no blur)')]


def fig2(rec):
    g = rec[(rec.population == 'all_gt') & (rec.grouping == 'ar_group')]
    for L in LENGTHS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        fig.subplots_adjust(left=0.13, right=0.91, top=0.88, bottom=0.07, wspace=0.12, hspace=0.42)
        Ms = {}
        for tag, _ in METHODS:
            Ms[tag] = np.array([[g[(g.group == grp) & (g.method == tag) & (g.blur_length == L) &
                                   (g.blur_angle == a)].recall.iloc[0] for a in ANGLES] for grp in AR_GROUPS]) * 100
        dmax = max(np.abs(M - M.mean(1, keepdims=True)).max() for M in Ms.values())
        dmax = np.ceil(dmax)
        vmax = np.ceil(max(M.max() for M in Ms.values()) / 10) * 10
        for j, (tag, name) in enumerate(METHODS):
            M = Ms[tag]
            for row, (data, cmap, vmin, vm, fmt) in enumerate([(M, SEQ, 0, vmax, '{:.1f}'),
                                                                (M - M.mean(1, keepdims=True), DIV, -dmax, dmax,
                                                                 '{:+.1f}')]):
                ax = axes[row, j]
                im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vm, aspect='auto')
                for i in range(len(AR_GROUPS)):
                    for k in range(len(ANGLES)):
                        v = data[i, k]
                        dark = (v - vmin) / (vm - vmin) > 0.6 if row == 0 else abs(v) / dmax > 0.6
                        txt = fmt.format(v)
                        txt = '0.0' if txt in ('-0.0', '+0.0') else txt
                        ax.text(k, i, txt, ha='center', va='center', fontsize=9,
                                color='white' if dark else INK)
                ax.set_xticks(range(len(ANGLES)))
                ax.set_xticklabels(['0°\nhoriz.', '45°\n( \\ )', '90°\nvert.', '135°\n( / )'])
                ax.set_yticks(range(len(AR_GROUPS)))
                if j == 0:
                    n = [g[(g.group == grp) & (g.method == 'sharp')].iloc[0] for grp in AR_GROUPS]
                    ax.set_yticklabels([f'{AR_SHORT[grp]}\nn={r.n_objects}, sharp {r.recall * 100:.1f}'
                                        for grp, r in zip(AR_GROUPS, n)], fontsize=8)
                else:
                    ax.set_yticklabels([])
                ax.tick_params(length=0, colors=INK2)
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_title(name if row == 0 else f'{name}: recall minus row mean', loc='left', fontsize=9.5)
                if j == 2:
                    cax = fig.add_axes([0.925, axes[row, 2].get_position().y0, 0.01,
                                        axes[row, 2].get_position().height])
                    cb = fig.colorbar(im, cax=cax)
                    cb.set_label('recall (%)' if row == 0 else 'pp vs. row mean', color=INK2)
                    cb.outline.set_visible(False)
        fig.suptitle(f'Fig 2. Recall (%) by box aspect-ratio group and blur direction, L = {L} px, all GT objects\n'
                     'top: absolute recall (each row also lists the sharp recall);  bottom: recall minus the mean of '
                     'its row (direction effect)', x=0.02, ha='left', fontsize=10.5)
        savefig(fig, os.path.join(FIG, f'fig2_heatmap_L{L}'))
        plt.close(fig)


def fig3(rec, L=21):
    g = rec[(rec.population == 'all_gt') & (rec.grouping == 'log2ar_bin')].copy()
    g['x'] = g.group.map(bin_x)
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[4, 1], hspace=0.08, wspace=0.12, left=0.06, right=0.99,
                          top=0.80, bottom=0.12)
    for j, (tag, name) in enumerate(METHODS):
        ax = fig.add_subplot(gs[0, j])
        axn = fig.add_subplot(gs[1, j], sharex=ax)
        sh = g[g.method == 'sharp'].sort_values('x')
        ax.errorbar(sh.x, sh.recall * 100, yerr=[(sh.recall - sh.ci_lo) * 100, (sh.ci_hi - sh.recall) * 100],
                    color=SHARP_COLOR, ls='--', marker='o', mfc='white', lw=1.3, ms=5, capsize=2)
        for a, off in ((0, -0.05), (90, 0.05)):
            d = g[(g.method == tag) & (g.blur_length == L) & (g.blur_angle == a)].sort_values('x')
            ax.errorbar(d.x + off, d.recall * 100, yerr=[(d.recall - d.ci_lo) * 100, (d.ci_hi - d.recall) * 100],
                        color=ANGLE_COLOR[a], marker='o', lw=2, ms=5, capsize=2)
        style(ax, name)
        ax.set_ylim(0, 75)
        if j == 0:
            ax.set_ylabel('recall (%), 95% CI')
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)
        axn.bar(sh.x, sh.n_objects, width=0.4, color='#c8c8c8')
        for x, n in zip(sh.x, sh.n_objects):
            axn.text(x, n, str(n), ha='center', va='bottom', fontsize=7, color=INK2)
        axn.set_ylim(0, sh.n_objects.max() * 1.45)
        axn.set_yticks([])
        for s in ('top', 'right', 'left'):
            axn.spines[s].set_visible(False)
        ar_ticks(axn)
        axn.set_xlabel('log2 aspect ratio of the GT box (W:H)')
        if j == 0:
            axn.set_ylabel('n objects', fontsize=8)
    fig.legend(handles=angle_legend(), loc='upper right', ncol=3, frameon=False, bbox_to_anchor=(0.99, 0.93))
    fig.suptitle(f'Fig 3. Recall vs. box shape for horizontal vs. vertical blur (L = {L} px, all GT objects)\n'
                 'left = tall boxes, right = wide boxes; error bars: image-clustered bootstrap 95% CI',
                 x=0.02, ha='left', fontsize=10.5, y=0.99)
    savefig(fig, os.path.join(FIG, f'fig3_recall_vs_log2ar_L{L}'))
    plt.close(fig)


def fig4(gap):
    g = gap[(gap.population == 'all_gt') & (gap.grouping == 'log2ar_bin')].copy()
    g['x'] = g.group.map(bin_x)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.1, wspace=0.08, hspace=0.38)
    for j, (tag, name) in enumerate(METHODS):
        for row, (col, lo, hi, ttl) in enumerate([('dR', 'dR_ci_lo', 'dR_ci_hi', 'R(0°) - R(90°)'),
                                                  ('dDiag', 'dDiag_ci_lo', 'dDiag_ci_hi',
                                                   'control: R(45°) - R(135°)')]):
            ax = axes[row, j]
            ax.axhline(0, color=INK, lw=1)
            for L, off in zip(LENGTHS, (-0.07, 0, 0.07)):
                d = g[(g.method == tag) & (g.blur_length == L)].sort_values('x')
                ax.errorbar(d.x + off, d[col] * 100, yerr=[(d[col] - d[lo]) * 100, (d[hi] - d[col]) * 100],
                            color=LEN_SHADE[L], marker=LEN_MARK[L], ms=5, lw=2 if L == 21 else 1.2, capsize=2,
                            label=f'L = {L} px')
            style(ax, f'{name}: {ttl}')
            ar_ticks(ax)
            if j == 0:
                ax.set_ylabel('difference in recall (pp), 95% CI')
            if row == 1:
                ax.set_xlabel('log2 aspect ratio of the GT box (W:H)')
    axes[0, 0].text(-2.5, axes[0, 0].get_ylim()[1] * 0.92, 'above 0: vertical blur hurts more', fontsize=8,
                    color=INK2, va='top')
    axes[0, 0].text(2.5, axes[0, 0].get_ylim()[0] * 0.92, 'below 0: horizontal blur hurts more', fontsize=8,
                    color=INK2, va='bottom', ha='right')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper right', ncol=3, frameon=False, bbox_to_anchor=(0.99, 0.95))
    fig.suptitle('Fig 4. Direction gap vs. box shape (all GT objects). H1 predicts the top curves to rise from '
                 'below 0 (tall boxes)\nto above 0 (wide boxes); the 45° - 135° control should stay near 0 because '
                 'both diagonals give the same RBL', x=0.02, ha='left', fontsize=10.5, y=0.99)
    savefig(fig, os.path.join(FIG, 'fig4_dR_vs_log2ar'))
    plt.close(fig)


def fig5(gap):
    g = gap[(gap.population == 'all_gt') & (gap.grouping == 'ar_group')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 7.2), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.86, bottom=0.08, wspace=0.18)
    ypos, ylab, ygrp = [], [], []
    y = 0
    for grp in AR_GROUPS:
        ys = []
        for tag, _ in METHODS:
            ypos.append((grp, tag, y))
            ylab.append(MSHORT[tag])
            ys.append(y)
            y += 1
        ygrp.append((grp, np.mean(ys)))
        y += 0.8
    for ax, L in zip(axes, LENGTHS):
        for grp, tag, yy in ypos:
            r = g[(g.group == grp) & (g.method == tag) & (g.blur_length == L)].iloc[0]
            ax.plot([r.R_0 * 100, r.R_90 * 100], [yy, yy], color='#bdbdbd', lw=3, solid_capstyle='round', zorder=1)
            ax.scatter([r.R_0 * 100], [yy], color=ANGLE_COLOR[0], s=42, zorder=3, edgecolor='white', lw=0.8)
            ax.scatter([r.R_90 * 100], [yy], color=ANGLE_COLOR[90], s=42, zorder=3, edgecolor='white', lw=0.8)
            if tag == 'none':
                ax.plot([r.sharp_recall * 100] * 2, [yy - 0.35, yy + 2.35], color=SHARP_COLOR, ls='--', lw=1)
            star = '*' if (r.dR_ci_lo > 0 or r.dR_ci_hi < 0) else ''
            ax.text(76, yy, f'{r.dR * 100:+.1f}{star}', va='center', ha='right', fontsize=8, color=INK)
        ax.set_xlim(0, 77)
        ax.set_title(f'L = {L} px', loc='left')
        ax.grid(True, axis='x', color=GRID)
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('recall (%)')
        ax.text(76, -1.1, 'dR (pp)', ha='right', fontsize=8, color=INK2)
    axes[0].set_yticks([p[2] for p in ypos])
    axes[0].set_yticklabels(ylab, fontsize=8)
    axes[0].invert_yaxis()
    for grp, yc in ygrp:
        axes[0].text(-0.30, yc, AR_SHORT[grp], transform=axes[0].get_yaxis_transform(), ha='right', va='center',
                     fontsize=9, fontweight='bold')
    hl = [Line2D([], [], color=ANGLE_COLOR[0], marker='o', ls='', label='recall at 0° (horizontal blur)'),
          Line2D([], [], color=ANGLE_COLOR[90], marker='o', ls='', label='recall at 90° (vertical blur)'),
          Line2D([], [], color=SHARP_COLOR, ls='--', label='sharp recall of the group')]
    fig.legend(handles=hl, loc='upper right', ncol=3, frameon=False, bbox_to_anchor=(0.99, 0.935))
    fig.suptitle('Fig 5. Direction gap before and after deblurring, with absolute recall (all GT objects).\n'
                 'Bar length = |R(0°) - R(90°)|; right: dR = R(0°) - R(90°) in pp, * = 95% CI excludes 0',
                 x=0.02, ha='left', fontsize=10.5, y=0.99)
    savefig(fig, os.path.join(FIG, 'fig5_gap_dumbbell'))
    plt.close(fig)


def fig6(fb, tags, fname, min_n=20):
    keys = [('blur_length', 'absolute blur length L (px)'),
            ('rbl_iso_bin', 'log2 [ L / sqrt(W H) ]  (relative length, no direction)'),
            ('rbl_bin', 'log2 RBL(θ)  (relative length along the blur)')]
    H = 4.1 * len(tags) + 1.7
    fig = plt.figure(figsize=(13, H))
    gs = fig.add_gridspec(2 * len(tags), 3, height_ratios=[4, 1] * len(tags), hspace=0.12 if len(tags) == 1 else 0.38,
                          wspace=0.1, left=0.07, right=0.99, top=1 - 1.25 / H, bottom=0.75 / H)
    for i, tag in enumerate(tags):
        for j, (key, xl) in enumerate(keys):
            ax = fig.add_subplot(gs[2 * i, j])
            axn = fig.add_subplot(gs[2 * i + 1, j], sharex=ax)
            d = fb[(fb.method == tag) & (fb.x == key)]
            for a in ANGLES:
                da = d[(d.blur_angle == a) & (d.n_objects >= min_n)].sort_values('x_centre')
                ax.errorbar(da.x_centre + (ANGLES.index(a) - 1.5) * (0.6 if key == 'blur_length' else 0.04),
                            da.failure_rate * 100, yerr=[(da.failure_rate - da.ci_lo) * 100,
                                                         (da.ci_hi - da.failure_rate) * 100],
                            color=ANGLE_COLOR[a], marker='o', ms=4, lw=1.6, capsize=2, label=f'{a}°')
            n = d.groupby('x_centre').n_objects.sum()
            axn.bar(n.index, n.values, width=4 if key == 'blur_length' else 0.6, color='#c8c8c8')
            axn.set_yticks([])
            for s in ('top', 'right', 'left'):
                axn.spines[s].set_visible(False)
            if key == 'blur_length':
                axn.set_xticks(LENGTHS)
            style(ax, f'{MNAME[tag]}' if j == 0 else None)
            ax.set_ylim(0, 100)
            ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel('failure rate (%) of objects\ndetected when sharp')
                axn.set_ylabel('n rows', fontsize=8)
            else:
                ax.tick_params(labelleft=False)
            if i == len(tags) - 1:
                axn.set_xlabel(xl)
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, [f'blur {x}' for x in lab], loc='upper right', ncol=4, frameon=False,
               bbox_to_anchor=(0.99, 1 - 0.68 / H))
    fig.suptitle('Fig 6. Blur-induced failure (sharp-detected objects missed under blur) vs. blur length measures.\n'
                 f'One object appears once per condition (12 rows); bins with n < {min_n} are not drawn; '
                 'bottom bars: n rows per bin (all angles)', x=0.02, ha='left', fontsize=10.5,
                 y=1 - 0.08 / H)
    savefig(fig, os.path.join(FIG, fname))
    plt.close(fig)


def fig7(fl, L=21, pop='sharp_detected'):
    """Recall under 0 / 90 deg blur for vertical-type and horizontal-type boxes of the same class (size-matched)."""
    d = fl[(fl.population == pop) & (fl.blur_length == L)]
    cats = d[d.method == 'none'].sort_values('n_pairs', ascending=False).category.tolist()
    rows = [(c, s) for c in cats for s in ('V', 'H')]
    hgt = 0.36 * len(rows) + 0.5 * len(cats) + 2.0
    fig, axes = plt.subplots(1, 3, figsize=(13, hgt), sharey=True)
    fig.subplots_adjust(left=0.25, right=0.96, top=1 - 1.25 / hgt, bottom=0.55 / hgt, wspace=0.2)
    ys, y = [], 0
    for c in cats:
        for s in ('V', 'H'):
            ys.append(y)
            y += 1
        y += 0.6
    for ax, (tag, name) in zip(axes, METHODS):
        for (c, s), yy in zip(rows, ys):
            r = d[(d.method == tag) & (d.category == c)].iloc[0]
            r0, r9 = r[f'R0_{s}'] * 100, r[f'R90_{s}'] * 100
            ax.plot([r0, r9], [yy, yy], color='#bdbdbd', lw=3, solid_capstyle='round', zorder=1)
            ax.scatter([r0], [yy], color=ANGLE_COLOR[0], s=40, zorder=3, edgecolor='white', lw=0.8)
            ax.scatter([r9], [yy], color=ANGLE_COLOR[90], s=40, zorder=3, edgecolor='white', lw=0.8)
            dr, lo, hi = r[f'dR_{s}'], r[f'dR_{s}_ci_lo'], r[f'dR_{s}_ci_hi']
            star = '*' if (lo > 0 or hi < 0) else ''
            ax.text(1.12, yy, f'{dr * 100:+.0f}{star}', va='center', ha='right', fontsize=7.5, color=INK,
                    transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 102)
        ax.set_title(name, loc='left')
        ax.grid(True, axis='x', color=GRID)
        ax.set_axisbelow(True)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('recall (%) of objects detected when sharp')
        ax.text(1.12, -0.9, 'dR (pp)', ha='right', fontsize=7.5, color=INK2, transform=ax.get_yaxis_transform())
    base = d[d.method == 'none'].set_index('category')
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(['vertical-type (AR < 0.8)' if s == 'V' else 'horizontal-type (AR > 1.25)'
                             for c, s in rows], fontsize=8)
    axes[0].invert_yaxis()
    for c in cats:
        yc = np.mean([yy for (cc, s), yy in zip(rows, ys) if cc == c])
        b = base.loc[c]
        axes[0].text(-0.47, yc, f'{c}\n{int(b.n_pairs)} pairs\nflip {b.flip * 100:+.1f} '
                     f'[{b.flip_ci_lo * 100:+.1f}, {b.flip_ci_hi * 100:+.1f}]',
                     transform=axes[0].get_yaxis_transform(), ha='right', va='center', fontsize=8)
    hl = [Line2D([], [], color=ANGLE_COLOR[0], marker='o', ls='', label='recall at 0° (horizontal blur)'),
          Line2D([], [], color=ANGLE_COLOR[90], marker='o', ls='', label='recall at 90° (vertical blur)')]
    fig.legend(handles=hl, loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(0.99, 1 - 0.62 / hgt))
    fig.suptitle(f'Fig 7. Within-class shape flip, size-matched 1:1 on log2 area (objects detected when sharp, '
                 f'L = {L} px)\nH4 predicts dR < 0 for vertical-type and dR > 0 for horizontal-type boxes. '
                 'flip = dR(H) - dR(V) of the blurred input with 95% CI; * = 95% CI of dR excludes 0',
                 x=0.02, ha='left', fontsize=10, y=1 - 0.08 / hgt)
    savefig(fig, os.path.join(FIG, f'fig7_within_class_flip_L{L}'))
    plt.close(fig)


def figS(cm):
    cm = cm[cm.condition != 'sharp']
    fig, axes = plt.subplots(3, 3, figsize=(13, 8.5))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.06, wspace=0.15, hspace=0.35)
    for j, L in enumerate(LENGTHS):
        for i, (col, lab) in enumerate([('psnr', 'PSNR (dB)'), ('ssim', 'SSIM'), ('map50_95', 'mAP50-95')]):
            ax = axes[i, j]
            for k, (tag, _) in enumerate(METHODS):
                for a_i, a in enumerate(ANGLES):
                    r = cm[(cm.model_tag == tag) & (cm.blur_length == L) & (cm.blur_angle == a)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    x = k + (a_i - 1.5) * 0.2
                    err = None
                    if col in ('psnr', 'ssim'):
                        err = [[r[col] - r[f'{col}_ci_lo']], [r[f'{col}_ci_hi'] - r[col]]]
                    ax.bar(x, r[col], width=0.18, color=ANGLE_COLOR[a], yerr=err, capsize=2,
                           error_kw=dict(ecolor=INK2, lw=0.8), label=f'{a}°' if (k == 0) else None)
            style(ax, f'{lab}, L = {L} px')
            ax.set_xticks(range(3))
            ax.set_xticklabels([MSHORT[t] for t, _ in METHODS])
            lo = {'psnr': 18, 'ssim': 0.4, 'map50_95': 0}[col]
            ax.set_ylim(lo, None)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, [f'blur {x}' for x in lab], loc='upper right', ncol=4, frameon=False, bbox_to_anchor=(0.99, 0.95))
    fig.suptitle('Fig S1. Image-level metrics per blur direction (1000 images; PSNR/SSIM: mean with image bootstrap '
                 '95% CI;\nmAP50-95: official COCOeval). PSNR/SSIM axes do not start at 0.', x=0.02, ha='left',
                 fontsize=10.5, y=0.99)
    savefig(fig, os.path.join(FIG, 'figS_image_metrics'))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    for ext in ('png', 'svg'):
        shutil.copy(os.path.join(OUT, 'eda', f'fig1_log_ar_hist.{ext}'), os.path.join(FIG, f'fig1_log_ar_hist.{ext}'))
    rec = pd.read_csv(os.path.join(MET, 'group_recall.csv'))
    gap = pd.read_csv(os.path.join(MET, 'directional_gap.csv'))
    fig2(rec)
    fig3(rec)
    fig4(gap)
    fig5(gap)
    fb = pd.read_csv(os.path.join(ST, 'failure_by_rbl_and_length.csv'))
    fig6(fb, ['none'], 'fig6_failure_vs_rbl')
    fig6(fb, ['v2_mobilenet', 'v2_inception'], 'fig6_failure_vs_rbl_restored')
    fig7(pd.read_csv(os.path.join(ST, 'flip_within_class.csv')))
    figS(pd.read_csv(os.path.join(MET, 'condition_metrics.csv')))
    print('figures written to', FIG)


if __name__ == '__main__':
    main()
