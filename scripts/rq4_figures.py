"""RQ4 figures 1-11 (+ supplementary S1-S3). PNG 300 dpi + SVG. Every number is read from the RQ4 CSVs
(experiments/rq4/metrics, statistics, latency); nothing is typed in by hand.

Colour = method everywhere (reference categorical palette slots 1-6 in their validated order; blur-only = neutral
grey): A Standard blue, B Rotated orange, C TTA aqua, D Double yellow, E Rotation Sequential magenta,
F Reverse green. Every chart with more than three coloured series also carries marker shapes and direct labels
or a legend, and the CSV is the table view. Output: experiments/rq4/figures/
  fig1_pipelines              restoration pipelines (schematic, no data)
  fig2_direction_recall_L21   recall per blur direction, 21 px, per method, 95% CI (MobileNet / Inception)
  fig3_abs_gap_L21            |dR| = |R0 - R90| per method with 95% CI (and the |R45 - R135| control)
  fig4_mean_vs_gap_L21        mean recall (4 directions) vs |dR|; upper left = better on both
  fig5_mean_vs_worst_L21      mean and worst-direction recall per method
  fig6_length_sensitivity     mean recall and |dR| at 11 / 21 / 31 px
  fig7_ar_heatmap_L21         signed dR and |dR| per aspect-ratio group x method
  fig8_single_vs_compound     recall gains (E - A, E - D, ...) for single 21 px vs compound blur
  fig9_quality_vs_detection   dPSNR / dSSIM / dLPIPS vs d mAP50-95 and d recall (each method vs A)
  fig10_accuracy_vs_cost      mean per-angle mAP50-95 (21 px) vs restoration time per image
  fig11_object_transitions    kept / gained / lost / failed for A->C, A->D, A->E, D->E, C->E
  figS1_holdout_direction_recall, figS2_sharp_original, figS3_compound_recall
"""
import os
import sys
import traceback

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq4_common import ANGLES, BACKBONES, BB_NAME, CMP_TYPES, HOLDOUT_METHODS, METHODS, RQ4  # noqa: E402

FIG = os.path.join(RQ4, 'figures')
MET = os.path.join(RQ4, 'metrics')
ST = os.path.join(RQ4, 'statistics')
LAT = os.path.join(RQ4, 'latency')
INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
COL = {'0': '#8c8c8c', 'A': '#257de0', 'B': '#f47230', 'C': '#00b894', 'D': '#f2a600', 'E': '#ee7fac', 'F': '#008a17'}
MARK = {'0': 'X', 'A': 'o', 'B': 'v', 'C': 's', 'D': 'D', 'E': '*', 'F': 'P'}
LAB = {'0': '0 Blur only', 'A': 'A Standard', 'B': 'B Rotated 90°', 'C': 'C Rotation TTA', 'D': 'D Double Standard',
       'E': 'E Rotation Sequential', 'F': 'F Reverse Sequential'}
SHORT = {'0': 'Blur', 'A': 'A Std', 'B': 'B Rot', 'C': 'C TTA', 'D': 'D Double', 'E': 'E RotSeq', 'F': 'F RevSeq'}
ANG = {0: '0° (horizontal)', 45: '45° (\\)', 90: '90° (vertical)', 135: '135° (/)'}
AR_ROWS = ['EV', 'V', 'S', 'H', 'EH']
AR_FULL = {'EV': 'EV (AR≤0.5)', 'V': 'V (0.5–0.8)', 'S': 'S (0.8–1.25)', 'H': 'H (1.25–2)', 'EH': 'EH (AR≥2)'}
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'svg.fonttype': 'none', 'axes.edgecolor': '#bbbbbb'})


def style(ax, title=None, grid='y'):
    if title:
        ax.set_title(title, color=INK, loc='left', fontsize=10)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p + '.png', dpi=300, facecolor=SURF, bbox_inches='tight')
    fig.savefig(p + '.svg', facecolor=SURF, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def pp(x):
    return 100 * np.asarray(x, float)


def dm():
    return pd.read_csv(os.path.join(MET, 'direction_metrics.csv'))


def get(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    if len(r) != 1:
        raise KeyError(f'{kw}: {len(r)} rows')
    return r.iloc[0]


# ------------------------------------------------------------------ fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(-0.1, 12.2)
    ax.set_ylim(-0.6, 7.4)
    ax.axis('off')

    def box(x, y, t, fc='#f4f4f4', ec='#999999', w=0.78, tc=INK, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.22), w, 0.44, boxstyle='round,pad=0.02,rounding_size=0.08',
                                    fc=fc, ec=ec, lw=1))
        ax.text(x, y, t, ha='center', va='center', fontsize=9, color=tc, fontweight='bold' if bold else 'normal')

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='#777777', lw=1,
                                                                      shrinkA=0, shrinkB=0))

    G = dict(fc='#2b3a55', ec='#2b3a55', tc='white', bold=True)
    R = dict(fc='#ffffff', ec='#777777')
    rows = {'A': 6.6, 'B': 5.6, 'C': 4.35, 'D': 2.9, 'E': 1.9, 'F': 0.9}
    seqs = {'A': ['G'], 'B': ['R', 'G', 'R⁻¹'], 'D': ['G', 'G'], 'E': ['G', 'R', 'G', 'R⁻¹'], 'F': ['R', 'G', 'R⁻¹', 'G']}
    npass = {'A': 1, 'B': 1, 'C': 2, 'D': 2, 'E': 2, 'F': 2}
    formula = {'A': 'G(x)', 'B': 'R⁻¹(G(R(x)))', 'C': '½·G(x) + ½·R⁻¹(G(R(x)))', 'D': 'G(G(x))',
               'E': 'R⁻¹(G(R(G(x))))', 'F': 'G(R⁻¹(G(R(x))))'}
    for m, y in rows.items():
        ax.text(0.2, y, LAB[m], ha='left', va='center', fontsize=10, color=INK, fontweight='bold')
        ax.plot([0.02, 0.02], [y - 0.25, y + 0.25], color=COL[m], lw=5, solid_capstyle='butt')
        ax.text(0.2, y - 0.38, formula[m], ha='left', va='center', fontsize=8, color=INK2)
        x0 = 3.4
        box(x0, y, 'x', **R)
        if m == 'C':
            yu, yl = y + 0.42, y - 0.42
            arrow(x0 + 0.4, y, x0 + 0.85, yu)
            arrow(x0 + 0.4, y, x0 + 0.85, yl)
            box(x0 + 1.25, yu, 'G', **G)
            for i, t in enumerate(['R', 'G', 'R⁻¹']):
                box(x0 + 1.25 + i * 1.1, yl, t, **(G if t == 'G' else R))
                if i:
                    arrow(x0 + 1.25 + (i - 1) * 1.1 + 0.4, yl, x0 + 1.25 + i * 1.1 - 0.4, yl)
            xm = x0 + 1.25 + 3 * 1.1 + 0.2
            arrow(x0 + 1.65, yu, xm - 0.55, y + 0.05)
            arrow(x0 + 1.25 + 2 * 1.1 + 0.4, yl, xm - 0.55, y - 0.05)
            box(xm, y, 'average', fc='#fff7e0', ec='#c9a227', w=1.0)
            ax.text(x0 + 2.35, y + 0.72, 'parallel: both branches start from the same blurred x', fontsize=8,
                    color=INK2, ha='center')
            xe = xm + 0.5
        else:
            xs = x0
            for i, t in enumerate(seqs[m]):
                xn = x0 + 1.1 * (i + 1)
                arrow(xs + 0.4, y, xn - 0.4, y)
                box(xn, y, t, **(G if t == 'G' else R))
                xs = xn
            xe = xs + 0.4
            if m == 'E':
                ax.text(x0 + 2.8, y - 0.42, 'serial: the 2nd G gets the rotated output of the 1st G', fontsize=8,
                        color=INK2, ha='center')
        xo = 9.7
        arrow(xe, y, xo - 0.55, y)
        box(xo, y, 'ŷ → YOLO', w=1.1, **R)
        ax.text(10.4, y, f'{npass[m]} generator pass{"es" if npass[m] > 1 else ""}', ha='left', va='center',
                fontsize=8.5, color=INK2)
    ax.text(0.02, -0.35, 'G = DeblurGAN-v2 generator (unchanged weights, original train-mode normalisation). '
            'R = rotate 90° counter-clockwise (np.rot90, exact). Between passes the float32 output in [-1, 1] is '
            'passed on without re-normalisation or 8-bit rounding; the image is converted to uint8 once at the end. '
            'YOLO always sees the upright image.', fontsize=8, color=INK2, ha='left', va='center', wrap=True)
    ax.set_title('Figure 1. Rotation-based inference pipelines compared in RQ4', loc='left', fontsize=11, color=INK)
    save(fig, 'fig1_pipelines')


# ------------------------------------------------------------------ fig 2
def fig2():
    df = dm()
    df = df[(df.dataset == 'eval') & (df.length == 21) & (df.population == 'all')]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    w = 0.115
    for ax, bb in zip(axs, BACKBONES):
        for i, m in enumerate(METHODS):
            xs = np.arange(4) + (i - 3) * w
            r = [get(df, backbone=bb, method=m, stat=f'R{a}') for a in ANGLES]
            est = pp([x.est for x in r])
            err = np.vstack([est - pp([x.lo for x in r]), pp([x.hi for x in r]) - est])
            ax.bar(xs, est, width=w - 0.012, color=COL[m], label=LAB[m], edgecolor=SURF, lw=0.6)
            ax.errorbar(xs, est, yerr=err, fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([ANG[a] for a in ANGLES])
        style(ax, f'{BB_NAME[bb]} backbone')
        ax.set_xlabel('blur direction (21 px linear blur)')
    axs[0].set_ylabel('recall (%), all non-crowd GT, score ≥ 0.25')
    axs[1].legend(ncol=1, fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle('Figure 2. Recall per blur direction, 21 px (error bars: 95% image-cluster bootstrap CI)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig2_direction_recall_L21')


# ------------------------------------------------------------------ fig 3
def fig3():
    df = dm()
    df = df[(df.dataset == 'eval') & (df.length == 21) & (df.population == 'all')]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, bb in zip(axs, BACKBONES):
        for i, m in enumerate(METHODS):
            y = len(METHODS) - 1 - i
            r = get(df, backbone=bb, method=m, stat='absdR')
            ax.errorbar(pp(r.est), y, xerr=[[pp(r.est - r.lo)], [pp(r.hi - r.est)]], fmt=MARK[m], color=COL[m],
                        ms=8, mec=SURF, mew=0.8, ecolor=COL[m], elinewidth=1.6, capsize=0)
            ax.text(pp(r.hi) + 0.25, y, f'{pp(r.est):.1f}', va='center', fontsize=8, color=INK)
            r2 = get(df, backbone=bb, method=m, stat='absdiag')
            ax.plot(pp(r2.est), y - 0.28, marker='|', color=INK2, ms=7, mew=1.2)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels([LAB[m] for m in METHODS[::-1]])
        style(ax, f'{BB_NAME[bb]}', grid='x')
        ax.set_xlabel('|R(0°) − R(90°)| (percentage points); lower = smaller direction gap')
        ax.set_xlim(left=0)
    axs[1].tick_params(labelleft=False)
    fig.suptitle('Figure 3. Absolute direction gap at 21 px with 95% CI (grey tick: |R(45°) − R(135°)| control, '
                 'point estimate)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig3_abs_gap_L21')


# ------------------------------------------------------------------ fig 4
def label_column(ax, pts, x_lab, min_gap):
    """pts: [(x, y, text, color)] -> labels stacked at x_lab without overlap, thin leader lines to the points"""
    pts = sorted(pts, key=lambda p: -p[1])
    ys = []
    for _, y, _, _ in pts:
        ys.append(min(y, ys[-1] - min_gap) if ys else y)
    shift = (np.mean([p[1] for p in pts]) - np.mean(ys))  # re-centre the column on the points
    ys = [y + shift for y in ys]
    for (x, y, t, c), yl in zip(pts, ys):
        ax.plot([x, x_lab], [y, yl], color=c, lw=0.6, alpha=0.7)
        ax.text(x_lab, yl, ' ' + t, va='center', fontsize=8.5, color=INK)


def fig4():
    df = dm()
    df = df[(df.dataset == 'eval') & (df.length == 21) & (df.population == 'all')]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, bb in zip(axs, BACKBONES):
        pts = []
        for m in METHODS[1:]:
            g, mr = get(df, backbone=bb, method=m, stat='absdR'), get(df, backbone=bb, method=m, stat='macro')
            ax.errorbar(pp(g.est), pp(mr.est), xerr=[[pp(g.est - g.lo)], [pp(g.hi - g.est)]],
                        yerr=[[pp(mr.est - mr.lo)], [pp(mr.hi - mr.est)]], fmt=MARK[m], color=COL[m], ms=9,
                        mec=SURF, mew=0.8, ecolor=COL[m], elinewidth=1, alpha=0.95, zorder=3)
            pts.append((pp(g.est), pp(mr.est), LAB[m], COL[m]))
        xmax = max(pp(get(df, backbone=bb, method=m, stat='absdR').hi) for m in METHODS[1:])
        ylo = min(pp(get(df, backbone=bb, method=m, stat='macro').lo) for m in METHODS[1:])
        yhi = max(pp(get(df, backbone=bb, method=m, stat='macro').hi) for m in METHODS[1:])
        label_column(ax, pts, xmax * 1.06, (yhi - ylo) / 11)
        ax.set_xlim(0, xmax * 1.55)
        ax.set_ylim(ylo - 0.3, yhi + 0.3)
        b0 = get(df, backbone=bb, method='0', stat='macro')
        g0 = get(df, backbone=bb, method='0', stat='absdR')
        ax.text(0.02, 0.03, f'blur only (off scale): mean {pp(b0.est):.1f}%, gap {pp(g0.est):.1f} pp\n'
                '↖ ideal corner: high mean recall, small gap', transform=ax.transAxes, fontsize=8, color=INK2)
        style(ax, BB_NAME[bb], grid='both')
        ax.set_xlabel('absolute direction gap |R0° − R90°| (pp)  ← better')
        ax.set_ylabel('mean recall over 4 directions (%)  ↑ better')
    fig.suptitle('Figure 4. Overall performance vs direction bias, 21 px (bars: 95% CI; y axis zoomed, does not start at 0)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig4_mean_vs_gap_L21')


# ------------------------------------------------------------------ fig 5
def fig5():
    df = dm()
    df = df[(df.dataset == 'eval') & (df.length == 21) & (df.population == 'all')]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, bb in zip(axs, BACKBONES):
        for i, m in enumerate(METHODS):
            mr, wr = get(df, backbone=bb, method=m, stat='macro'), get(df, backbone=bb, method=m, stat='worst')
            ax.plot([i, i], [pp(wr.est), pp(mr.est)], color=COL[m], lw=2.2, zorder=1)
            ax.errorbar(i - 0.08, pp(mr.est), yerr=[[pp(mr.est - mr.lo)], [pp(mr.hi - mr.est)]], fmt='o',
                        color=COL[m], ms=8, mec=SURF, ecolor=INK, elinewidth=0.7, zorder=2)
            ax.errorbar(i + 0.08, pp(wr.est), yerr=[[pp(wr.est - wr.lo)], [pp(wr.hi - wr.est)]], fmt='o',
                        mfc=SURF, color=COL[m], ms=7, mew=1.6, ecolor=INK, elinewidth=0.7, zorder=2)
            # mean label left of the filled dot, worst label right of the open dot -> never stacked
            ax.text(i - 0.2, pp(mr.est), f'{pp(mr.est):.1f}', fontsize=7.5, va='center', ha='right')
            ax.text(i + 0.2, pp(wr.est), f'{pp(wr.est):.1f}', fontsize=7.5, va='center', ha='left', color=INK2)
        ax.set_xlim(-0.75, len(METHODS) - 0.25)
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=0)
        style(ax, BB_NAME[bb])
    axs[0].set_ylabel('recall (%), 21 px')
    axs[0].plot([], [], 'o', color=INK2, label='mean of 4 directions (filled)')
    axs[0].plot([], [], 'o', mfc=SURF, color=INK2, mew=1.6, label='worst direction (open)')
    axs[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Figure 5. Mean vs worst-direction recall, 21 px (95% CI)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig5_mean_vs_worst_L21')


# ------------------------------------------------------------------ fig 6
def fig6():
    """top: mean recall minus A (the absolute curves of A-F overlap completely); bottom: |R0 - R90|.
    Shading (95% CI) only for A and C, the main comparison; other CIs are in the CSVs."""
    df = dm()
    df = df[(df.dataset == 'eval') & (df.population == 'all')]
    v = pd.read_csv(os.path.join(MET, 'vs_standard.csv'))
    v = v[(v.dataset == 'eval') & (v.population == 'all')]
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True)
    for j, bb in enumerate(BACKBONES):
        for i, (stat, yl) in enumerate([('dMacro', 'mean recall minus A (pp)'), ('absdR', '|R0° − R90°| (pp)')]):
            ax = axs[i, j]
            ends = []
            for m in (METHODS[1:] if i == 0 else METHODS):
                if i == 0 and m == 'A':
                    ax.plot([11, 21, 31], [0, 0, 0], marker=MARK['A'], color=COL['A'], lw=2, ms=6, mec=SURF)
                    ends.append((31, 0.0, SHORT['A'], COL['A']))
                    continue
                src = v if i == 0 else df
                xs, ys, lo, hi = [], [], [], []
                for L in (11, 21, 31):
                    try:
                        r = get(src, backbone=bb, method=m, length=L, stat=stat)
                    except KeyError:
                        continue
                    xs.append(L)
                    ys.append(pp(r.est))
                    lo.append(pp(r.lo))
                    hi.append(pp(r.hi))
                if not xs:
                    continue
                if m in ('A', 'C'):
                    ax.fill_between(xs, lo, hi, color=COL[m], alpha=0.13, lw=0)
                ax.plot(xs, ys, marker=MARK[m], color=COL[m], lw=2, ms=6, mec=SURF, label=LAB[m] if (j == 0 and i == 1) else None)
                ends.append((xs[-1], ys[-1], SHORT[m], COL[m]))
            lo_, hi_ = ax.get_ylim()
            label_column(ax, ends, 32.2, (hi_ - lo_) / 13)
            ax.set_xticks([11, 21, 31])
            ax.set_xlim(9, 38)
            style(ax, f'{BB_NAME[bb]}: ' + ('mean recall vs A' if i == 0 else 'direction gap'), grid='y')
            ax.set_ylabel(yl)
            if i == 1:
                ax.set_xlabel('blur length (px)')
    b = {L: pp(get(df, backbone='mob', method='0', length=L, stat='macro').est) for L in (11, 21, 31)}
    axs[0, 0].text(0.01, 0.03, f'blur only (off scale): {b[11]:.1f} / {b[21]:.1f} / {b[31]:.1f} % mean recall at '
                   '11 / 21 / 31 px', transform=axs[0, 0].transAxes, fontsize=7.5, color=INK2)
    fig.legend(*axs[1, 0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc='lower center', ncol=7,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Figure 6. Blur-length sensitivity (shaded: 95% CI for A and C; all CIs in metrics/*.csv)', x=0.01,
                 ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, 'fig6_length_sensitivity')


# ------------------------------------------------------------------ fig 7
def fig7():
    g = pd.read_csv(os.path.join(MET, 'group_direction.csv'))
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.6))
    div = LinearSegmentedColormap.from_list('div', ['#ec4647', '#efefef', '#257de0'])
    seq = LinearSegmentedColormap.from_list('seq', ['#f3f7fd', '#1757ac'])
    for j, bb in enumerate(BACKBONES):
        for i, stat in enumerate(['dR', 'absdR']):
            ax = axs[i, j]
            M = np.array([[pp(get(g, backbone=bb, method=m, group=f'ar:{a}', stat=stat).est) for m in METHODS]
                          for a in AR_ROWS])
            if stat == 'dR':
                lim = np.nanmax(np.abs(M))
                im = ax.imshow(M, cmap=div, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
            else:
                im = ax.imshow(M, cmap=seq, vmin=0, aspect='auto')
            for r in range(M.shape[0]):
                for c in range(M.shape[1]):
                    v = M[r, c]
                    dark = (abs(v) / np.nanmax(np.abs(M))) > 0.6
                    ax.text(c, r, f'{v:+.1f}' if stat == 'dR' else f'{v:.1f}', ha='center', va='center',
                            fontsize=8, color='white' if dark else INK)
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels([SHORT[m] for m in METHODS], fontsize=8)
            ax.set_yticks(range(len(AR_ROWS)))
            ax.set_yticklabels([AR_FULL[a] for a in AR_ROWS], fontsize=8)
            for s in ax.spines.values():
                s.set_visible(False)
            cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            cb.outline.set_visible(False)
            cb.set_label('pp', fontsize=8)
            ax.set_title(f'{BB_NAME[bb]}: ' + ('signed ΔR = R0° − R90° (blue: 0° better, red: 90° better)'
                                                 if stat == 'dR' else 'absolute gap |ΔR|'), loc='left', fontsize=9.5)
    fig.suptitle('Figure 7. Aspect-ratio group × method, 21 px (point estimates; CIs in metrics/group_direction.csv)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig7_ar_heatmap_L21')


# ------------------------------------------------------------------ fig 8
def fig8():
    s = pd.read_csv(os.path.join(MET, 'single_vs_compound.csv'))
    contrasts = ['E − A', 'E − D', 'C − A', 'D − A', 'F − A', 'B − A']
    fam = [('psnr', 'single21_mean', 'single 21 px (mean of 4 directions)', 'o', '#1a1a1a'),
           ('psnr', 'compound_mean', 'compound, PSNR-matched (mean of 4 types)', 's', '#6b6b6b'),
           ('same', 'compound_mean', 'compound, 21 + 21 px (mean of 4 types)', '^', '#a9a9a9')]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, bb in zip(axs, BACKBONES):
        for i, c in enumerate(contrasts):
            y = len(contrasts) - 1 - i
            for k, (setting, what, lab, mk, col) in enumerate(fam):
                try:
                    r = get(s, backbone=bb, setting=setting, contrast=c, what=what)
                except KeyError:
                    continue
                yy = y + 0.22 - 0.22 * k
                ax.errorbar(pp(r.est), yy, xerr=[[pp(r.est - r.lo)], [pp(r.hi - r.est)]], fmt=mk, color=col, ms=6,
                            ecolor=col, elinewidth=1.3, label=lab if i == 0 else None)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(contrasts)))
        ax.set_yticklabels(contrasts[::-1])
        style(ax, BB_NAME[bb], grid='x')
        ax.set_xlabel('difference in recall (pp), 95% CI')
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Figure 8. Gains over the reference method: single-direction vs compound blur', x=0.01, ha='left',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, 'fig8_single_vs_compound')


# ------------------------------------------------------------------ fig 9
def fig9():
    h = pd.read_csv(os.path.join(ST, 'h7_comparisons.csv'))
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4))
    xs = [('dpsnr', 'Δ PSNR vs A (dB)'), ('dssim', 'Δ SSIM vs A'), ('dlpips', 'Δ LPIPS vs A (lower = better)')]
    ys = [('dmap50_95', 'Δ mAP50-95 vs A (pp)'), ('drecall', 'Δ recall vs A (pp)')]
    for i, (yk, yl) in enumerate(ys):
        for j, (xk, xl) in enumerate(xs):
            ax = axs[i, j]
            for m in ['B', 'C', 'D', 'E', 'F']:
                sub = h[h.method == m]
                for bb, fill in (('mob', True), ('inc', False)):
                    t = sub[sub.backbone == bb]
                    ax.scatter(t[xk], pp(t[yk]), marker=MARK[m], s=34, c=COL[m] if fill else 'none',
                               edgecolors=COL[m], linewidths=1.1, label=f'{LAB[m]}' if (i == 0 and j == 0 and fill)
                               else None)
            ax.axhline(0, color=INK2, lw=0.7)
            ax.axvline(0, color=INK2, lw=0.7)
            style(ax, grid='both')
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
    axs[0, 0].scatter([], [], marker='o', c=INK2, label='filled = MobileNet')
    axs[0, 0].scatter([], [], marker='o', c='none', edgecolors=INK2, label='open = Inception')
    fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, loc='lower center', ncol=7,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('Figure 9. Image quality change vs detection change (each point: one method vs A in one condition; '
                 '21 px directions, PSNR-matched compound, sharp)', x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, 'fig9_quality_vs_detection')


# ------------------------------------------------------------------ fig 10
def fig10():
    lat = pd.read_csv(os.path.join(LAT, 'latency_summary.csv'))
    df = dm()
    df = df[(df.dataset == 'eval') & (df.length == 21) & (df.population == 'all')]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, bb in zip(axs, BACKBONES):
        pts, ys, xs = [], [], []
        for m in ['A', 'B', 'C', 'D', 'E', 'F']:
            lr = get(lat, backbone=bb, method=m)
            y = pp(get(df, backbone=bb, method=m, stat='map50_95_mean_per_angle').est)
            x = lr.pipeline_ms_mean
            ax.errorbar(x, y, xerr=[[0], [lr.pipeline_ms_p95 - x]], fmt=MARK[m], color=COL[m], ms=9, mec=SURF,
                        ecolor=COL[m], elinewidth=1, zorder=3)
            pts.append((x, y, f'{SHORT[m]} ({int(lr.n_forward)}×G): {x:.1f} ms, {y:.2f}%', COL[m]))
            ys.append(y)
            xs.append(lr.pipeline_ms_p95)
        lo, hi = min(ys), max(ys)
        pad = max(0.25, 0.3 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        x_lab = max(xs) + 0.06 * max(xs)
        label_column(ax, pts, x_lab, min_gap=(hi - lo + 2 * pad) * 0.085)
        ax.set_xlim(min(p[0] for p in pts) * 0.85, x_lab * 1.55)
        y0 = pp(get(df, backbone=bb, method='0', stat='map50_95_mean_per_angle').est)
        style(ax, BB_NAME[bb] + f'  (blur only: {y0:.1f}%, off scale)', grid='both')
        ax.set_xlabel('restoration pipeline time per image (ms; dot = mean, bar to P95)')
        ax.set_ylabel('mean per-angle mAP50-95, 21 px (%)')
    fig.suptitle('Figure 10. Accuracy vs computational cost (RTX 4090, batch 1, 100 images). '
                 'y axis does not start at 0; mAP = mean of the 4 per-direction COCO mAPs', x=0.01, ha='left',
                 fontsize=10.5)
    fig.tight_layout(w_pad=3)
    save(fig, 'fig10_accuracy_vs_cost')


# ------------------------------------------------------------------ fig 11
def fig11():
    t = pd.read_csv(os.path.join(MET, 'transitions.csv'))
    t = t[(t.dataset == 'eval') & (t.condition == '21px_pooled')]
    pairs = ['A→C', 'A→D', 'A→E', 'D→E', 'C→E']
    seg = [('kept', 'kept (TP → TP)', '#257de0'), ('gained', 'gained (FN → TP)', '#00b894'),
           ('lost', 'lost (TP → FN)', '#f47230'), ('failed', 'still missed (FN → FN)', '#d9d9d9')]
    fig, axs = plt.subplots(2, 2, figsize=(14, 5.8), sharex=True)
    for j, bb in enumerate(BACKBONES):
        for i, pop in enumerate(['all', 'sharp']):
            ax = axs[i, j]
            for k, p in enumerate(pairs):
                r = get(t, backbone=bb, pair=p, population=pop)
                y = len(pairs) - 1 - k
                left = 0
                for key, lab, col in seg:
                    v = pp(r[f'{key}_rate'])
                    ax.barh(y, v, left=left, color=col, edgecolor=SURF, lw=1.2, height=0.62,
                            label=lab if (k == 0 and i == 0 and j == 0) else None)
                    left += v
                nz = lambda x: 0.0 if round(x, 1) == 0 else x  # avoid printing -0.0
                ax.text(101.5, y, f'+{pp(r.gained_rate):.1f} gained, −{pp(r.lost_rate):.1f} lost'
                        f'  →  net {nz(pp(r.net_rate)):+.1f} pp'.replace('-', '−'), va='center', fontsize=8, color=INK)
            ax.set_yticks(range(len(pairs)))
            ax.set_yticklabels(pairs[::-1])
            ax.set_xlim(0, 100)
            style(ax, f'{BB_NAME[bb]} — ' + ('all GT objects' if pop == 'all' else 'GT detected on the sharp image'),
                  grid=None)
            if i == 1:
                ax.set_xlabel('% of object × direction instances (21 px, 4 directions pooled)')
    fig.legend(frameon=False, ncol=4, loc='lower center', fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Figure 11. Object-level transitions between methods (same GT boxes, same blurred images)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=14)
    save(fig, 'fig11_object_transitions')


# ------------------------------------------------------------------ supplementary
def figS1():
    df = dm()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    w = 0.15
    ms = HOLDOUT_METHODS
    for ax, bb in zip(axs, BACKBONES):
        d = df[(df.dataset == 'holdout') & (df.length == 21) & (df.population == 'all') & (df.backbone == bb)]
        for i, m in enumerate(ms):
            xs = np.arange(4) + (i - 2) * w
            r = [get(d, method=m, stat=f'R{a}') for a in ANGLES]
            est = pp([x.est for x in r])
            err = np.vstack([est - pp([x.lo for x in r]), pp([x.hi for x in r]) - est])
            ax.bar(xs, est, width=w - 0.015, color=COL[m], label=LAB[m], edgecolor=SURF, lw=0.6)
            ax.errorbar(xs, est, yerr=err, fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([ANG[a] for a in ANGLES])
        style(ax, f'{BB_NAME[bb]} (holdout, 791 images)')
    axs[0].set_ylabel('recall (%)')
    axs[1].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1, 1))
    fig.suptitle('Figure S1. Independent holdout: recall per direction, 21 px (95% CI)', x=0.01, ha='left',
                 fontsize=11)
    fig.tight_layout()
    save(fig, 'figS1_holdout_direction_recall')


def figS2():
    s = pd.read_csv(os.path.join(MET, 'sharp_original.csv'))
    rm = pd.read_csv(os.path.join(MET, 'run_metrics.csv'))
    orig = get(rm, dataset='eval', model_tag='none', condition='sharp')
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, bb in zip(axs, BACKBONES):
        for i, m in enumerate(['A', 'B', 'C', 'D', 'E', 'F']):
            r = get(s, backbone=bb, method=m)
            ax.bar(i, pp(r.recall), color=COL[m], width=0.7, edgecolor=SURF)
            ax.errorbar(i, pp(r.recall), yerr=[[pp(r.recall - r.recall_lo)], [pp(r.recall_hi - r.recall)]], fmt='none',
                        ecolor=INK, elinewidth=0.8, capsize=2)
            ax.text(i, pp(r.recall_hi) + 0.4, f'{pp(r.recall):.1f}', ha='center', fontsize=8)
        ax.axhline(pp(orig.recall_all), color=INK, ls='--', lw=1)
        ax.text(5.45, pp(orig.recall_all), 'sharp original\n(no restoration)', fontsize=7.5, va='center')
        ax.set_xticks(range(6))
        ax.set_xticklabels([SHORT[m] for m in 'ABCDEF'])
        style(ax, f'{BB_NAME[bb]}')
        lo = pp(min(s.recall_lo.min(), orig.recall_all)) - 4
        ax.set_ylim(lo, None)
    axs[0].set_ylabel('recall on sharp images (%)')
    fig.suptitle('Figure S2. Restoring images that are not blurred (Exp3), 95% CI; y axis does not start at 0',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    save(fig, 'figS2_sharp_original')


def figS3():
    c = pd.read_csv(os.path.join(MET, 'compound.csv'))
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.4), sharey='row')
    w = 0.115
    for i, setting in enumerate(['psnr', 'same']):
        for j, bb in enumerate(BACKBONES):
            ax = axs[i, j]
            d = c[(c.backbone == bb) & (c.setting == setting) & (c.stat == 'recall')]
            for k, m in enumerate(METHODS):
                xs = np.arange(4) + (k - 3) * w
                r = [get(d, method=m, compound_type=t) for t in CMP_TYPES]
                est = pp([x.est for x in r])
                err = np.vstack([est - pp([x.lo for x in r]), pp([x.hi for x in r]) - est])
                ax.bar(xs, est, width=w - 0.012, color=COL[m], label=LAB[m], edgecolor=SURF, lw=0.6)
                ax.errorbar(xs, est, yerr=err, fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.2)
            ax.set_xticks(range(4))
            ax.set_xticklabels([f'{t.replace("+", "° + ")}°' for t in CMP_TYPES])
            style(ax, f'{BB_NAME[bb]}: ' + ('PSNR-matched compound (main)' if setting == 'psnr'
                                            else 'same length 21 + 21 px'))
            ax.set_ylabel('recall (%)')
    axs[0, 1].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1, 1))
    fig.suptitle('Figure S3. Compound (two-direction) blur: recall per type and method (95% CI)', x=0.01, ha='left',
                 fontsize=11)
    fig.tight_layout()
    save(fig, 'figS3_compound_recall')


def main():
    todo = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, figS1, figS2, figS3]
    if len(sys.argv) > 1:
        todo = [f for f in todo if f.__name__ in sys.argv[1:]]
    bad = []
    for f in todo:
        try:
            f()
        except Exception:
            bad.append(f.__name__)
            traceback.print_exc()
    print('failed:', bad if bad else 'none')
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
