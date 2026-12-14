"""Question B / C tables and figures from experiments/eval/results.csv (step 6).

Every number is read from results.csv; derived quantities are simple arithmetic on those numbers:
  gain(metric, model, cond)      = metric(model, cond) - metric(reference, cond)
  retention (question C)         = gain_on_traj / gain_on_linear, same strength level, fine-tuned vs pretrained
  gap closed (mAP)               = (mAP(model) - mAP(none)) / (mAP(sharp) - mAP(none)), same condition

Outputs (experiments/eval/summary/):
  question_B.csv, question_C.csv, question_B.png, question_C.png, tables.md (markdown tables)

Usage: python scripts/summarize_results.py
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE = '#257de0', '#f47230'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})

ADV_RUNS = [('0', 'ft_adv0'), ('0.01', 'ft_adv0.01'), ('0.1', 'ft_adv0.1')]
LEVELS = ['mid', 'strong']


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {(r['model_tag'], r['condition']): r for r in rows}


def val(R, tag, cond, k):
    r = R.get((tag, cond))
    return float(r[k]) if r and r.get(k) not in (None, '') else None


def f(x, nd=4):
    return '' if x is None else f'{x:.{nd}f}'


def pct(x):
    return '' if x is None else f'{100 * x:.1f}%'


def gap_closed(R, tag, cond):
    m, n, s = val(R, tag, cond, 'map50_95'), val(R, 'none', cond, 'map50_95'), val(R, 'none', 'sharp', 'map50_95')
    return None if None in (m, n, s) else (m - n) / (s - n)


def write_csv(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols, headers):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    out += ['| ' + ' | '.join(str(r[c]) for c in cols) + ' |' for r in rows]
    return '\n'.join(out)


def question_b(R, out):
    rows = []
    for cond in ('linear_mid', 'linear_strong'):
        for label, tag in [('none (blurred)', 'none'), ('pretrained', 'pretrained_mobilenet')] + \
                          [(f'ft adv={w}', t) for w, t in ADV_RUNS]:
            if (tag, cond) not in R:
                continue
            rows.append(dict(condition=cond, model=label, model_tag=tag,
                             psnr=f(val(R, tag, cond, 'psnr'), 2), ssim=f(val(R, tag, cond, 'ssim')),
                             lpips=f(val(R, tag, cond, 'lpips')), map50_95=f(val(R, tag, cond, 'map50_95')),
                             map50=f(val(R, tag, cond, 'map50')),
                             gap_closed_map=pct(gap_closed(R, tag, cond)) if tag != 'none' else ''))
    write_csv(os.path.join(out, 'question_B.csv'), rows)

    present = [(w, t) for w, t in ADV_RUNS if all((t, c) in R for c in ('linear_mid', 'linear_strong'))]
    if present:
        metrics = [('psnr', 'PSNR (dB) ↑'), ('lpips', 'LPIPS ↓'), ('map50_95', 'mAP50-95 ↑')]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=150)
        xs = np.arange(len(present))
        for ax, (k, title) in zip(axes, metrics):
            for cond, color in (('linear_mid', BLUE), ('linear_strong', ORANGE)):
                y = [val(R, t, cond, k) for _, t in present]
                ax.plot(xs, y, color=color, lw=2, marker='o', ms=8, mfc=color, mec='white', mew=2, label=cond,
                        zorder=3)
                ref = val(R, 'pretrained_mobilenet', cond, k)
                if ref is not None:
                    ax.axhline(ref, color=color, lw=1, ls=':', zorder=2)
                for xi, yi in zip(xs, y):
                    ax.annotate(f'{yi:.3f}' if k != 'psnr' else f'{yi:.2f}', (xi, yi), xytext=(0, 8),
                                textcoords='offset points', ha='center', fontsize=8, color=INK2)
            ax.set_xticks(xs, [w for w, _ in present])
            ax.set_xlabel('adversarial loss weight λ')
            ax.set_title(title, color=INK, loc='left', fontsize=11)
            ax.grid(True, axis='y', color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.margins(x=0.15, y=0.2)
        h, l = axes[0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], color=INK2, lw=1, ls=':'))
        l.append('pretrained (same condition)')
        fig.legend(h, l, loc='upper right', ncol=3, frameon=False, labelcolor=INK)
        fig.suptitle('Question B: fine-tuned MobileNet vs adversarial loss weight (eval 1000 images)', color=INK,
                     fontsize=12, x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(os.path.join(out, 'question_B.png'))
        plt.close(fig)
    return rows


def question_c(R, out, ft='ft_adv0.01', pre='pretrained_mobilenet'):
    rows = []
    for lvl in LEVELS:
        g = {}
        for blur in ('linear', 'traj'):
            cond = f'{blur}_{lvl}'
            r = dict(level=lvl, blur=blur, trained_on='yes' if blur == 'linear' else 'no',
                     map_none=f(val(R, 'none', cond, 'map50_95')), map_pretrained=f(val(R, pre, cond, 'map50_95')),
                     map_ft=f(val(R, ft, cond, 'map50_95')))
            for k, nd in (('map50_95', 4), ('psnr', 2), ('lpips', 4)):
                a, b = val(R, ft, cond, k), val(R, pre, cond, k)
                g[(blur, k)] = None if None in (a, b) else a - b
                r[f'gain_{k}'] = f(g[(blur, k)], nd)
            gp, gf = gap_closed(R, pre, cond), gap_closed(R, ft, cond)
            g[(blur, 'gap')] = None if None in (gp, gf) else gf - gp
            r.update(gap_closed_pretrained=pct(gp), gap_closed_ft=pct(gf), gain_gap_closed=pct(g[(blur, 'gap')]))
            rows.append(r)
        for k, name in (('map50_95', 'retention_map'), ('gap', 'retention_gap_closed'),
                        ('psnr', 'retention_psnr')):
            lin, tr = g[('linear', k)], g[('traj', k)]
            ratio = None if lin in (None, 0) or tr is None else tr / lin
            for r in rows[-2:]:
                r[name] = pct(ratio) if r['blur'] == 'traj' else ''
    write_csv(os.path.join(out, 'question_C.csv'), rows)

    if all(r['gain_map50_95'] != '' for r in rows):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=150)
        w = 0.36
        x = np.arange(len(LEVELS))
        for ax, key, title, scale in ((axes[0], 'gain_map50_95', 'mAP50-95 gain (ft − pretrained)', 1.0),
                                      (axes[1], 'gain_gap_closed', 'Gap-closed gain, %-points (ft − pretrained)',
                                       1.0)):
            for j, (blur, color, lab) in enumerate((('linear', BLUE, 'linear (used in fine-tuning)'),
                                                    ('traj', ORANGE, 'trajectory (not used)'))):
                ys = []
                for lvl in LEVELS:
                    r = next(rr for rr in rows if rr['level'] == lvl and rr['blur'] == blur)
                    v = r[key]
                    ys.append(float(v.rstrip('%')) if v.endswith('%') else float(v))
                bars = ax.bar(x + (j - 0.5) * w, ys, w - 0.02, color=color, label=lab, zorder=3)
                for b_, yv in zip(bars, ys):
                    ax.annotate(f'{yv:+.3f}' if key == 'gain_map50_95' else f'{yv:+.1f}',
                                (b_.get_x() + b_.get_width() / 2, yv), xytext=(0, 3 if yv >= 0 else -11),
                                textcoords='offset points', ha='center', fontsize=8, color=INK2)
            ax.axhline(0, color=INK2, lw=1)
            ax.set_xticks(x, [f'{l} strength' for l in LEVELS])
            ax.set_title(title, color=INK, loc='left', fontsize=11)
            ax.grid(True, axis='y', color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.margins(y=0.2)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper right', ncol=2, frameon=False, labelcolor=INK)
        fig.suptitle(f'Question C: effect of linear-blur fine-tuning ({ft} vs pretrained) by blur type',
                     color=INK, fontsize=12, x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(os.path.join(out, 'question_C.png'))
        plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='experiments/eval/results.csv')
    ap.add_argument('--out', default='experiments/eval/summary')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = load(a.results)
    b = question_b(R, a.out)
    c = question_c(R, a.out)
    md = ['## Question B', md_table(b, ['condition', 'model', 'psnr', 'ssim', 'lpips', 'map50_95', 'map50',
                                        'gap_closed_map'],
                                    ['condition', 'model', 'PSNR', 'SSIM', 'LPIPS', 'mAP50-95', 'mAP50',
                                     'gap closed']),
          '', '## Question C',
          md_table(c, ['level', 'blur', 'trained_on', 'map_none', 'map_pretrained', 'map_ft', 'gain_map50_95',
                       'retention_map', 'gap_closed_pretrained', 'gap_closed_ft', 'gain_gap_closed',
                       'retention_gap_closed', 'gain_psnr', 'gain_lpips'],
                   ['level', 'blur', 'in training', 'mAP none', 'mAP pretrained', 'mAP ft', 'mAP gain',
                    'retention (mAP)', 'gap closed pre', 'gap closed ft', 'gap-closed gain',
                    'retention (gap closed)', 'PSNR gain', 'LPIPS gain'])]
    open(os.path.join(a.out, 'tables.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
