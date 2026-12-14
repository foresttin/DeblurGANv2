"""Per-condition example figures from saved evaluation outputs (step 4).

For each blur condition, the same N eval images (seeded pick among images with 3-12 non-crowd boxes):
  restore_<cond>.png : square crop around the largest object; columns = sharp, blurred (no restoration),
                       then the --models columns found in experiments/eval/restored/; titles = PSNR / LPIPS
  detect_<cond>.png  : full images with YOLO boxes (score >= --conf); titles = number of boxes
Columns come from --models (default: pretrained + the three fine-tuned runs) that exist under restored/

Usage: python scripts/plot_eval_examples.py [--n 3]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2 = '#191919', '#666666'
BOX_BGR = (224, 125, 37)  # #257de0
ORDER = ['pretrained_mobilenet', 'ft_adv0', 'ft_adv0.01', 'ft_adv0.1']


def load_per_image(ev, tag, cond):
    p = os.path.join(ev, 'per_image', f'{tag}__{cond}.csv')
    if not os.path.exists(p):
        return {}
    return {int(r['image_id']): r for r in csv.DictReader(open(p))}


def load_dets(ev, tag, cond, conf):
    p = os.path.join(ev, 'detections', f'{tag}__{cond}.json')
    out = defaultdict(list)
    if os.path.exists(p):
        for d in json.load(open(p)):
            if d['score'] >= conf:
                out[d['image_id']].append(d)
    return out


def draw_boxes(img_bgr, dets, names, scale):
    im = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for d in dets:
        x, y, w, h = [v * scale for v in d['bbox']]
        p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
        cv2.rectangle(im, p1, p2, BOX_BGR, 2, cv2.LINE_AA)
        label = names[d['category_id']]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(im, (p1[0], p1[1] - th - 4), (p1[0] + tw + 4, p1[1]), BOX_BGR, -1)
        cv2.putText(im, label, (p1[0] + 2, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='experiments/eval')
    ap.add_argument('--data', default='experiments/data/eval1000')
    ap.add_argument('--ann', default='experiments/data/annotations/instances_eval1000.json')
    ap.add_argument('--conditions', nargs='+', default=['linear_mid', 'linear_strong', 'traj_mid', 'traj_strong'])
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--crop', type=int, default=320)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--models', nargs='+', default=ORDER,
                    help='model columns, in order (archived *_v1bn8 runs are left out by default)')
    a = ap.parse_args()
    out_dir = os.path.join(a.eval, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    ann = json.load(open(a.ann))
    names = {c['id']: c['name'] for c in ann['categories']}
    boxes = defaultdict(list)
    for x in ann['annotations']:
        if not x['iscrowd']:
            boxes[x['image_id']].append(x)
    id2file = {im['id']: os.path.splitext(im['file_name'])[0] + '.png' for im in ann['images']}
    cand = sorted(i for i, b in boxes.items() if 3 <= len(b) <= 12 and max(x['area'] for x in b) > 96 ** 2)
    pick = sorted(np.random.default_rng(a.seed).choice(cand, a.n, replace=False).tolist())

    restored_root = os.path.join(a.eval, 'restored')
    found = sorted(os.listdir(restored_root)) if os.path.isdir(restored_root) else []
    models = [m for m in a.models if m in found]

    for cond in a.conditions:
        cols = [('sharp', 'none', os.path.join(a.data, 'sharp')),
                ('blurred (no restoration)', 'none', os.path.join(a.data, cond))]
        cols += [(m, m, os.path.join(restored_root, m, cond)) for m in models
                 if os.path.isdir(os.path.join(restored_root, m, cond))]
        metrics = {tag: load_per_image(a.eval, tag, cond) for _, tag, _ in cols}
        dets = {(lbl, tag): load_dets(a.eval, tag, 'sharp' if lbl == 'sharp' else cond, a.conf)
                for lbl, tag, _ in cols}

        for kind in ('restore', 'detect'):
            fig, axes = plt.subplots(len(pick), len(cols), figsize=(3.0 * len(cols), 3.0 * len(pick)), dpi=130,
                                     squeeze=False)
            for r, iid in enumerate(pick):
                f = id2file[iid]
                big = max(boxes[iid], key=lambda x: x['area'])
                for c, (lbl, tag, d) in enumerate(cols):
                    im = cv2.imread(os.path.join(d, f))
                    h, w = im.shape[:2]
                    ax = axes[r, c]
                    if kind == 'restore':
                        s = min(a.crop, h, w)
                        cx, cy = big['bbox'][0] + big['bbox'][2] / 2, big['bbox'][1] + big['bbox'][3] / 2
                        x0 = int(np.clip(cx - s / 2, 0, w - s))
                        y0 = int(np.clip(cy - s / 2, 0, h - s))
                        ax.imshow(cv2.cvtColor(im[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2RGB))
                        m = metrics[tag].get(iid, {}) if lbl != 'sharp' else {}
                        sub = (f"PSNR {float(m['psnr']):.1f} / LPIPS {float(m['lpips']):.3f}"
                               if m.get('psnr') else 'reference')
                    else:
                        ds = dets[(lbl, tag)].get(iid, [])
                        ax.imshow(draw_boxes(im, ds, names, 360 / max(h, w)))
                        sub = f'{len(ds)} boxes (GT {len(boxes[iid])})'
                    ax.set_title((lbl + '\n' if r == 0 else '') + sub, fontsize=9, color=INK)
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
            what = ('crop around largest object; PSNR/LPIPS are full-image values' if kind == 'restore'
                    else f'YOLO11n boxes with score >= {a.conf}')
            fig.suptitle(f'{cond}: {what}', color=INK, fontsize=11, x=0.01, ha='left')
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f'{kind}_{cond}.png'))
            plt.close(fig)
    print('images:', pick, '| columns:', [c[0] for c in cols], '->', out_dir)


if __name__ == '__main__':
    main()
