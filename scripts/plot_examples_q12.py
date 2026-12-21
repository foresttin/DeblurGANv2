"""Example figures for questions 1 and 2 from the 10 fixed example images (experiments/q1_data/example_ids.json).

(A) success_failure/<cond>.png   per condition: the success and the failure case among the 10 fixed images,
    full images with YOLO boxes (score >= 0.25). Columns: sharp, input (blurred / blurred+noise), methods.
    success = largest gain of matched detections (TP at IoU 0.5, score >= 0.25, from per_image CSVs) of
              DeblurGAN-v2 MobileNet over no restoration; failure = smallest gain (most negative).
              Ties: larger / smaller PSNR gain, then lower image id. A row is named success / failure only when its
              ΔTP is > 0 / < 0; otherwise it is labeled 'largest ΔTP (no TP gain)' / 'smallest ΔTP (no TP loss)'.
              All panels are letterboxed to the same square so portrait and landscape images do not overlap.
(B) scene_blur/<id>_<blur>.png    one fixed image, rows = 5 blur levels, columns = sharp, blurred, methods;
    square crop around the largest object (restoration detail); titles = PSNR and TP/GT of that image.
(C) scene_noise/<id>_<blur>.png   one fixed image at the 24 dB blur, rows = noise conditions, columns = input,
    processing methods; same crop and titles as (B).

Images: sharp / blurred from experiments/data/eval1000; restored (and noisy inputs) from
experiments/eval/restored/<tag>/<cond>/ (saved only for the fixed ids). Boxes from experiments/eval/detections.
Usage: python scripts/plot_examples_q12.py [--only A B C]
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
LEVELS = [28, 26, 24, 22, 20]
EXTREME = {'traj_20db'}
Q1_COLS = [('v2_mobilenet', 'DeblurGAN-v2 MobileNet'), ('v2_inception', 'DeblurGAN-v2 Inception'),
           ('wiener_known', 'Wiener (true kernel)'), ('rl_known', 'R-L (true kernel)')]
Q2_COLS = [('v2_mobilenet', 'DeblurGAN-v2 MobileNet'), ('median3_v2_mobilenet', 'Median 3x3 -> MobileNet'),
           ('v2_inception', 'DeblurGAN-v2 Inception'), ('median3_v2_inception', 'Median 3x3 -> Inception')]
NOISY = [f'{k}{n}' for k, ns in (('sp', (1, 3, 5)), ('g', (5, 10, 15))) for n in ns]
NOISE_NAME = {'sp': 'salt&pepper {}%', 'g': 'Gaussian σ={}'}


class Store:
    def __init__(self, a):
        self.a = a
        self.ids = json.load(open(a.ids))['image_ids']
        ann = json.load(open(a.ann))
        self.names = {c['id']: c['name'] for c in ann['categories']}
        self.file = {im['id']: os.path.splitext(im['file_name'])[0] + '.png' for im in ann['images']}
        self.gt = defaultdict(list)
        for x in ann['annotations']:
            if not x['iscrowd']:
                self.gt[x['image_id']].append(x)
        self._pi, self._det = {}, {}

    def per_image(self, tag, cond):
        key = (tag, cond)
        if key not in self._pi:
            p = os.path.join(self.a.eval, 'per_image', f'{tag}__{cond}.csv')
            self._pi[key] = {int(r['image_id']): r for r in csv.DictReader(open(p))} if os.path.exists(p) else None
        return self._pi[key]

    def dets(self, tag, cond):
        key = (tag, cond)
        if key not in self._det:
            p = os.path.join(self.a.eval, 'detections', f'{tag}__{cond}.json')
            d = defaultdict(list)
            if os.path.exists(p):
                for x in json.load(open(p)):
                    if x['image_id'] in self.ids and x['score'] >= self.a.conf:
                        d[x['image_id']].append(x)
            self._det[key] = d if os.path.exists(p) else None
        return self._det[key]

    def image(self, tag, cond, iid):
        f = self.file[iid]
        if tag == 'sharp':
            p = os.path.join(self.a.data, 'sharp', f)
        elif tag == 'none' and '+' not in cond:
            p = os.path.join(self.a.data, cond, f)
        else:
            p = os.path.join(self.a.eval, 'restored', tag, cond, f)
        im = cv2.imread(p) if os.path.exists(p) else None
        return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def stats(self, tag, cond, iid):
        pi = self.per_image('none' if tag == 'sharp' else tag, 'sharp' if tag == 'sharp' else cond)
        return None if pi is None or iid not in pi else pi[iid]


def draw_boxes(img, dets, names, scale):
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for d in dets:
        x, y, w, h = (np.array(d['bbox']) * scale).round().astype(int)
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 210, 0), 2)
        cv2.putText(im, names[d['category_id']], (x + 2, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 210, 0), 1, cv2.LINE_AA)
    return im


def crop_box(st, iid, img, size):
    big = max(st.gt[iid], key=lambda x: x['area'])
    h, w = img.shape[:2]
    s = min(size, h, w)
    cx, cy = big['bbox'][0] + big['bbox'][2] / 2, big['bbox'][1] + big['bbox'][3] / 2
    x0, y0 = int(np.clip(cx - s / 2, 0, w - s)), int(np.clip(cy - s / 2, 0, h - s))
    return x0, y0, s


def subtitle(st, tag, cond, iid, with_psnr=True):
    r = st.stats(tag, cond, iid)
    if r is None:
        return 'n/a'
    tp = f"TP {r['tp_c25']}/{r['n_gt']}" if r.get('tp_c25') not in (None, '') else f"{r['n_det_c25']} boxes"
    if with_psnr and r.get('psnr') not in (None, ''):
        return f"{float(r['psnr']):.1f} dB, {tp}"
    return tp


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ------------------------------------------------------------------------------------------------------ (A)
def pick_success_failure(st, cond):
    m, n = st.per_image('v2_mobilenet', cond), st.per_image('none', cond)
    if m is None or n is None:
        return None
    key = []
    for iid in st.ids:
        d_tp = int(m[iid]['tp_c25']) - int(n[iid]['tp_c25'])
        d_ps = float(m[iid]['psnr']) - float(n[iid]['psnr'])
        key.append((d_tp, d_ps, -iid, iid))
    best, worst = max(key), min(key, key=lambda k: (k[0], k[1], k[3]))
    # name a row success / failure only when its TP actually changed; ΔTP 0 is labeled as no change
    return [('success' if best[0] > 0 else 'largest ΔTP\n(no TP gain)', best[3], best[0]),
            ('failure' if worst[0] < 0 else 'smallest ΔTP\n(no TP loss)', worst[3], worst[0])]


def _square(im, side=300):
    """letterbox onto a white side x side canvas so every panel has the same box (portrait and landscape mix)."""
    h, w = im.shape[:2]
    out = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    out[y0:y0 + h, x0:x0 + w] = im
    return out


def fig_a(st, cond, cols, out):
    pick = pick_success_failure(st, cond)
    if pick is None:
        return False
    in_label = 'blurred + noise (input)' if '+' in cond else 'blurred (input)'
    columns = [('sharp', 'sharp'), ('none', in_label)] + [c for c in cols if st.per_image(c[0], cond)]
    fig, axes = plt.subplots(2, len(columns), figsize=(2.9 * len(columns), 7.4), dpi=130, squeeze=False)
    for r, (kind, iid, d_tp) in enumerate(pick):
        for c, (tag, label) in enumerate(columns):
            ax = axes[r, c]
            img = st.image(tag, cond, iid)
            if img is not None:
                d = st.dets('none', 'sharp') if tag == 'sharp' else st.dets(tag, cond)
                ax.imshow(_square(draw_boxes(img, d[iid] if d else [], st.names, 300 / max(img.shape[:2]))))
            ax.set_title((label + '\n' if r == 0 else '') + subtitle(st, tag, cond, iid), fontsize=8.5, color=INK)
            if c == 0:
                ax.set_ylabel(f'{kind}\nid {iid}\nΔTP {d_tp:+d}', fontsize=9, color=INK, rotation=0, ha='right',
                              va='center')
            _clean(ax)
    ext = '  [EXTREME condition]' if cond in EXTREME else ''
    fig.suptitle(f'{cond}{ext}: largest / smallest ΔTP among the 10 fixed images\n'
                 f'ΔTP = matched detections (IoU 0.5) of DeblurGAN-v2 MobileNet minus no restoration; '
                 f'boxes: YOLO11n score ≥ {st.a.conf}', fontsize=10, color=INK, x=0.01, ha='left')
    # fixed margins: tight_layout lets the second-row titles run into the first row when panels are square
    fig.subplots_adjust(left=0.075, right=0.995, top=0.83, bottom=0.01, wspace=0.06, hspace=0.32)
    fig.savefig(os.path.join(out, f'{cond}.png'))
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------------- (B) (C)
def fig_scene(st, iid, rows, cols, out_path, title, crop):
    """rows: [(cond, row_label)], cols: [(tag, col_label)] with tag 'sharp' / 'none' / method."""
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.3 * len(cols), 2.45 * len(rows)), dpi=120,
                             squeeze=False)
    ref = st.image('sharp', '', iid)
    x0, y0, s = crop_box(st, iid, ref, crop)
    for r, (cond, rlabel) in enumerate(rows):
        for c, (tag, clabel) in enumerate(cols):
            ax = axes[r, c]
            img = st.image(tag, cond, iid)
            if img is not None:
                ax.imshow(img[y0:y0 + s, x0:x0 + s])
                ax.set_title((clabel + '\n' if r == 0 else '') + subtitle(st, tag, cond, iid), fontsize=8,
                             color=INK)
            else:
                ax.set_title((clabel + '\n' if r == 0 else '') + 'not evaluated', fontsize=8, color=INK2)
            if c == 0:
                ax.set_ylabel(rlabel, fontsize=9, color=INK, rotation=0, ha='right', va='center')
            _clean(ax)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='experiments/eval')
    ap.add_argument('--data', default='experiments/data/eval1000')
    ap.add_argument('--ann', default='experiments/data/annotations/instances_eval1000.json')
    ap.add_argument('--ids', default='experiments/q1_data/example_ids.json')
    ap.add_argument('--out', default='experiments/eval/figures_q12')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--crop', type=int, default=256)
    ap.add_argument('--only', nargs='+', default=['A', 'B', 'C'])
    a = ap.parse_args()
    st = Store(a)
    for sub in ('success_failure', 'scene_blur', 'scene_noise'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    made = defaultdict(int)
    if 'A' in a.only:
        for blur in ('linear', 'traj'):
            for t in LEVELS:
                made['A'] += fig_a(st, f'{blur}_{t}db', Q1_COLS, os.path.join(a.out, 'success_failure'))
            for nz in NOISY:
                made['A'] += fig_a(st, f'{blur}_24db+{nz}', Q2_COLS, os.path.join(a.out, 'success_failure'))
    for iid in st.ids:
        for blur, bname in (('linear', 'linear'), ('traj', 'trajectory')):
            if 'B' in a.only:
                rows = [(f'{blur}_{t}db', f'{t} dB' + ('\nEXTREME' if f'{blur}_{t}db' in EXTREME else ''))
                        for t in LEVELS]
                cols = [('sharp', 'sharp'), ('none', 'blurred')] + Q1_COLS
                if st.per_image('none', f'{blur}_28db') is not None:
                    fig_scene(st, iid, rows, cols, os.path.join(a.out, 'scene_blur', f'{iid}_{blur}.png'),
                              f'image {iid}, {bname} blur, 5 levels (crop around the largest object; '
                              f'titles: PSNR of the full image, matched detections TP/GT)', a.crop)
                    made['B'] += 1
            if 'C' in a.only:
                rows = [(f'{blur}_24db', 'no noise')] + [
                    (f'{blur}_24db+{nz}', NOISE_NAME[nz.rstrip("0123456789")].format(nz.lstrip('spg')))
                    for nz in NOISY]
                cols = [('sharp', 'sharp'), ('none', 'input')] + Q2_COLS
                if st.per_image('none', f'{blur}_24db+sp1') is not None:
                    fig_scene(st, iid, rows, cols, os.path.join(a.out, 'scene_noise', f'{iid}_{blur}.png'),
                              f'image {iid}, {bname} blur 24 dB + noise (crop around the largest object; '
                              f'titles: PSNR of the full image, matched detections TP/GT)', a.crop)
                    made['C'] += 1
    print(dict(made), '->', a.out)


if __name__ == '__main__':
    main()
