"""RQ3 STEP 9 (qualitative): per-object panels Sharp | H blur | V blur | H+MobileNet | V+MobileNet | H+Inception |
V+Inception (H = 0 deg, V = 90 deg, L = 21 px), with the GT box and the prediction boxes.

Images are regenerated with the exact experiment code (degradations.apply_condition, evaluate.Deblurrer in the
original train-mode BN, same weights); every regenerated image is checked against the PSNR stored in
predictions/per_image (|diff| < 0.01 dB) before it is drawn. Boxes come from the saved detection JSON of the run.
Cases are chosen by fixed rules (below) and a seeded random draw among ALL objects that satisfy the rule; the
number of objects per rule is written to examples/case_counts.csv so that the examples can be read against how
common each case is (no hand picking).

Rules (objects detected when sharp, area >= 48^2, L = 21, blurred input unless stated):
  consistent_vertical    AR <= 0.5, missed at 0 deg, detected at 90 deg   (as H1 predicts)
  consistent_horizontal  AR >= 2,   missed at 90 deg, detected at 0 deg   (as H1 predicts)
  contrary_vertical      AR <= 0.5, detected at 0 deg, missed at 90 deg   (against H1)
  contrary_horizontal    AR >= 2,   detected at 90 deg, missed at 0 deg   (against H1)
  deblur_success         missed at 0 and 90 deg, Inception recovers it at both
  deblur_failure         missed at 0 and 90 deg, neither restorer recovers it at either angle
  deblur_lost            detected at 0 or 90 deg, but lost by Inception at that angle
  same_class_person_V / same_class_person_H   one vertical-type (AR < 0.8) and one horizontal-type (AR > 1.25)
                         person with |log2 area difference| < 0.3, both detected when sharp
Output: experiments/rq3/examples/{case_counts.csv, cases.csv, case_<rule>.png/.svg, overview.png}
"""
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import (ANGLE_COLOR, DATA, OUT, PRED, SHARP_DETS, _iou_xywh, cond_name, load_coco,  # noqa: E402
                        savefig)

EX = os.path.join(OUT, 'examples')
L = 21
MIN_SIDE = 48
GT_COLOR = '#ffffff'
PANELS = [('sharp', None, 'Sharp'), ('none', 0, 'H blur (0°)'), ('none', 90, 'V blur (90°)'),
          ('v2_mobilenet', 0, 'H + MobileNet'), ('v2_mobilenet', 90, 'V + MobileNet'),
          ('v2_inception', 0, 'H + Inception'), ('v2_inception', 90, 'V + Inception')]
RULE_TEXT = {
    'consistent_vertical': 'Tall box (AR <= 0.5): missed under horizontal blur, found under vertical blur (as H1)',
    'consistent_horizontal': 'Wide box (AR >= 2): missed under vertical blur, found under horizontal blur (as H1)',
    'contrary_vertical': 'Tall box (AR <= 0.5): found under horizontal blur, missed under vertical blur (against H1)',
    'contrary_horizontal': 'Wide box (AR >= 2): found under vertical blur, missed under horizontal blur (against H1)',
    'deblur_success': 'Missed under both blurs, recovered by Inception at both angles',
    'deblur_failure': 'Missed under both blurs, not recovered by either restorer',
    'deblur_lost': 'Detected under blur but lost after Inception restoration',
    'same_class_person_V': 'Same class, vertical-type person box (pair with the next row)',
    'same_class_person_H': 'Same class, horizontal-type person box (size-matched to the previous row)'}


def select_cases(df):
    d = df[(df.blur_length == L) & (df.blur_angle.isin([0, 90])) & (df.sharp_detected == 1) &
           (df.bbox_width >= MIN_SIDE) & (df.bbox_height >= MIN_SIDE)]
    w = d.pivot_table(index='annotation_id', columns=['method', 'blur_angle'], values='detected')
    w.columns = [f'{m}_{a}' for m, a in w.columns]
    o = d.drop_duplicates('annotation_id').set_index('annotation_id')
    w = w.join(o[['aspect_ratio', 'category_name', 'log2_area', 'image_id']])
    b0, b9 = w.none_0, w.none_90
    i0, i9, m0, m9 = w.v2_inception_0, w.v2_inception_90, w.v2_mobilenet_0, w.v2_mobilenet_90
    rules = {
        'consistent_vertical': (w.aspect_ratio <= 0.5) & (b0 == 0) & (b9 == 1),
        'consistent_horizontal': (w.aspect_ratio >= 2) & (b9 == 0) & (b0 == 1),
        'contrary_vertical': (w.aspect_ratio <= 0.5) & (b0 == 1) & (b9 == 0),
        'contrary_horizontal': (w.aspect_ratio >= 2) & (b9 == 1) & (b0 == 0),
        'deblur_success': (b0 == 0) & (b9 == 0) & (i0 == 1) & (i9 == 1),
        'deblur_failure': (b0 == 0) & (b9 == 0) & (i0 == 0) & (i9 == 0) & (m0 == 0) & (m9 == 0),
        'deblur_lost': ((b0 == 1) & (i0 == 0)) | ((b9 == 1) & (i9 == 0)),
    }
    counts = [dict(rule=k, n_objects=int(v.sum()), n_eligible=len(w),
                   eligible='sharp-detected, both box sides >= 48 px, L = 21') for k, v in rules.items()]
    rng = np.random.default_rng(0)
    cases = []
    for k, v in rules.items():
        ids = w.index[v].to_numpy()
        if len(ids):
            cases.append((k, int(rng.choice(ids))))
    pv = w[(w.category_name == 'person') & (w.aspect_ratio < 0.8)]
    ph = w[(w.category_name == 'person') & (w.aspect_ratio > 1.25)]
    pairs = [(a, b) for a in pv.index for b in ph.index if abs(pv.log2_area[a] - ph.log2_area[b]) < 0.3]
    counts.append(dict(rule='same_class_person_pair', n_objects=len(pairs), n_eligible=f'{len(pv)} V x {len(ph)} H',
                       eligible='person, sharp-detected, sides >= 48 px, |dlog2 area| < 0.3'))
    if pairs:
        a, b = pairs[int(rng.integers(len(pairs)))]
        cases += [('same_class_person_V', int(a)), ('same_class_person_H', int(b))]
    return cases, pd.DataFrame(counts)


def main():
    import torch
    from degradations import apply_condition
    from evaluate import Deblurrer, psnr, set_seed
    os.makedirs(EX, exist_ok=True)
    set_seed(0)
    df = pd.read_csv(os.path.join(OUT, 'object_level', 'object_level.csv'), low_memory=False)
    cases, counts = select_cases(df)
    counts.to_csv(os.path.join(EX, 'case_counts.csv'), index=False)
    coco = load_coco()
    cats = {c['id']: c['name'] for c in coco.loadCats(coco.getCatIds())}
    dets = {('sharp', None): json.load(open(SHARP_DETS))}
    for t in ('none', 'v2_mobilenet', 'v2_inception'):
        for a in (0, 90):
            dets[(t, a)] = json.load(open(os.path.join(PRED, 'detections', f'{t}__{cond_name(a, L)}.json')))
    per_img = {(t, a): pd.read_csv(os.path.join(PRED, 'per_image', f'{t}__{cond_name(a, L)}.csv')).set_index(
        'image_id') for t in ('none', 'v2_mobilenet', 'v2_inception') for a in (0, 90)}
    models = {t: Deblurrer(g, f'weights/{g}.h5') for t, g in (('v2_mobilenet', 'fpn_mobilenet'),
                                                             ('v2_inception', 'fpn_inception'))}
    obj = df.drop_duplicates('annotation_id').set_index('annotation_id')
    rows, checks = [], []
    for rule, aid in cases:
        r = obj.loc[aid]
        iid = int(r.image_id)
        sharp = cv2.cvtColor(cv2.imread(os.path.join(DATA, 'sharp', f'{iid:012d}.png')
                                        if os.path.exists(os.path.join(DATA, 'sharp', f'{iid:012d}.png'))
                                        else os.path.join(DATA, 'sharp', f'{iid:012d}.jpg')), cv2.COLOR_BGR2RGB)
        imgs = {('sharp', None): sharp}
        for a in (0, 90):
            blur = apply_condition(sharp, cond_name(a, L))
            imgs[('none', a)] = blur
            for t, m in models.items():
                with torch.no_grad():
                    imgs[(t, a)] = m(blur)[0]
        for (t, a), im in imgs.items():
            if t == 'sharp':
                continue
            p = psnr(im, sharp)
            ref = per_img[(t, a)].loc[iid, 'psnr']
            checks.append(dict(annotation_id=aid, image_id=iid, method=t, angle=a, psnr_regenerated=p,
                               psnr_experiment=ref, ok=abs(p - ref) < 0.01))
        x, y, w, h = r.bbox_x, r.bbox_y, r.bbox_width, r.bbox_height
        mx, my = max(0.6 * w, 30), max(0.6 * h, 30)
        x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
        x1, y1 = int(min(sharp.shape[1], x + w + mx)), int(min(sharp.shape[0], y + h + my))
        ph = min(6.0, 2.4 * (y1 - y0) / (x1 - x0))  # panel height (in) from the crop aspect, panel width ~2.4 in
        H = ph + 1.35
        fig, axes = plt.subplots(1, 7, figsize=(17.5, H))
        fig.subplots_adjust(left=0.005, right=0.995, top=1 - 1.15 / H, bottom=0.1 / H, wspace=0.03)
        for ax, (t, a, ttl) in zip(axes, PANELS):
            im = imgs[(t, a)]
            ax.imshow(im[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
            ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, ec=GT_COLOR, lw=2.2, ls='--'))
            ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, ec='black', lw=0.8, ls='--'))
            col = 'sharp_detected' if t == 'sharp' else 'detected'
            if t == 'sharp':
                det, conf_m, iou_m = int(r.sharp_detected), r.sharp_confidence, r.sharp_iou
            else:
                q = df[(df.annotation_id == aid) & (df.method == t) & (df.condition == cond_name(a, L))].iloc[0]
                det, conf_m, iou_m = int(q[col]), q.matched_confidence, q.matched_iou
            ds = [d for d in dets[(t, a)] if d['image_id'] == iid and d['category_id'] == r.category_id]
            box_col = SHARP_COLOR_BOX if t == 'sharp' else ANGLE_COLOR[a]
            label = ''
            if det:
                cand = [d for d in ds if abs(d['score'] - conf_m) < 1e-4]
                ious = _iou_xywh(np.array([[x, y, w, h]]), np.array([d['bbox'] for d in cand]))[0] if cand else []
                d = cand[int(np.argmax(ious))] if cand else None
                label = f'HIT  conf {conf_m:.2f}  IoU {iou_m:.2f}'
            else:
                d = None
                if ds:
                    ious = _iou_xywh(np.array([[x, y, w, h]]), np.array([e['bbox'] for e in ds]))[0]
                    ok = [i for i in range(len(ds)) if ious[i] >= 0.1]
                    if ok:
                        k = max(ok, key=lambda i: ds[i]['score'])
                        d = ds[k]
                        label = f'MISS  best: conf {d["score"]:.2f}  IoU {ious[k]:.2f}'
                if not label:
                    label = f'MISS  no {cats[int(r.category_id)]} box near GT'
            if d is not None:
                bx, by, bw, bh = d['bbox']
                ax.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec=box_col, lw=2.2,
                                               ls='-' if det else ':'))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor('#bbbbbb')
            ax.set_title(f'{ttl}\n{label}', fontsize=8, color='#1a7f37' if det else '#b42318', loc='left')
        fig.suptitle(f'{rule}: {RULE_TEXT[rule]}\n{r.category_name}, annotation {aid}, image {iid}, box {w:.0f}x{h:.0f}'
                     f' px, AR {r.aspect_ratio:.2f}, L = {L} px.  Dashed white = GT; solid = matched prediction '
                     '(conf >= 0.25, IoU >= 0.5); dotted = best same-class candidate when missed',
                     x=0.005, ha='left', fontsize=9)
        savefig(fig, os.path.join(EX, f'case_{rule}'))
        plt.close(fig)
        rows.append(dict(rule=rule, annotation_id=aid, image_id=iid, category=r.category_name,
                         aspect_ratio=r.aspect_ratio, bbox_w=w, bbox_h=h))
    pd.DataFrame(rows).to_csv(os.path.join(EX, 'cases.csv'), index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(os.path.join(EX, 'regeneration_check.csv'), index=False)
    print(counts.to_string(index=False))
    print(f'regeneration check: {int(ck.ok.sum())}/{len(ck)} images match the experiment PSNR within 0.01 dB')
    if not ck.ok.all():
        sys.exit('REGENERATION CHECK FAILED')


SHARP_COLOR_BOX = '#555555'

if __name__ == '__main__':
    main()
