"""RQ3 STEP 4: object-level evaluation. Every non-crowd GT box is tracked by annotation_id across all conditions.

Input : experiments/rq3/predictions/{results.csv, detections/<tag>__<cond>.json, per_image/<tag>__<cond>.csv}
        experiments/eval/detections/none__sharp.json (RQ1 sharp run, same YOLO settings, reused)
Output: experiments/rq3/object_level/
          per_run/<tag>__<cond>.csv   match result of one run (cache; rebuilt when the detections file is newer)
          object_level.csv            long table, one row per (object, method, blur condition)
          consistency_check.csv       sum(detected) per run vs tp in results.csv and per_image tp_c25

Matching (analysis only; the official mAP in results.csv stays the standard COCOeval number):
  same class, IoU >= 0.5, score >= 0.25, one-to-one, greedy by score, crowd GTs are 'ignore' regions
  (a prediction on a crowd region is neither TP nor FP, crowd GTs are not counted as objects), max 100
  predictions per image and class. This is COCOeval's own matching, so sum(detected) must equal results.csv tp.

Transition (restored rows: DeblurGAN-v2 output vs the blurred input of the SAME condition, same object):
  Maintained = blur detected & restored detected     Recovered = blur missed & restored detected
  Lost       = blur detected & restored missed       Failed    = blur missed & restored missed
Blur effect (blurred rows, sharp vs blurred): kept / lost_by_blur / gained_by_blur / never_detected.
GT boxes are used only here, after inference; they never enter the blur, the restoration or the detector.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import (ANGLES, LENGTHS, OUT, PRED, SHARP_DETS, cond_name, load_coco, load_dets,  # noqa: E402
                        match_objects, objects_table, rbl)

OL = os.path.join(OUT, 'object_level')
TAGS = ['none', 'v2_mobilenet', 'v2_inception']


def run_match(coco, tag, cond, det_path):
    cache = os.path.join(OL, 'per_run', f'{tag}__{cond}.csv')
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(det_path):
        return pd.read_csv(cache)
    m = match_objects(coco, load_dets(det_path))
    df = pd.DataFrame([(k, *v) for k, v in m.items()],
                      columns=['annotation_id', 'detected', 'matched_iou', 'matched_confidence', 'best_conf_iou50'])
    df.to_csv(cache, index=False)
    return df


def main():
    os.makedirs(os.path.join(OL, 'per_run'), exist_ok=True)
    coco = load_coco()
    obj = objects_table(coco)
    obj = obj[obj.iscrowd == 0].drop(columns='iscrowd').reset_index(drop=True)
    res = pd.read_csv(os.path.join(PRED, 'results.csv'))
    complete = {(r.model_tag, r.condition) for r in res.itertuples() if r.n_images == 1000
                and os.path.exists(os.path.join(PRED, 'detections', f'{r.model_tag}__{r.condition}.json'))}

    sharp = run_match(coco, 'none', 'sharp', SHARP_DETS).rename(columns={
        'detected': 'sharp_detected', 'matched_iou': 'sharp_iou', 'matched_confidence': 'sharp_confidence',
        'best_conf_iou50': 'sharp_best_conf'})
    obj = obj.merge(sharp, on='annotation_id', how='left', validate='1:1')

    checks, parts = [], []
    for L in LENGTHS:
        for ang in ANGLES:
            c = cond_name(ang, L)
            blur = None
            for tag in TAGS:
                if (tag, c) not in complete:
                    continue
                m = run_match(coco, tag, c, os.path.join(PRED, 'detections', f'{tag}__{c}.json'))
                pi = pd.read_csv(os.path.join(PRED, 'per_image', f'{tag}__{c}.csv'))
                rr = res[(res.model_tag == tag) & (res.condition == c)].iloc[0]
                checks.append(dict(model_tag=tag, condition=c, sum_detected=int(m.detected.sum()),
                                   results_tp=int(rr.tp), per_image_tp=int(pi.tp_c25.sum()),
                                   n_objects=len(m), results_n_gt=int(rr.n_gt)))
                d = obj.merge(m, on='annotation_id', how='left', validate='1:1')
                d = d.merge(pi[['image_id', 'psnr', 'ssim', 'lpips']].rename(columns={
                    'psnr': 'image_psnr', 'ssim': 'image_ssim', 'lpips': 'image_lpips'}), on='image_id', how='left')
                d.insert(0, 'method', tag)
                d.insert(1, 'condition', c)
                d.insert(2, 'blur_angle', ang)
                d.insert(3, 'blur_length', L)
                if tag == 'none':
                    blur = d[['annotation_id', 'detected', 'matched_confidence', 'best_conf_iou50']].rename(
                        columns={'detected': 'blur_detected', 'matched_confidence': 'blur_confidence',
                                 'best_conf_iou50': 'blur_best_conf'})
                parts.append((tag, c, d))
            # attach blurred-input outcome to every row of this condition
            for i, (tag, cc, d) in enumerate(parts):
                if cc != c:
                    continue
                if blur is None:
                    d['blur_detected'] = np.nan
                    d['blur_confidence'] = np.nan
                    d['blur_best_conf'] = np.nan
                elif 'blur_detected' not in d:
                    d = d.merge(blur, on='annotation_id', how='left', validate='1:1')
                parts[i] = (tag, cc, d)

    rows = []
    for tag, c, d in parts:
        d = d.copy()
        if tag == 'none':
            d['restored_detected'] = np.nan
            d['transition'] = ''
            s, b = d.sharp_detected, d.detected
            d['blur_effect'] = np.select([(s == 1) & (b == 1), (s == 1) & (b == 0), (s == 0) & (b == 1)],
                                         ['kept', 'lost_by_blur', 'gained_by_blur'], 'never_detected')
        else:
            d['restored_detected'] = d.detected
            b, r = d.blur_detected, d.detected
            d['transition'] = np.where(b.isna(), '', np.select(
                [(b == 1) & (r == 1), (b == 0) & (r == 1), (b == 1) & (r == 0)],
                ['Maintained', 'Recovered', 'Lost'], 'Failed'))
            d['blur_effect'] = ''
        rows.append(d)
    if not rows:
        print('no complete runs yet')
        return
    df = pd.concat(rows, ignore_index=True)
    df['rbl'] = rbl(df.blur_length, df.blur_angle, df.bbox_width, df.bbox_height)
    df['rbl_x'] = df.blur_length / df.bbox_width
    df['rbl_y'] = df.blur_length / df.bbox_height
    df['log2_rbl'] = np.log2(df.rbl)
    df['log2_area'] = np.log2(df.annotation_area.clip(lower=1))
    lead = ['method', 'condition', 'blur_angle', 'blur_length', 'image_id', 'annotation_id', 'category_id',
            'category_name', 'image_width', 'image_height', 'bbox_x', 'bbox_y', 'bbox_width', 'bbox_height',
            'bbox_area', 'annotation_area', 'log2_area', 'aspect_ratio', 'log_aspect_ratio', 'aspect_ratio_group',
            'object_size_group', 'rbl', 'rbl_x', 'rbl_y', 'log2_rbl', 'detected', 'matched_iou',
            'matched_confidence', 'best_conf_iou50', 'sharp_detected', 'sharp_iou', 'sharp_confidence',
            'sharp_best_conf', 'blur_detected', 'blur_confidence', 'blur_best_conf', 'restored_detected',
            'transition', 'blur_effect', 'image_psnr', 'image_ssim', 'image_lpips']
    df = df[lead]
    df.to_csv(os.path.join(OL, 'object_level.csv'), index=False, float_format='%.6g')

    ck = pd.DataFrame(checks)
    ck['ok'] = (ck.sum_detected == ck.results_tp) & (ck.sum_detected == ck.per_image_tp) & \
               (ck.n_objects == ck.results_n_gt)
    sharp_ok = int(obj.sharp_detected.sum())
    r1 = pd.read_csv(os.path.join(os.path.dirname(OUT), 'eval', 'results.csv'))
    r1 = r1[(r1.model_tag == 'none') & (r1.condition == 'sharp')].iloc[0]  # RQ1 sharp row
    ck = pd.concat([pd.DataFrame([dict(model_tag='none', condition='sharp', sum_detected=sharp_ok,
                                       results_tp=int(r1.tp), per_image_tp=np.nan, n_objects=len(obj),
                                       results_n_gt=int(r1.n_gt),
                                       ok=sharp_ok == int(r1.tp) and len(obj) == int(r1.n_gt))]), ck])
    ck.to_csv(os.path.join(OL, 'consistency_check.csv'), index=False)
    print(ck.to_string(index=False))
    print(f'object_level.csv: {len(df)} rows, {df.annotation_id.nunique()} objects, '
          f'{df.groupby(["method", "condition"]).ngroups} runs; all checks ok = {bool(ck.ok.all())}')
    if not ck.ok.all():
        sys.exit('CONSISTENCY CHECK FAILED')


if __name__ == '__main__':
    main()
