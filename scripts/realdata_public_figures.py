"""Privacy copies of the real-photo figures (scripts/realdata_eval.py) for the public repository.

The repository is public, and the real photos show identifiable people (the photographed person and bystanders)
and readable licence plates. This script writes copies of every figure in which those regions are pixelated. It does
not change the experiment: the photos, inputs/, figures/ and every CSV stay as they are.

1. Regions -> experiments/realdata/face_regions.json
   YuNet face detector (OpenCV zoo face_detection_yunet_2023mar.onnx, score >= 0.5) on the 1280 px inputs. Every
   detection was checked by eye: REVIEW keeps it or rejects it with a reason (signal lights, crossed arms, a dog,
   a cat). Faces and heads it missed (small bystanders, people facing away or half hidden) and licence plates were
   marked by hand (MANUAL). A detection that REVIEW does not list is kept (never dropped silently) and flagged.
   Coordinates are stored as fractions of the image, so the same regions apply to the 640 px images.
2. Reproduction check: the restorations and YOLO detections are recomputed with the code of realdata_eval.py.
   Every detection must equal detections.csv and every figure composed without pixelation must be pixel-identical
   to experiments/realdata/figures/, so the public copies show exactly the experiment outputs. Any mismatch stops
   the script before a public figure is written.
3. Public figures -> experiments/realdata/figures_public/<size>/<backbone>/ (same file names as figures/)
   Each panel image is pixelated after detection and before the boxes are drawn: boxes and confidences are those of
   the unmodified images. Pixelation = mean colour over blocks of about 1/6 of the region's longer side (>= 3 px).
   Nothing else is changed (no sharpening, no other editing). Check log: public_figures_check.json.

Usage: python scripts/realdata_public_figures.py
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from realdata_eval import (BB_NAME, COND_TITLE, COND_TITLE_SHARP, CONDS, WEIGHTS, YOLO_ARGS, Deblurrer, draw,  # noqa
                           header, row_figure, set_seed, summary_line)

R = os.path.join(ROOT, 'experiments', 'realdata')
FACE_MODEL = os.path.join(ROOT, 'weights', 'face', 'face_detection_yunet_2023mar.onnx')
YUNET = dict(score_threshold=0.5, nms_threshold=0.3, top_k=5000)
AUTO_MARGIN = dict(x=0.30, top=0.35, bottom=0.20)  # YuNet boxes are tight; widen to cover hairline, ears and chin
NOTE = 'public copy: faces/heads and licence plates pixelated after detection; boxes and confidences are from the ' \
       'unmodified images'

# Reviewed YuNet detections on the 1280 px inputs: (x, y, w, h) as detected, keep?, reason
REVIEW = {
    'blur__DSC04038': [((541, 123, 194, 217), True, 'photographed person')],
    'blur__DSC04052': [((141, 698, 20, 25), True, 'bystander, left'),
                       ((486, 556, 95, 134), True, 'photographed person (profile)'),
                       ((498, 884, 158, 176), False, 'crossed arms, not a face'),
                       ((23, 6, 202, 214), False, 'level-crossing signal lights, not a face')],
    'blur__DSC04056': [((475, 606, 63, 111), True, 'photographed person (profile)'),
                       ((483, 872, 75, 102), False, 'crossed arms, not a face')],
    'blur__DSC04122': [((368, 535, 143, 185), True, 'photographed person')],
    'blur__DSC04127': [((559, 199, 138, 171), True, 'photographed person')],
    'blur__DSC04128': [((539, 205, 131, 171), True, 'photographed person')],
    'sharp__DSC01087': [((840, 360, 199, 214), False, 'dog, not a person')],
    'sharp__DSC04013': [((491, 307, 38, 46), False, 'height-limit sign, not a face'),
                        ((665, 204, 38, 44), False, 'signal light, not a face')],
    'sharp__DSC04036': [((1040, 539, 11, 14), True, 'pedestrian'), ((628, 493, 21, 27), True, 'level-crossing worker'),
                        ((1050, 545, 11, 14), True, 'pedestrian')],
    'sharp__iPhone_IMG_4156': [((263, 307, 306, 344), False, 'cat, not a person')],
    'sharp__iPhone_IMG_8082': [((467, 371, 115, 152), True, 'photographed person')],
}
# Regions marked by hand on the 1280 px inputs: (x1, y1, x2, y2), kind, note
MANUAL = {
    'blur__DSC04038': [((158, 300, 262, 392), 'person', 'person seen through the train window (motion-blurred)')],
    'blur__DSC04052': [((0, 740, 42, 802), 'head', 'two pedestrians at the left edge')],
    'blur__DSC04081': [((458, 468, 550, 576), 'head', 'level-crossing worker (head turned away, partly hidden)')],
    'blur__DSC04122': [((156, 724, 196, 792), 'head', 'level-crossing worker behind the signal post'),
                       ((913, 806, 950, 842), 'head', 'distant pedestrian, right'),
                       ((933, 774, 961, 802), 'head', 'possible distant pedestrian, right edge')],
    'blur__DSC04127': [((178, 434, 218, 494), 'head', 'person behind the sign post (mostly hidden)')],
    'blur__DSC04128': [((163, 440, 208, 498), 'head', 'person behind the sign post (mostly hidden)')],
    'sharp__DSC04013': [((90, 710, 142, 762), 'head', 'pedestrian, back to the camera'),
                        ((130, 693, 186, 740), 'head', 'pedestrian and level-crossing worker'),
                        ((819, 708, 871, 761), 'head', 'pedestrian, back to the camera'),
                        ((854, 737, 895, 784), 'head', 'pedestrian'),
                        ((503, 839, 599, 873), 'plate', 'licence plate')],
    'sharp__DSC04036': [((602, 460, 672, 534), 'head', 'level-crossing worker'),
                        ((832, 466, 862, 498), 'head', 'distant pedestrian'),
                        ((870, 464, 906, 494), 'head', 'distant pedestrians'),
                        ((858, 500, 884, 526), 'head', 'distant pedestrian'),
                        ((863, 520, 886, 544), 'head', 'distant pedestrian'),
                        ((916, 524, 938, 546), 'head', 'distant pedestrian'),
                        ((990, 450, 1019, 480), 'head', 'distant motorcyclist'),
                        ((1011, 457, 1031, 486), 'head', 'distant pedestrian'),
                        ((967, 525, 996, 554), 'head', 'pedestrian, back to the camera'),
                        ((1016, 520, 1070, 568), 'head', 'two pedestrians'),
                        ((1053, 533, 1084, 590), 'head', 'pedestrian'),
                        ((1088, 553, 1139, 603), 'head', 'pedestrian, back to the camera'),
                        ((1236, 564, 1280, 610), 'head', 'pedestrian, back to the camera'),
                        ((754, 674, 839, 703), 'plate', 'licence plate'),
                        ((918, 476, 950, 496), 'plate', 'licence plate of a distant car')],
}


def iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def build_regions(inputs1280):
    det = cv2.FaceDetectorYN.create(FACE_MODEL, '', (320, 320), **YUNET)
    out, flags = {}, []
    for name, rgb in inputs1280.items():
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        H, W = bgr.shape[:2]
        det.setInputSize((W, H))
        _, f = det.detect(bgr)
        found = [] if f is None else [[float(v) for v in r[:4]] + [float(r[14])] for r in f]
        rev = REVIEW.get(name, [])
        auto, regions, matched = [], [], set()
        for x, y, w, h, s in found:
            best = max(range(len(rev)), key=lambda i: iou_xywh((x, y, w, h), rev[i][0]), default=None)
            if best is not None and iou_xywh((x, y, w, h), rev[best][0]) >= 0.8:
                keep, why = rev[best][1], rev[best][2]
                matched.add(best)
            else:
                keep, why = True, 'not reviewed: kept to be safe'
                flags.append(f'{name}: unreviewed face detection {x:.0f},{y:.0f},{w:.0f},{h:.0f} kept')
            auto.append(dict(xywh=[round(v, 1) for v in (x, y, w, h)], score=round(s, 3), keep=keep, note=why))
            if keep:
                regions.append(dict(source='auto', kind='face', note=why,
                                    xyxy=[x - AUTO_MARGIN['x'] * w, y - AUTO_MARGIN['top'] * h,
                                          x + w + AUTO_MARGIN['x'] * w, y + h + AUTO_MARGIN['bottom'] * h]))
        flags += [f'{name}: reviewed detection {rev[i][0]} not found this time' for i in range(len(rev))
                  if i not in matched]
        for xyxy, kind, note in MANUAL.get(name, []):
            regions.append(dict(source='manual', kind=kind, note=note, xyxy=list(xyxy)))
        for r in regions:
            x1, y1, x2, y2 = r['xyxy']
            r['xyxy_1280'] = [round(max(0, x1), 1), round(max(0, y1), 1), round(min(W, x2), 1), round(min(H, y2), 1)]
            r['xyxy_frac'] = [round(max(0, x1) / W, 5), round(max(0, y1) / H, 5), round(min(W, x2) / W, 5),
                              round(min(H, y2) / H, 5)]
            del r['xyxy']
        out[name] = dict(w=W, h=H, yunet=auto, regions=regions)
    return out, flags


def pixelate(rgb, regions):
    img = rgb.copy()
    H, W = img.shape[:2]
    for r in regions:
        fx1, fy1, fx2, fy2 = r['xyxy_frac']
        x1, y1 = max(0, math.floor(fx1 * W)), max(0, math.floor(fy1 * H))
        x2, y2 = min(W, math.ceil(fx2 * W)), min(H, math.ceil(fy2 * H))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        b = max(3, math.ceil(max(x2 - x1, y2 - y1) / 6))
        roi = img[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, math.ceil((x2 - x1) / b)), max(1, math.ceil((y2 - y1) / b))),
                           interpolation=cv2.INTER_AREA)
        img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return img


def row_figure_note(panels, title, note):
    """row_figure of realdata_eval with one more line (the privacy note) in the title bar"""
    fig = row_figure(panels, title)
    base = max(0.45, panels[0][0].shape[1] / 1300)
    old = header(fig.shape[1], [(title, True)], base=base).shape[0]
    return np.vstack([header(fig.shape[1], [(title, True), (note, False)], base=base), fig[old:]])


def compose(ph, L, bb, outs, det_of, crop, mask=None, note=None):
    keys = [(ph['photo'], ph['set'], L, 'none', 'none')] + [(ph['photo'], ph['set'], L, bb, c) for c in CONDS[1:]]
    kind = {'main': 'blurred train photo, main analysis', 'aux': 'blurred train photo, auxiliary',
            'unplanned': 'blurred train photo, not in the planned list', 'sharp': 'sharp control'}[ph['group']]
    title = (f"{ph['file']} ({kind}), long side {L} px, {BB_NAME[bb]} | YOLO11n conf>=0.25 "
             f"| blue = train, orange = person, grey = other")
    img = {k: (outs[k] if mask is None else pixelate(outs[k], mask)) for k in keys}
    labels = COND_TITLE if ph['set'] == 'blur' else COND_TITLE_SHARP
    panels = [(draw(img[k], det_of[k]), [(labels[c], True), (summary_line(det_of[k]), False)])
              for k, c in zip(keys, CONDS)]
    cx1, cy1, cx2, cy2 = crop
    s = 640 / max(cx2 - cx1, cy2 - cy1)
    cp = []
    for k, c in zip(keys, CONDS):
        sub = img[k][cy1:cy2, cx1:cx2]
        big = cv2.resize(sub, (round(sub.shape[1] * s), round(sub.shape[0] * s)),
                         interpolation=cv2.INTER_NEAREST) if s > 1 else sub
        cp.append((draw(big, det_of[k], scale=max(s, 1.0), offset=(cx1, cy1)),
                   [(labels[c], True), (summary_line(det_of[k]), False)]))
    ctitle = title + f' | crop x{max(s, 1.0):.1f} (nearest neighbour)'
    if note is None:
        return row_figure(panels, title), row_figure(cp, ctitle)
    return row_figure_note(panels, title, note), row_figure_note(cp, ctitle, note)


def main():
    t0 = time.time()
    set_seed(0)
    meta = pd.read_csv(os.path.join(R, 'inputs.csv'))
    sizes = sorted(meta['size'].unique())
    photos = meta.drop_duplicates(['photo', 'set'])[['photo', 'set', 'group', 'file']].to_dict('records')
    inputs = {}
    for ph in photos:
        for L in sizes:
            p = os.path.join(R, 'inputs', str(L), f"{ph['set']}__{ph['photo']}.png")
            inputs[(ph['photo'], ph['set'], L)] = np.ascontiguousarray(cv2.imread(p)[:, :, ::-1])

    # 1. regions
    regions, flags = build_regions({f"{s}__{p}": x for (p, s, L), x in inputs.items() if L == 1280})
    json.dump(dict(purpose='regions pixelated in the public copies of the real-photo figures (faces/heads of every '
                           'visible person, licence plates); the experiment itself used the unmodified images',
                   reference='experiments/realdata/inputs/1280; xyxy_frac = fraction of width/height, applied to '
                             'every size',
                   face_detector=dict(model='weights/face/face_detection_yunet_2023mar.onnx (OpenCV zoo)', **YUNET),
                   auto_margin=AUTO_MARGIN, manual='marked by hand after viewing every photo', flags=flags,
                   photos=regions), open(os.path.join(R, 'face_regions.json'), 'w'), indent=1)
    n_auto = sum(len(v['yunet']) for v in regions.values())
    n_keep = sum(a['keep'] for v in regions.values() for a in v['yunet'])
    n_man = sum(r['source'] == 'manual' for v in regions.values() for r in v['regions'])
    print(f'regions: YuNet {n_auto} detections ({n_keep} kept, {n_auto - n_keep} rejected), {n_man} manual; '
          f'flags: {flags or "none"}')

    # 2. recompute restorations and detections exactly as realdata_eval.py
    outs = {(p, s, L, 'none', 'none'): x for (p, s, L), x in inputs.items()}
    for bb in ('mob', 'inc'):
        model = Deblurrer(*WEIGHTS[bb])
        for ph in photos:
            for L in sizes:
                for c in CONDS[1:]:
                    outs[(ph['photo'], ph['set'], L, bb, c)] = model.pipeline(inputs[(ph['photo'], ph['set'], L)], c)[0]
        del model
        torch.cuda.empty_cache()
    from ultralytics import YOLO
    yolo = YOLO(os.path.join(ROOT, 'weights', 'yolo11n.pt'))
    det_of = {}
    for key, img in outs.items():
        r = yolo.predict(np.ascontiguousarray(img[:, :, ::-1]), verbose=False, **YOLO_ARGS)[0]
        b = r.boxes
        det_of[key] = [dict(cls=yolo.names[int(c)], conf=float(s), xyxy=[float(v) for v in xy])
                       for xy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())]
    ref = pd.read_csv(os.path.join(R, 'detections.csv'))
    det_bad = 0
    for key, dd in det_of.items():
        p, s, L, bb, c = key
        q = ref[(ref.photo == p) & (ref.set == s) & (ref['size'] == L) & (ref.backbone == bb) & (ref.condition == c)]
        new = [(d['cls'], round(d['conf'], 4), *[round(v, 1) for v in d['xyxy']]) for d in dd]
        old = list(q[['cls', 'conf', 'x1', 'y1', 'x2', 'y2']].itertuples(index=False, name=None))
        if new != old:
            det_bad += 1
            print('detection mismatch', key, len(new), len(old))
    crops = pd.read_csv(os.path.join(R, 'crop_regions.csv'))
    fig_same, fig_total, fig_diff = 0, 0, []
    for ph in photos:
        for L in sizes:
            cr = crops[(crops.photo == ph['photo']) & (crops.set == ph['set']) & (crops['size'] == L)].iloc[0]
            crop = (int(cr.x1), int(cr.y1), int(cr.x2), int(cr.y2))
            for bb in ('mob', 'inc'):
                for fig, suf in zip(compose(ph, L, bb, outs, det_of, crop), ('row', 'crop')):
                    f = f"{L}/{bb}/{ph['set']}__{ph['photo']}_{suf}.png"
                    old = cv2.imread(os.path.join(R, 'figures', f))
                    fig_total += 1
                    if old is not None and old.shape == fig.shape and np.array_equal(old, fig):
                        fig_same += 1
                    else:
                        fig_diff.append(f)
    print(f'reproduction: detections {len(det_of) - det_bad}/{len(det_of)} equal to detections.csv; '
          f'figures {fig_same}/{fig_total} pixel-identical to figures/')
    if det_bad or fig_diff:
        raise SystemExit(f'reproduction failed ({det_bad} detection sets, figures: {fig_diff[:5]}); '
                         'no public figure written')

    # 3. public copies
    n_written = 0
    for ph in photos:
        reg = regions[f"{ph['set']}__{ph['photo']}"]['regions']
        for L in sizes:
            cr = crops[(crops.photo == ph['photo']) & (crops.set == ph['set']) & (crops['size'] == L)].iloc[0]
            crop = (int(cr.x1), int(cr.y1), int(cr.x2), int(cr.y2))
            for bb in ('mob', 'inc'):
                d = os.path.join(R, 'figures_public', str(L), bb)
                os.makedirs(d, exist_ok=True)
                for fig, suf in zip(compose(ph, L, bb, outs, det_of, crop, mask=reg, note=NOTE), ('row', 'crop')):
                    cv2.imwrite(os.path.join(d, f"{ph['set']}__{ph['photo']}_{suf}.png"), fig,
                                [cv2.IMWRITE_PNG_COMPRESSION, 9])
                    n_written += 1
    json.dump(dict(date=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0, 1),
                   detections_equal=f'{len(det_of) - det_bad}/{len(det_of)}',
                   figures_pixel_identical=f'{fig_same}/{fig_total}', public_figures_written=n_written,
                   yunet_detections=n_auto, yunet_kept=n_keep, manual_regions=n_man, flags=flags, note=NOTE),
              open(os.path.join(R, 'public_figures_check.json'), 'w'), indent=1)
    print(f'{n_written} public figures -> {os.path.join(R, "figures_public")} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
