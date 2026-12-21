"""Shared definitions for research question 3 (RQ3: object aspect ratio x motion-blur direction), 2026-12-20.

Conventions (used by every rq3_* script)
  * Image coordinates: x to the right (columns), y DOWN (rows), origin at the top-left pixel.
  * Blur angle theta (degrees): direction of the blur line in image coordinates, measured from +x toward +y.
      0   = horizontal  ( - )
      45  = from top-left to bottom-right  ( \\ on screen)
      90  = vertical    ( | )
      135 = from top-right to bottom-left  ( / on screen)
    This is exactly scripts/blur_kernels.linear_kernel(length, angle) (point = t cos(theta) + i t sin(theta),
    real part -> column, imaginary part -> row). A line blur is symmetric, so theta and theta+180 are the same.
  * Blur length L (px): a horizontal line of length L covers exactly L pixels (endpoints at +-(L-1)/2),
    the same definition as questions 1/2; the diagonal line has the same Euclidean length (not sqrt(2) L).
  * Aspect ratio AR = bbox_width / bbox_height of the COCO GT box (original image pixels; the blur is applied
    at the same original resolution, so L, W and H share one coordinate system).
  * Object detected (analysis threshold): a non-crowd GT is detected when COCOeval's own matching at IoU 0.5
    (same class, one-to-one, greedy by score, crowd regions ignored) assigns it a prediction with score >= 0.25.
    This equals the TP counting of recall_c025 in scripts/evaluate.py (checked in rq3_object_level.py).
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'rq3')
ANN = os.path.join(ROOT, 'experiments/data/annotations/instances_eval1000.json')
DATA = os.path.join(ROOT, 'experiments/data/eval1000')
SHARP_DETS = os.path.join(ROOT, 'experiments/eval/detections/none__sharp.json')  # RQ1 run, reused
PRED = os.path.join(OUT, 'predictions')

ANGLES = [0, 45, 90, 135]
LENGTHS = [11, 21, 31]
METHODS = [('none', 'Blurred (no restoration)'), ('v2_mobilenet', 'DeblurGAN-v2 MobileNet'),
           ('v2_inception', 'DeblurGAN-v2 Inception')]
CONF = 0.25
IOU = 0.5

AR_GROUPS = ['extreme_vertical', 'vertical', 'square', 'horizontal', 'extreme_horizontal']
AR_LABEL = {'extreme_vertical': 'Extreme vertical (AR<=0.5)', 'vertical': 'Vertical (0.5<AR<0.8)',
            'square': 'Square-like (0.8<=AR<=1.25)', 'horizontal': 'Horizontal (1.25<AR<2)',
            'extreme_horizontal': 'Extreme horizontal (AR>=2)'}
AR_SHORT = {'extreme_vertical': 'Ext. vertical', 'vertical': 'Vertical', 'square': 'Square-like',
            'horizontal': 'Horizontal', 'extreme_horizontal': 'Ext. horizontal'}
SIZE_GROUPS = ['small', 'medium', 'large']

# one colour system for every RQ3 figure: colour = blur direction; methods are separated by position / panels
ANGLE_COLOR = {0: '#257de0', 45: '#00b894', 90: '#f47230', 135: '#9b59b6'}
ANGLE_NAME = {0: '0° horizontal', 45: '45° (\\)', 90: '90° vertical', 135: '135° (/)'}
SHARP_COLOR = '#555555'
INK, INK2, GRID = '#1a1a1a', '#666666', '#e6e6e6'


def cond_name(angle, length):
    return f'dir_a{int(angle):03d}_l{int(length)}'


def ar_group(ar):
    if ar <= 0.5:
        return 'extreme_vertical'
    if ar < 0.8:
        return 'vertical'
    if ar <= 1.25:
        return 'square'
    if ar < 2.0:
        return 'horizontal'
    return 'extreme_horizontal'


def size_group(area):
    """COCO area ranges, on the annotation (segmentation) area as COCOeval does."""
    return 'small' if area < 32 ** 2 else ('medium' if area < 96 ** 2 else 'large')


def rbl(length, angle_deg, w, h):
    """Relative blur length proposed in this project (not an established metric):
    RBL(theta) = L * sqrt((cos theta / W)^2 + (sin theta / H)^2); theta in radians inside."""
    t = np.radians(angle_deg)
    return length * np.sqrt((np.cos(t) / w) ** 2 + (np.sin(t) / h) ** 2)


def load_coco():
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(ANN)


def objects_table(coco):
    """All annotations of the 1000 eval images (crowd included, flagged) as a pandas DataFrame."""
    import pandas as pd
    cats = {c['id']: c['name'] for c in coco.loadCats(coco.getCatIds())}
    rows = []
    for a in coco.loadAnns(coco.getAnnIds()):
        im = coco.imgs[a['image_id']]
        x, y, w, h = a['bbox']
        ar = w / h if h > 0 else float('nan')
        rows.append(dict(image_id=a['image_id'], annotation_id=a['id'], category_id=a['category_id'],
                         category_name=cats[a['category_id']], image_width=im['width'], image_height=im['height'],
                         bbox_x=x, bbox_y=y, bbox_width=w, bbox_height=h, bbox_area=w * h,
                         annotation_area=a['area'], aspect_ratio=ar,
                         log_aspect_ratio=math.log2(ar) if ar > 0 else float('nan'),
                         object_size_group=size_group(a['area']),
                         aspect_ratio_group=ar_group(ar) if ar == ar else '', iscrowd=int(a['iscrowd'])))
    return pd.DataFrame(rows).sort_values(['image_id', 'annotation_id']).reset_index(drop=True)


def _iou_xywh(g, d):
    """g: (n,4), d: (m,4) xywh -> (n,m) IoU (plain IoU; used only for non-crowd GTs)."""
    gx1, gy1, gx2, gy2 = g[:, 0:1], g[:, 1:2], g[:, 0:1] + g[:, 2:3], g[:, 1:2] + g[:, 3:4]
    dx1, dy1, dx2, dy2 = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    iw = np.clip(np.minimum(gx2, dx2) - np.maximum(gx1, dx1), 0, None)
    ih = np.clip(np.minimum(gy2, dy2) - np.maximum(gy1, dy1), 0, None)
    inter = iw * ih
    union = g[:, 2:3] * g[:, 3:4] + d[:, 2] * d[:, 3] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_objects(coco, dets, img_ids=None, conf=CONF, iou_thr=IOU):
    """Per non-crowd GT: detected / matched_iou / matched_confidence from COCOeval matching (score >= conf,
    IoU >= iou_thr, area 'all', max 100 dets per image and class), plus best_conf_iou50: the highest score of
    ANY same-class prediction (all saved predictions, score >= 0.001) with IoU >= iou_thr, not one-to-one
    (a continuous 'how close to detection' signal for the confidence analysis). Returns dict ann_id -> tuple."""
    from pycocotools.cocoeval import COCOeval
    img_ids = img_ids or sorted(coco.getImgIds())
    keep = [d for d in dets if d['score'] >= conf]
    out = {}
    if keep:
        with contextlib.redirect_stdout(io.StringIO()):
            dt = coco.loadRes(keep)
            ev = COCOeval(coco, dt, 'bbox')
            ev.params.imgIds = img_ids
            ev.params.iouThrs = np.array([iou_thr])
            ev.params.areaRng = [[0, 1e10]]
            ev.params.areaRngLbl = ['all']
            ev.params.maxDets = [100]
            ev.evaluate()
        for e in ev.evalImgs:
            if e is None:
                continue
            for gid, gm, gi in zip(e['gtIds'], e['gtMatches'][0], e['gtIgnore']):
                if gi:
                    continue
                if gm > 0:
                    d = dt.anns[int(gm)]
                    g = coco.anns[gid]
                    iou = float(_iou_xywh(np.array([g['bbox']], float), np.array([d['bbox']], float))[0, 0])
                    out[gid] = (1, iou, float(d['score']))
                else:
                    out[gid] = (0, float('nan'), float('nan'))
    # best same-class score at IoU >= thr among all predictions
    by_img = {}
    for d in dets:
        by_img.setdefault((d['image_id'], d['category_id']), []).append(d)
    best = {}
    for iid in img_ids:
        for a in coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=False)):
            ds = by_img.get((iid, a['category_id']), [])
            b = 0.0
            if ds:
                ious = _iou_xywh(np.array([a['bbox']], float), np.array([d['bbox'] for d in ds], float))[0]
                sc = np.array([d['score'] for d in ds])
                m = ious >= iou_thr
                b = float(sc[m].max()) if m.any() else 0.0
            best[a['id']] = b
    res = {}
    for aid, b in best.items():
        det, iou, sc = out.get(aid, (0, float('nan'), float('nan')))
        res[aid] = (det, iou, sc, b)
    return res


def load_dets(path):
    return json.load(open(path))


def savefig(fig, path_noext):
    os.makedirs(os.path.dirname(path_noext), exist_ok=True)
    fig.savefig(path_noext + '.png', dpi=200, facecolor='white')
    fig.savefig(path_noext + '.svg', facecolor='white')


def style(ax, title=None):
    if title:
        ax.set_title(title, color=INK, loc='left', fontsize=11)
    ax.grid(True, axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)
