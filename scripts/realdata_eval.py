"""Real-photo check of the synthetic finding "DeblurGAN-v2 restores horizontal blur better than vertical blur
(and the gap flips when the input is rotated 90 deg)". Inference only, no training.

Data: realdata/A_train__*.jpg (7 photos, real motion blur of a train passing horizontally) and
realdata/E_sharp__*.jpg (7 sharp controls). The main-analysis set (4 photos with the clearest blur direction) was
fixed by the user before any result was seen: DSC04038, DSC04056, DSC04127, DSC04128.

For each photo, input size (long side 640 = main, 1280 = auxiliary), backbone (MobileNet, Inception):
  none      no restoration
  standard  G(x)                 the train's horizontal blur reaches the generator as horizontal blur
  rot90     R^-1 G R x           the same blur reaches the generator as vertical blur
  tta       (G(x) + R^-1 G R x)/2  float average before the single 8-bit rounding (RQ4 code path)
The restorations are exactly scripts/evaluate.py Deblurrer.pipeline (the RQ4 code). YOLO11n always sees the upright
image: imgsz 640, conf 0.25, NMS IoU 0.7, max_det 300 (same detector settings as every experiment of the project).

Outputs (experiments/realdata/): inputs/<size>/*.png (resized inputs, lossless), detections.csv, per_image.csv,
summary_blur.csv, summary_sharp.csv, sharp_matching.csv, figures/<size>/<backbone>/*_row.png and *_crop.png,
run_info.json. Every photo is processed and saved; nothing is selected.

Usage: python scripts/realdata_eval.py [--data realdata] [--out experiments/realdata]
"""
import argparse
import glob
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from evaluate import Deblurrer, set_seed  # noqa: E402

MAIN4 = ['DSC04038', 'DSC04056', 'DSC04127', 'DSC04128']  # fixed by the user before results
AUX3 = ['DSC04052', 'DSC04081', 'DSC04122']
WEIGHTS = {'mob': ('fpn_mobilenet', 'weights/fpn_mobilenet.h5'), 'inc': ('fpn_inception', 'weights/fpn_inception.h5')}
BB_NAME = {'mob': 'MobileNet', 'inc': 'Inception'}
CONDS = ['none', 'standard', 'rot90', 'tta']
COND_TITLE = {'none': 'input (no restoration)', 'standard': 'restored as is (blur horizontal to G)',
              'rot90': 'rotate 90, restore, rotate back (blur vertical to G)', 'tta': 'TTA: mean of the two restorations'}
COND_TITLE_SHARP = {'none': 'input (sharp, no restoration)', 'standard': 'restored as is',
                    'rot90': 'rotate 90, restore, rotate back', 'tta': 'TTA: mean of the two restorations'}
YOLO_ARGS = dict(imgsz=640, conf=0.25, iou=0.7, max_det=300)
# BGR drawing colours: train = blue, person = orange, other classes = grey
COL = {'train': (224, 125, 37), 'person': (34, 114, 244), 'other': (150, 150, 150)}


def photo_id(path):
    return os.path.splitext(os.path.basename(path))[0].split('__', 1)[-1]


def load_upright(path):
    """RGB uint8, EXIF orientation applied (camera JPGs can store the pixels rotated)."""
    im = Image.open(path)
    tag = im.getexif().get(0x0112, 1)
    im = ImageOps.exif_transpose(im).convert('RGB')
    return np.asarray(im).copy(), int(tag)


def resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img.copy(), False  # never upscale
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), True


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(ref, new, thr=0.5):
    """greedy same-class matching (highest confidence first), IoU >= thr -> (n_kept, n_lost, n_new, conf pairs)"""
    used, pairs = set(), []
    for r in sorted(ref, key=lambda d: -d['conf']):
        best, bj = thr, None
        for j, d in enumerate(new):
            if j in used or d['cls'] != r['cls']:
                continue
            v = iou(r['xyxy'], d['xyxy'])
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
            pairs.append((r['conf'], new[bj]['conf']))
    return len(pairs), len(ref) - len(pairs), len(new) - len(used), pairs


def draw(img_rgb, dets, scale=1.0, offset=(0, 0)):
    """boxes on a BGR copy; train / person / other colours; label = class + confidence"""
    out = np.ascontiguousarray(img_rgb[:, :, ::-1]).copy()
    th = max(1, round(out.shape[1] / 320))
    fs = max(0.4, out.shape[1] / 1400)
    for d in sorted(dets, key=lambda d: d['cls'] == 'train'):  # train boxes on top
        x1, y1, x2, y2 = [(v - o) * scale for v, o in zip(d['xyxy'], offset * 2)]
        c = COL.get(d['cls'], COL['other'])
        t = th + 1 if d['cls'] in ('train', 'person') else th
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), c, t)
        lab = f"{d['cls']} {d['conf']:.2f}"
        (tw, tht), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = int(y1) - 3 if y1 - tht - 6 > 0 else int(y1) + tht + 3
        cv2.rectangle(out, (int(x1), ty - tht - 3), (int(x1) + tw + 4, ty + 3), c, -1)
        cv2.putText(out, lab, (int(x1) + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def header(width, lines, h=None, base=None):
    """white bar with text lines; each line is shrunk if needed so it never runs past the right edge"""
    fs0 = base or max(0.45, width / 1300)
    lh = int(28 * fs0 / 0.5)
    h = h or lh * len(lines) + 10
    bar = np.full((h, width, 3), 255, np.uint8)
    for i, (txt, bold) in enumerate(lines):
        t = 2 if bold else 1
        tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs0, t)[0][0]
        fs = fs0 * min(1.0, (width - 12) / max(tw, 1))
        cv2.putText(bar, txt, (6, lh * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), t, cv2.LINE_AA)
    return bar


def row_figure(panels, title):
    """panels: [(bgr image, [header lines])] -> one horizontal strip with a title bar"""
    gap = 8
    hh = max(header(p.shape[1], ls).shape[0] for p, ls in panels)
    cols = [np.vstack([header(p.shape[1], ls, hh), p]) for p, ls in panels]
    H = max(c.shape[0] for c in cols)
    cols = [np.vstack([c, np.full((H - c.shape[0], c.shape[1], 3), 255, np.uint8)]) for c in cols]
    body = cols[0]
    for c in cols[1:]:
        body = np.hstack([body, np.full((H, gap, 3), 255, np.uint8), c])
    return np.vstack([header(body.shape[1], [(title, True)], base=max(0.45, panels[0][0].shape[1] / 1300)), body])


def summary_line(dets):
    tr = [d['conf'] for d in dets if d['cls'] == 'train']
    pe = [d['conf'] for d in dets if d['cls'] == 'person']
    return (f"train {max(tr):.2f}" if tr else 'train -') + '  ' + (f"person {max(pe):.2f}" if pe else 'person -') + \
        f'  n={len(dets)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'realdata'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'experiments', 'realdata'))
    ap.add_argument('--sizes', nargs='+', type=int, default=[640, 1280])
    a = ap.parse_args()
    t_start = time.time()
    set_seed(0)

    blur = sorted(glob.glob(os.path.join(a.data, 'A_train__*.jpg')))
    sharp = sorted(glob.glob(os.path.join(a.data, 'E_sharp__*.jpg')))
    if not blur:
        raise SystemExit(f'no A_train__*.jpg in {a.data}')
    ids = [photo_id(p) for p in blur]
    missing = [i for i in MAIN4 + AUX3 if i not in ids]
    extra = [i for i in ids if i not in MAIN4 + AUX3]
    print(f'{len(blur)} blurred, {len(sharp)} sharp photos; missing from the planned 7: {missing}; unplanned: {extra}')
    os.makedirs(a.out, exist_ok=True)
    lst = os.path.join(a.data, 'testset_list.csv')
    if os.path.exists(lst):
        pd.read_csv(lst).to_csv(os.path.join(a.out, 'testset_list.csv'), index=False)

    photos = []
    for p in blur:
        i = photo_id(p)
        photos.append(dict(path=p, file=os.path.basename(p), photo=i, set='blur',
                           group='main' if i in MAIN4 else ('aux' if i in AUX3 else 'unplanned')))
    for p in sharp:
        photos.append(dict(path=p, file=os.path.basename(p), photo=photo_id(p), set='sharp', group='sharp'))

    from ultralytics import YOLO
    yolo = YOLO(os.path.join(ROOT, 'weights', 'yolo11n.pt'))
    names = yolo.names

    def detect(img_rgb):
        r = yolo.predict(np.ascontiguousarray(img_rgb[:, :, ::-1]), verbose=False, **YOLO_ARGS)[0]
        b = r.boxes
        return [dict(cls=names[int(c)], conf=float(s), xyxy=[float(v) for v in xy])
                for xy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())]

    # ---- inputs
    inputs, meta = {}, []
    for ph in photos:
        img, tag = load_upright(ph['path'])
        for L in a.sizes:
            x, resized = resize_long(img, L)
            inputs[(ph['photo'], ph['set'], L)] = x
            d = os.path.join(a.out, 'inputs', str(L))
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"{ph['set']}__{ph['photo']}.png"), x[:, :, ::-1])
            meta.append(dict(photo=ph['photo'], set=ph['set'], group=ph['group'], file=ph['file'], exif_orientation=tag,
                             orig_h=img.shape[0], orig_w=img.shape[1], size=L, h=x.shape[0], w=x.shape[1],
                             downscaled=resized))
    pd.DataFrame(meta).to_csv(os.path.join(a.out, 'inputs.csv'), index=False)

    # ---- restore + detect
    outs, dets, rows = {}, [], []
    for ph in photos:
        for L in a.sizes:
            x = inputs[(ph['photo'], ph['set'], L)]
            outs[(ph['photo'], ph['set'], L, 'none', 'none')] = x
    timing = []
    for bb in ('mob', 'inc'):
        model = Deblurrer(*WEIGHTS[bb])
        for ph in photos:
            for L in a.sizes:
                x = inputs[(ph['photo'], ph['set'], L)]
                for c in CONDS[1:]:
                    y, fwd_ms, pipe_ms, n = model.pipeline(x, c)
                    outs[(ph['photo'], ph['set'], L, bb, c)] = y
                    timing.append(dict(backbone=bb, size=L, condition=c, photo=ph['photo'], fwd_ms=fwd_ms,
                                       pipeline_ms=pipe_ms, n_forward=n))
        del model
        torch.cuda.empty_cache()

    det_of = {}
    for key, img in outs.items():
        photo, st, L, bb, c = key
        dd = detect(img)
        det_of[key] = dd
        for d in dd:
            dets.append(dict(photo=photo, set=st, size=L, backbone=bb, condition=c, cls=d['cls'],
                             conf=round(d['conf'], 4), x1=round(d['xyxy'][0], 1), y1=round(d['xyxy'][1], 1),
                             x2=round(d['xyxy'][2], 1), y2=round(d['xyxy'][3], 1)))
    pd.DataFrame(dets).to_csv(os.path.join(a.out, 'detections.csv'), index=False)

    grp = {ph['photo'] + ph['set']: ph['group'] for ph in photos}
    for (photo, st, L, bb, c), dd in det_of.items():
        tr = [d['conf'] for d in dd if d['cls'] == 'train']
        pe = [d['conf'] for d in dd if d['cls'] == 'person']
        r = dict(photo=photo, set=st, group=grp[photo + st], size=L, backbone=bb, condition=c,
                 train_detected=int(bool(tr)), train_max_conf=round(max(tr), 4) if tr else 0.0, n_train=len(tr),
                 person_detected=int(bool(pe)), person_max_conf=round(max(pe), 4) if pe else 0.0, n_person=len(pe),
                 n_det=len(dd), mean_conf=round(float(np.mean([d['conf'] for d in dd])), 4) if dd else np.nan)
        if st == 'sharp' and c != 'none':
            r['psnr_vs_input'] = round(psnr(outs[(photo, st, L, bb, c)], outs[(photo, st, L, 'none', 'none')]), 3)
        rows.append(r)
    pi = pd.DataFrame(rows)
    # "none" is the same for both backbones: repeat it under each backbone so every table is complete
    none = pi[pi.condition == 'none']
    pi = pd.concat([pi[pi.condition != 'none']] + [none.assign(backbone=bb) for bb in ('mob', 'inc')], ignore_index=True)
    pi['condition'] = pd.Categorical(pi.condition, CONDS, ordered=True)
    pi = pi.sort_values(['set', 'size', 'backbone', 'group', 'photo', 'condition'])
    pi.to_csv(os.path.join(a.out, 'per_image.csv'), index=False)

    # ---- summary: blurred train photos
    sb = []
    from scipy.stats import binomtest
    for L in a.sizes:
        for bb in ('mob', 'inc'):
            for name, gsel in (('main4', ['main']), ('all7', ['main', 'aux'])):
                d = pi[(pi.set == 'blur') & (pi['size'] == L) & (pi.backbone == bb) & pi.group.isin(gsel)]
                w = d.pivot(index='photo', columns='condition', values='train_max_conf')
                det = d.pivot(index='photo', columns='condition', values='train_detected')
                n_hi, n_lo = int((w['standard'] > w['rot90']).sum()), int((w['standard'] < w['rot90']).sum())
                row = dict(size=L, backbone=bb, set=name, n_photos=len(w), standard_gt_rot90=n_hi,
                           standard_lt_rot90=n_lo, tie=len(w) - n_hi - n_lo,
                           sign_test_p_two_sided=binomtest(n_hi, n_hi + n_lo).pvalue if n_hi + n_lo else np.nan,
                           mean_diff_standard_minus_rot90=float((w['standard'] - w['rot90']).mean()),
                           tta_gt_standard=int((w['tta'] > w['standard']).sum()),
                           tta_gt_rot90=int((w['tta'] > w['rot90']).sum()))
                for c in CONDS:
                    row[f'mean_train_conf_{c}'] = float(w[c].mean())
                    row[f'n_train_detected_{c}'] = int(det[c].sum())
                sb.append(row)
    pd.DataFrame(sb).to_csv(os.path.join(a.out, 'summary_blur.csv'), index=False, float_format='%.4f')

    # ---- sharp controls: does restoration damage a sharp photo?
    ss, sm = [], []
    for L in a.sizes:
        for bb in ('mob', 'inc'):
            for ph in [p for p in photos if p['set'] == 'sharp']:
                ref = det_of[(ph['photo'], 'sharp', L, 'none', 'none')]
                for c in CONDS[1:]:
                    new = det_of[(ph['photo'], 'sharp', L, bb, c)]
                    kept, lost, added, pairs = match(ref, new)
                    sm.append(dict(size=L, backbone=bb, photo=ph['photo'], condition=c, n_det_input=len(ref),
                                   n_det_restored=len(new), kept=kept, lost=lost, new=added,
                                   mean_conf_input=np.mean([d['conf'] for d in ref]) if ref else np.nan,
                                   mean_conf_restored=np.mean([d['conf'] for d in new]) if new else np.nan,
                                   mean_conf_change_matched=np.mean([b - a_ for a_, b in pairs]) if pairs else np.nan,
                                   psnr_vs_input=psnr(outs[(ph['photo'], 'sharp', L, bb, c)],
                                                      outs[(ph['photo'], 'sharp', L, 'none', 'none')])))
            m = pd.DataFrame([r for r in sm if r['size'] == L and r['backbone'] == bb])
            for c in CONDS[1:]:
                x = m[m.condition == c]
                ss.append(dict(size=L, backbone=bb, condition=c, n_photos=len(x), n_det_input=int(x.n_det_input.sum()),
                               n_det_restored=int(x.n_det_restored.sum()), kept=int(x.kept.sum()), lost=int(x.lost.sum()),
                               new=int(x.new.sum()), mean_conf_input=float(x.mean_conf_input.mean()),
                               mean_conf_restored=float(x.mean_conf_restored.mean()),
                               mean_conf_change_matched=float(x.mean_conf_change_matched.mean()),
                               mean_psnr_vs_input=float(x.psnr_vs_input.mean())))
    pd.DataFrame(sm).to_csv(os.path.join(a.out, 'sharp_matching.csv'), index=False, float_format='%.4f')
    pd.DataFrame(ss).to_csv(os.path.join(a.out, 'summary_sharp.csv'), index=False, float_format='%.4f')

    # ---- figures: every photo, both backbones, both sizes; crop = union of train boxes over all conditions and
    # both backbones of that photo and size (+15 % margin); enlarged with nearest neighbour (no smoothing/sharpening)
    crops = []
    for ph in photos:
        for L in a.sizes:
            x = inputs[(ph['photo'], ph['set'], L)]
            H, W = x.shape[:2]
            boxes = [d['xyxy'] for (p_, s_, L_, *_), dd in det_of.items() if (p_, s_, L_) == (ph['photo'], ph['set'], L)
                     for d in dd if d['cls'] == 'train']
            if boxes:
                b = np.array(boxes)
                x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
                mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
                cx1, cy1, cx2, cy2 = (int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(W, x2 + mx)),
                                      int(min(H, y2 + my)))
                crop_rule = 'union of train boxes (all conditions, both backbones) + 15% margin'
            else:
                cx1, cy1, cx2, cy2 = 0, 0, W, H
                crop_rule = 'no train detected in any condition: full image'
            crops.append(dict(photo=ph['photo'], set=ph['set'], size=L, x1=cx1, y1=cy1, x2=cx2, y2=cy2, rule=crop_rule))
            for bb in ('mob', 'inc'):
                keys = [(ph['photo'], ph['set'], L, 'none', 'none')] + [(ph['photo'], ph['set'], L, bb, c)
                                                                         for c in CONDS[1:]]
                d = os.path.join(a.out, 'figures', str(L), bb)
                os.makedirs(d, exist_ok=True)
                kind = {'main': 'blurred train photo, main analysis', 'aux': 'blurred train photo, auxiliary',
                        'unplanned': 'blurred train photo, not in the planned list', 'sharp': 'sharp control'}[ph['group']]
                title = (f"{ph['file']} ({kind}), long side {L} px, {BB_NAME[bb]} | YOLO11n conf>=0.25 "
                         f"| blue = train, orange = person, grey = other")
                panels = []
                for k, c in zip(keys, CONDS):
                    lab = (COND_TITLE if ph['set'] == 'blur' else COND_TITLE_SHARP)[c]
                    panels.append((draw(outs[k], det_of[k]), [(lab, True), (summary_line(det_of[k]), False)]))
                cv2.imwrite(os.path.join(d, f"{ph['set']}__{ph['photo']}_row.png"), row_figure(panels, title))
                s = 640 / max(cx2 - cx1, cy2 - cy1)
                cp = []
                for k, c in zip(keys, CONDS):
                    sub = outs[k][cy1:cy2, cx1:cx2]
                    big = cv2.resize(sub, (round(sub.shape[1] * s), round(sub.shape[0] * s)),
                                     interpolation=cv2.INTER_NEAREST) if s > 1 else sub
                    dd = [dict(dd_, xyxy=dd_['xyxy']) for dd_ in det_of[k]]
                    lab = (COND_TITLE if ph['set'] == 'blur' else COND_TITLE_SHARP)[c]
                    cp.append((draw(big, dd, scale=max(s, 1.0), offset=(cx1, cy1)), [(lab, True),
                                                                                      (summary_line(det_of[k]), False)]))
                cv2.imwrite(os.path.join(d, f"{ph['set']}__{ph['photo']}_crop.png"),
                            row_figure(cp, title + f' | crop x{max(s, 1.0):.1f} (nearest neighbour)'))
    pd.DataFrame(crops).to_csv(os.path.join(a.out, 'crop_regions.csv'), index=False)

    tm = pd.DataFrame(timing)
    info = dict(date=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t_start, 1),
                main4=MAIN4, aux3=AUX3, main4_rule='fixed by the user before any result (clearest blur direction)',
                yolo='weights/yolo11n.pt', yolo_args=YOLO_ARGS, restoration='scripts/evaluate.py Deblurrer.pipeline',
                conditions=COND_TITLE, sizes=a.sizes, resize='long side, cv2.INTER_AREA, EXIF orientation applied first',
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__, python=platform.python_version(),
                note_timing='GPU shared with other jobs during this run: times are not latency measurements',
                mean_pipeline_ms=tm.groupby(['backbone', 'size', 'condition']).pipeline_ms.mean().round(1)
                .reset_index().to_dict('records'))
    json.dump(info, open(os.path.join(a.out, 'run_info.json'), 'w'), indent=1)
    print(pd.DataFrame(sb).to_string(index=False))
    print(f'done in {time.time() - t_start:.0f} s -> {a.out}')


if __name__ == '__main__':
    main()
