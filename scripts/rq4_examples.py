"""RQ4 qualitative cases (plan section 8; selection rules in RQ4_RUN_NOTES.md section 5, item 10).

For each of the 7 case types: candidates are taken from the object-level matrix by the fixed rule, then up to 3
are drawn at random (seed 0, distinct images, both backbones pooled, objects with area >= 32^2). Every panel is
regenerated with the experiment code (degradations.apply_condition + evaluate.Deblurrer.pipeline); the regenerated
PSNR must match the per-image CSV of the run within 0.01 dB (examples/regeneration_check.csv). Detections drawn are
the run's saved YOLO detections (score >= 0.25); detected / conf / IoU come from the same COCOeval matching.

Output: experiments/rq4/examples/
  case<k>_<n>_<bb>_<cond>_<image>.png   8 panels (sharp, blurred, A-F) + the same object cropped
  cases.csv                              metadata (image id, annotation id, class, AR, direction, length, backbone,
                                         per method: detected, confidence, IoU)
  case_counts.csv                        number of candidates per rule ('none' cases are reported as such)
  regeneration_check.csv
"""
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import match_objects  # noqa: E402
from rq4_common import (BB_NAME, CMP_TYPES, DS, NAME, PIPE, RESTORE, RQ4, compound, dirs, load_coco,  # noqa: E402
                        run_files, tag)

EX = os.path.join(RQ4, 'examples')
OL = os.path.join(RQ4, 'object_level')
WEIGHTS = {'mob': ('fpn_mobilenet', 'weights/fpn_mobilenet.h5'), 'inc': ('fpn_inception', 'weights/fpn_inception.h5')}
CASES = {
    1: ('Standard 실패 → TTA 성공 (21 px)', 'single21', lambda h: (h['A'] == 0) & (h['C'] == 1)),
    2: ('Standard 실패 → Sequential 성공 (21 px)', 'single21', lambda h: (h['A'] == 0) & (h['E'] == 1)),
    3: ('TTA 실패, Sequential 성공 (21 px)', 'single21', lambda h: (h['C'] == 0) & (h['E'] == 1)),
    4: ('TTA 성공, Sequential 실패 (21 px)', 'single21', lambda h: (h['C'] == 1) & (h['E'] == 0)),
    5: ('Standard 성공 → 반복 복원(D, E) 모두 놓침 (21 px)', 'single21',
        lambda h: (h['A'] == 1) & (h['D'] == 0) & (h['E'] == 0)),
    6: ('복합 블러(PSNR 맞춤): Standard 실패 → Sequential 성공', 'compound', lambda h: (h['A'] == 0) & (h['E'] == 1)),
    7: ('선명 원본·11 px: Standard 성공 → 반복 복원(D, E) 모두 놓침', 'weak',
        lambda h: (h['A'] == 1) & (h['D'] == 0) & (h['E'] == 0)),
}
CASE_EN = {1: 'Standard missed, TTA detected', 2: 'Standard missed, Rotation Sequential detected',
           3: 'TTA missed, Rotation Sequential detected', 4: 'TTA detected, Rotation Sequential missed',
           5: 'Standard detected, both repeated restorations (D, E) missed',
           6: 'Compound blur: Standard missed, Rotation Sequential detected',
           7: 'Sharp / 11 px: Standard detected, both repeated restorations (D, E) missed'}


def candidates():
    z = np.load(os.path.join(OL, 'eval_matrix.npz'))
    obj = pd.read_csv(os.path.join(OL, 'objects_eval.csv'))
    col = {(t, c): i for i, (t, c) in enumerate(zip(z['run_tag'].tolist(), z['run_cond'].tolist()))}
    D = z['detected']
    cmp_ = compound()
    conds = {'single21': dirs(21), 'compound': [cmp_[k]['psnr'] for k in CMP_TYPES], 'weak': ['sharp'] + dirs(11)}
    big = obj.annotation_area.to_numpy() >= 32 ** 2
    out, counts = {}, []
    for k, (desc, family, rule) in CASES.items():
        rows = []
        for bb in ('mob', 'inc'):
            for c in conds[family]:
                need = {m: (tag(bb, m), c) for m in RESTORE}
                if not all(v in col for v in need.values()):
                    continue
                h = {m: D[:, col[v]] for m, v in need.items()}
                ok = rule(h) & big
                for i in np.flatnonzero(ok):
                    rows.append(dict(case=k, backbone=bb, condition=c, obj_index=int(i),
                                     image_id=int(obj.image_id[i]), annotation_id=int(obj.annotation_id[i])))
        cand = pd.DataFrame(rows)
        counts.append(dict(case=k, rule=desc, n_candidates=len(cand),
                           n_images=int(cand.image_id.nunique()) if len(cand) else 0))
        if len(cand):
            rng = np.random.default_rng(0)
            cand = cand.iloc[rng.permutation(len(cand))]
            cand = cand.drop_duplicates('image_id').head(3)
        out[k] = cand
    return out, pd.DataFrame(counts), obj


def condition_meta(c):
    if c == 'sharp':
        return '선명 원본', '', ''
    if c.startswith('dir_'):
        return f'{int(c[5:8])}°', int(c.split('_l')[1]), '단일'
    a = c[6:].split('_l')[0].replace('+', '°+') + '°'
    return a, c.split('_l')[1], '복합'


def main():
    import torch
    from degradations import apply_condition
    from evaluate import Deblurrer, psnr, set_seed
    set_seed(0)
    os.makedirs(EX, exist_ok=True)
    picks, counts, obj = candidates()
    counts.to_csv(os.path.join(EX, 'case_counts.csv'), index=False)
    print(counts.to_string(index=False))
    coco = load_coco('eval')
    cats = {c['id']: c['name'] for c in coco.loadCats(coco.getCatIds())}
    det_cache, per_cache = {}, {}

    def dets_of(t, c, iid):
        if (t, c) not in det_cache:
            ds = json.load(open(run_files('eval', t, c)[1]))
            by = {}
            for dd in ds:
                by.setdefault(dd['image_id'], []).append(dd)
            det_cache[(t, c)] = by
        return det_cache[(t, c)].get(iid, [])

    def per_psnr(t, c, iid):
        if (t, c) not in per_cache:
            pi = pd.read_csv(run_files('eval', t, c)[0])
            per_cache[(t, c)] = dict(zip(pi.image_id, pi.psnr))
        return per_cache[(t, c)].get(iid)

    models = {}
    meta, regen = [], []
    for k, cand in picks.items():
        for n, r in enumerate(cand.itertuples(), 1):
            bb, c, iid, aid = r.backbone, r.condition, r.image_id, r.annotation_id
            if bb not in models:
                models[bb] = Deblurrer(*WEIGHTS[bb])
            dbl = models[bb]
            f = f'{iid:012d}.png'
            sharp = cv2.cvtColor(cv2.imread(os.path.join(DS['eval']['data'], 'sharp', f)), cv2.COLOR_BGR2RGB)
            blurred = apply_condition(sharp, c)
            panels = [('Sharp original', sharp, ('none', 'sharp')), ('Blurred input', blurred, ('none', c))]
            for m in RESTORE:
                out, _, _, _ = dbl.pipeline(blurred, PIPE[m])
                panels.append((f'{m} {NAME[m]}', out, (tag(bb, m), c)))
                rec = per_psnr(tag(bb, m), c, iid)
                p = psnr(out, sharp)
                regen.append(dict(case=k, image_id=iid, backbone=bb, condition=c, method=m, regenerated_psnr=p,
                                  recorded_psnr=rec, ok=bool(rec is not None and abs(p - float(rec)) <= 0.01)))
            if c != 'sharp':
                rec = per_psnr('none', c, iid)
                p = psnr(blurred, sharp)
                regen.append(dict(case=k, image_id=iid, backbone='', condition=c, method='0', regenerated_psnr=p,
                                  recorded_psnr=rec, ok=bool(rec is not None and abs(p - float(rec)) <= 0.01)))
            ann = coco.anns[aid]
            gx, gy, gw, gh = ann['bbox']
            info = dict(case=k, case_rule=CASES[k][0], rank=n, image_id=iid, annotation_id=aid,
                        object_class=cats[ann['category_id']], aspect_ratio=round(gw / gh, 3),
                        ar_group=obj.aspect_ratio_group[r.obj_index], size_group=obj.object_size_group[r.obj_index],
                        backbone=BB_NAME[bb], condition=c)
            info['blur_direction'], info['blur_length'], info['blur_type'] = condition_meta(c)
            results = []
            for name, img, (t, cc) in panels:
                ds_ = dets_of(t, cc, iid)
                m_ = match_objects(coco, ds_, img_ids=[iid]).get(aid, (0, np.nan, np.nan, 0.0))
                key = name.split(' ')[0] if name[0] in 'ABCDEF' and name[1] == ' ' else ('sharp' if name.startswith(
                    'Sharp') else 'blur')
                info[f'{key}_detected'] = int(m_[0])
                info[f'{key}_conf'] = None if np.isnan(m_[2]) else round(m_[2], 3)
                info[f'{key}_iou'] = None if np.isnan(m_[1]) else round(m_[1], 3)
                results.append((name, img, ds_, m_))
            meta.append(info)

            # ---- figure: 2 x 4 full images + 2 x 4 crops
            H, W_ = sharp.shape[:2]
            mx = max(gw, gh) * 0.6 + 24
            x0, y0 = int(max(0, gx - mx)), int(max(0, gy - mx))
            x1, y1 = int(min(W_, gx + gw + mx)), int(min(H, gy + gh + mx))
            fig, axs = plt.subplots(4, 4, figsize=(15, 13.5))
            for idx, (name, img, ds_, m_) in enumerate(results):
                for row_off, crop in ((0, False), (2, True)):
                    ax = axs[row_off + idx // 4, idx % 4]
                    ax.imshow(img[y0:y1, x0:x1] if crop else img)
                    ox, oy = (x0, y0) if crop else (0, 0)
                    for dd in ds_:
                        if dd['score'] < 0.25 or dd['category_id'] != ann['category_id']:
                            continue
                        bx, by, bw, bh = dd['bbox']
                        ax.add_patch(Rectangle((bx - ox, by - oy), bw, bh, fill=False, ec='#ff3b30', lw=1.2, ls='--'))
                    ax.add_patch(Rectangle((gx - ox, gy - oy), gw, gh, fill=False, ec='#00e5ff', lw=2.2))
                    if crop:
                        ax.set_xlim(0, x1 - x0)
                        ax.set_ylim(y1 - y0, 0)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    st = (f'detected  conf {m_[2]:.2f}  IoU {m_[1]:.2f}' if m_[0] == 1 else 'missed')
                    ax.set_title(f'{name}\n{st}' if not crop else f'{name.split(" ")[0]} (crop): {st}', fontsize=8.5,
                                 color='#0a7d24' if m_[0] == 1 else '#c62828', loc='left')
            fig.suptitle(f'Case {k}: {CASE_EN[k]}  |  COCO image {iid}, GT annotation {aid}, class "{info["object_class"]}", '
                         f'AR {info["aspect_ratio"]} ({info["ar_group"]}), {info["size_group"]}  |  blur {c}  |  '
                         f'{BB_NAME[bb]}\ncyan solid = target GT box; red dashed = YOLO detections of the same class '
                         f'with score ≥ 0.25 (saved detections of each run). Images regenerated with the experiment '
                         f'code; no editing or sharpening.', x=0.01, ha='left', fontsize=9.5)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fn = f'case{k}_{n}_{bb}_{c.replace("+", "p")}_{iid}.png'
            fig.savefig(os.path.join(EX, fn), dpi=150, facecolor='white')
            plt.close(fig)
            info['file'] = fn
            print('saved', fn)
    pd.DataFrame(meta).to_csv(os.path.join(EX, 'cases.csv'), index=False)
    rg = pd.DataFrame(regen)
    rg.to_csv(os.path.join(EX, 'regeneration_check.csv'), index=False)
    print(f'regeneration: {int(rg.ok.sum())}/{len(rg)} within 0.01 dB')
    del models
    torch.cuda.empty_cache()
    if len(rg) and not rg.ok.all():
        sys.exit('REGENERATION CHECK FAILED')


if __name__ == '__main__':
    main()
