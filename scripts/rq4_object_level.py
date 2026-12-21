"""RQ4 object level: every non-crowd GT box x every run -> detected (0/1), RQ3 matching rule.

Detected = same class, IoU >= 0.5, score >= 0.25, COCOeval one-to-one matching, crowd regions ignored, max 100
per image and class (rq3_common.match_objects, unchanged). This equals evaluate.py's TP count (checked here).

Output: experiments/rq4/object_level/
  per_run/<ds>/<tag>__<cond>.csv   cache (annotation_id, detected, matched_confidence); rebuilt if older than dets
  objects_<ds>.csv                 one row per non-crowd GT: image, class, box, AR group, size group, sharp_detected
  <ds>_matrix.npz                  detected matrix (n_obj x n_runs, uint8) + per-image matrices (n_img x n_runs):
                                   psnr, ssim, lpips, tp, fp, n_gt; run_tag / run_cond name the columns
  consistency_check.csv            check 13 (sum detected = results tp = per-image tp; n_obj = n_gt) and
                                   check 14 (per-image ids: no missing / duplicate, equal to the dataset ids)
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import match_objects, objects_table  # noqa: E402
from rq4_common import DS, RQ4, load_coco, load_results, run_files  # noqa: E402

OL = os.path.join(RQ4, 'object_level')
_COCO = {}


def _match(args):
    ds, t, c = args
    _, det_path = run_files(ds, t, c)
    cache = os.path.join(OL, 'per_run', ds, f'{t}__{c}.csv')
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(det_path):
        return args, pd.read_csv(cache)
    if ds not in _COCO:
        _COCO[ds] = load_coco(ds)
    coco = _COCO[ds]
    import json
    m = match_objects(coco, json.load(open(det_path)), img_ids=sorted(coco.getImgIds()))
    df = pd.DataFrame([(k, v[0], v[2]) for k, v in m.items()], columns=['annotation_id', 'detected', 'matched_confidence'])
    df.to_csv(cache, index=False)
    return args, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    checks = []
    for ds in DS:
        os.makedirs(os.path.join(OL, 'per_run', ds), exist_ok=True)
        res = load_results(ds)
        if not res:
            print(ds, 'no runs')
            continue
        coco = load_coco(ds)
        obj = objects_table(coco)
        obj = obj[obj.iscrowd == 0].drop(columns='iscrowd').sort_values(['image_id', 'annotation_id']).reset_index(drop=True)
        img_ids = np.array(sorted(coco.getImgIds()))
        runs = sorted(res)
        with Pool(a.procs) as pool:
            got = dict(pool.map(_match, [(ds, t, c) for t, c in runs], chunksize=1))
        ann_index = pd.Index(obj.annotation_id)
        D = np.zeros((len(obj), len(runs)), np.uint8)
        per = {k: np.full((len(img_ids), len(runs)), np.nan) for k in ('psnr', 'ssim', 'lpips', 'tp', 'fp', 'n_gt')}
        for j, (t, c) in enumerate(runs):
            m = got[(ds, t, c)]
            pos = ann_index.get_indexer(m.annotation_id)
            assert (pos >= 0).all() and len(m) == len(obj) and len(set(pos)) == len(obj)
            D[pos, j] = m.detected.to_numpy().astype(np.uint8)
            pi = pd.read_csv(run_files(ds, t, c)[0])
            ids = pi.image_id.to_numpy()
            ids_ok = bool(len(ids) == len(img_ids) and len(set(ids)) == len(ids) and set(ids) == set(img_ids))
            ix = np.searchsorted(img_ids, ids)
            for k, col in (('psnr', 'psnr'), ('ssim', 'ssim'), ('lpips', 'lpips'), ('tp', 'tp_c25'), ('fp', 'fp_c25'),
                           ('n_gt', 'n_gt')):
                per[k][ix, j] = pd.to_numeric(pi[col], errors='coerce').to_numpy()
            r = res[(t, c)]
            checks.append(dict(dataset=ds, model_tag=t, condition=c, source=r['source'], sum_detected=int(D[:, j].sum()),
                               results_tp=int(r['tp']), per_image_tp=int(np.nansum(per['tp'][:, j])),
                               n_objects=len(obj), results_n_gt=int(r['n_gt']), n_images=len(ids),
                               ids_complete_unique=ids_ok))
        sharp = ('none', 'sharp')
        obj['sharp_detected'] = D[:, runs.index(sharp)] if sharp in runs else -1
        obj.to_csv(os.path.join(OL, f'objects_{ds}.csv'), index=False)
        np.savez_compressed(os.path.join(OL, f'{ds}_matrix.npz'), detected=D, annotation_id=obj.annotation_id.to_numpy(),
                            obj_image_id=obj.image_id.to_numpy(), image_id=img_ids,
                            run_tag=np.array([t for t, _ in runs]), run_cond=np.array([c for _, c in runs]),
                            **{f'img_{k}': v for k, v in per.items()})
        print(f'{ds}: {len(obj)} objects, {len(img_ids)} images, {len(runs)} runs')
    ck = pd.DataFrame(checks)
    ck['ok'] = (ck.sum_detected == ck.results_tp) & (ck.sum_detected == ck.per_image_tp) & \
               (ck.n_objects == ck.results_n_gt) & ck.ids_complete_unique
    ck.to_csv(os.path.join(OL, 'consistency_check.csv'), index=False)
    print(f'consistency: {int(ck.ok.sum())}/{len(ck)} ok')
    if not ck.ok.all():
        print(ck[~ck.ok].to_string())
        sys.exit('CONSISTENCY CHECK FAILED')


if __name__ == '__main__':
    main()
