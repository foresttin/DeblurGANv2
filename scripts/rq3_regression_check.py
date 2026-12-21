"""RQ3: check that the modified scripts/evaluate.py + degradations.py still reproduce question 1/2 results.

Re-runs two RQ1/RQ2 conditions (blur only and blur + Gaussian noise) on the first 20 images with the current code,
then compares, image by image, with the stored RQ1/RQ2 outputs in experiments/eval/: PSNR / SSIM / LPIPS, number of
detections and TP / FP at conf 0.25, and every saved detection (box and score).
Output: experiments/rq3/regression_check/ (re-run) and experiments/rq3/regression_check.json (verdict)
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import OUT, ROOT  # noqa: E402

RC = os.path.join(OUT, 'regression_check')
EVAL = os.path.join(ROOT, 'experiments', 'eval')
LIMIT = 20
RUNS = [('none', [], ['linear_24db', 'traj_24db+g10']),
        ('v2_mobilenet', ['--g_name', 'fpn_mobilenet', '--weights', 'weights/fpn_mobilenet.h5'],
         ['linear_24db', 'traj_24db+g10'])]


def main():
    os.makedirs(RC, exist_ok=True)
    for tag, extra, conds in RUNS:
        subprocess.run([sys.executable, 'scripts/evaluate.py', '--model_tag', tag, *extra, '--conditions', *conds,
                        '--limit', str(LIMIT), '--out', RC, '--no_save_restored'], cwd=ROOT, check=True,
                       stdout=open(os.path.join(RC, 'log.txt'), 'a'), stderr=subprocess.STDOUT)
    out, ok_all = [], True
    for tag, _, conds in RUNS:
        for c in conds:
            new = pd.read_csv(os.path.join(RC, 'per_image', f'{tag}__{c}.csv')).set_index('image_id')
            old = pd.read_csv(os.path.join(EVAL, 'per_image', f'{tag}__{c}.csv')).set_index('image_id').loc[new.index]
            r = dict(model_tag=tag, condition=c, n_images=len(new))
            for col in ('psnr', 'ssim', 'lpips'):
                r[f'max_abs_diff_{col}'] = float(np.nanmax(np.abs(new[col] - old[col])))
            for col in ('n_det_c25', 'tp_c25', 'fp_c25'):
                r[f'equal_{col}'] = bool((new[col] == old[col]).all())
            ids = set(new.index)
            dn = sorted((d['image_id'], d['category_id'], tuple(d['bbox']), d['score']) for d in
                        json.load(open(os.path.join(RC, 'detections', f'{tag}__{c}.json'))))
            do = sorted((d['image_id'], d['category_id'], tuple(d['bbox']), d['score']) for d in
                        json.load(open(os.path.join(EVAL, 'detections', f'{tag}__{c}.json'))) if d['image_id'] in ids)
            r['n_dets_new'], r['n_dets_old'] = len(dn), len(do)
            r['dets_identical'] = dn == do
            r['ok'] = (r['dets_identical'] and all(r[f'equal_{k}'] for k in ('n_det_c25', 'tp_c25', 'fp_c25'))
                       and r['max_abs_diff_psnr'] < 1e-3)
            ok_all &= r['ok']
            out.append(r)
    res = dict(description='current evaluate.py vs stored RQ1/RQ2 results, first 20 images', all_ok=bool(ok_all),
               runs=out)
    json.dump(res, open(os.path.join(OUT, 'regression_check.json'), 'w'), indent=1)
    print(pd.DataFrame(out).to_string(index=False))
    print('ALL OK' if ok_all else 'MISMATCH')


if __name__ == '__main__':
    main()
