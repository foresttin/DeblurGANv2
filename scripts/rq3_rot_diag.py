"""RQ3 post-hoc diagnostic (decided AFTER seeing that restored images are much worse at 90 deg than at 0 deg):
is the direction gap after restoration caused by the restorer itself?

Run (inference): DeblurGAN-v2 gets the blurred image rotated 90 deg counter-clockwise (a 90 deg blur becomes a
0 deg blur for the network, 45 <-> 135), its output is rotated back, and YOLO sees the upright image as usual
(scripts/evaluate.py --rot_restore 90). Everything else is identical to the main runs.
If the restorer handles horizontal blur better than vertical blur, then
  recall(90 deg blur, rotated restore) ~ recall(0 deg blur, normal restore)  and the 0 - 90 gap flips sign.
Output: experiments/rq3/diagnostic_rot90/{results.csv, detections/, per_image/, rot_diag_summary.csv}
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import AR_GROUPS, OUT, ROOT, cond_name, load_coco, load_dets, match_objects  # noqa: E402
from rq3_metrics import boot_weights, ci, p_two_sided  # noqa: E402

DG = os.path.join(OUT, 'diagnostic_rot90')
MODELS = {'v2_mobilenet': ('fpn_mobilenet', 'weights/fpn_mobilenet.h5'),
          'v2_inception': ('fpn_inception', 'weights/fpn_inception.h5')}
CONDS = [cond_name(a, 21) for a in (0, 90, 45, 135)]


def run_inference():
    procs = []
    os.makedirs(os.path.join(DG, 'logs'), exist_ok=True)
    for tag, (gname, w) in MODELS.items():
        rtag = f'{tag}_rot90'
        done = set()
        if os.path.exists(os.path.join(DG, 'results.csv')):
            r = pd.read_csv(os.path.join(DG, 'results.csv'))
            done = set(r[(r.model_tag == rtag) & (r.n_images == 1000)].condition)
        todo = [c for c in CONDS if c not in done]
        if not todo:
            continue
        cmd = [sys.executable, 'scripts/evaluate.py', '--model_tag', rtag, '--g_name', gname, '--weights', w,
               '--rot_restore', '90', '--conditions', *todo, '--out', 'experiments/rq3/diagnostic_rot90',
               '--no_save_restored', '--jobs', '6']
        print(' '.join(cmd[1:]))
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=open(os.path.join(DG, 'logs', f'{rtag}.log'), 'a'),
                                      stderr=subprocess.STDOUT))
    for p in procs:
        assert p.wait() == 0


def summarize():
    coco = load_coco()
    ol = pd.read_csv(os.path.join(OUT, 'object_level', 'object_level.csv'), low_memory=False)
    obj = ol.drop_duplicates('annotation_id').set_index('annotation_id').sort_index()
    det = {}
    for (m, c), d in ol[ol.condition.isin(CONDS)].groupby(['method', 'condition']):
        det[(m, c)] = d.set_index('annotation_id').detected.reindex(obj.index).to_numpy()
    for tag in MODELS:
        for c in CONDS:
            m = match_objects(coco, load_dets(os.path.join(DG, 'detections', f'{tag}_rot90__{c}.json')))
            det[(f'{tag}_rot90', c)] = np.array([m[a][0] for a in obj.index])
    res = pd.read_csv(os.path.join(DG, 'results.csv'))
    for (t, c), v in det.items():
        if t.endswith('_rot90'):
            assert int(v.sum()) == int(res[(res.model_tag == t) & (res.condition == c)].tp.iloc[0]), (t, c)
    imgs = np.sort(obj.image_id.unique())
    idx = np.searchsorted(imgs, obj.image_id.to_numpy())
    W = boot_weights(len(imgs), seed=5)
    rows = []
    for pop in ('all_gt', 'sharp_detected'):
        pm = np.ones(len(obj), bool) if pop == 'all_gt' else obj.sharp_detected.to_numpy() == 1
        for grp in ['all'] + AR_GROUPS:
            m = pm & ((obj.aspect_ratio_group.to_numpy() == grp) if grp != 'all' else True)
            cnt = np.bincount(idx[m], minlength=len(imgs)).astype(float)

            def rec(key):
                s = np.bincount(idx[m], weights=det[key][m], minlength=len(imgs))
                return s.sum() / cnt.sum(), (W @ s) / (W @ cnt)
            for tag in MODELS:
                for variant, t in (('normal', tag), ('rotated', f'{tag}_rot90')):
                    r = {a: rec((t, cond_name(a, 21))) for a in (0, 45, 90, 135)}
                    d = r[0][1] - r[90][1]
                    lo, hi = ci(d)
                    rows.append(dict(population=pop, group=grp, n_objects=int(m.sum()), restorer=tag,
                                     variant=variant, R_0=r[0][0], R_45=r[45][0], R_90=r[90][0], R_135=r[135][0],
                                     dR=r[0][0] - r[90][0], dR_ci_lo=lo, dR_ci_hi=hi, dR_p_boot=p_two_sided(d)))
                # the key comparison: 90 deg blur with rotated restore vs 0 deg blur with normal restore
                a_, b_ = rec((f'{tag}_rot90', cond_name(90, 21))), rec((tag, cond_name(0, 21)))
                lo, hi = ci(a_[1] - b_[1])
                rows.append(dict(population=pop, group=grp, n_objects=int(m.sum()), restorer=tag,
                                 variant='R90rot_minus_R0normal', dR=a_[0] - b_[0], dR_ci_lo=lo, dR_ci_hi=hi,
                                 dR_p_boot=p_two_sided(a_[1] - b_[1])))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DG, 'rot_diag_summary.csv'), index=False, float_format='%.6g')
    pd.set_option('display.width', 200)
    print(out[(out.population == 'all_gt') & (out.group == 'all')].round(4).to_string(index=False))


if __name__ == '__main__':
    if '--summarize_only' not in sys.argv:
        run_inference()
    summarize()
