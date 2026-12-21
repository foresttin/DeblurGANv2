"""Shared definitions for RQ4 (rotation-based inference strategies), 2026-12-21.

Methods (RQ4_EXPERIMENT_PLAN.md section 3; G = DeblurGAN-v2, R = 90 deg counter-clockwise rotation):
  0 Blur only (no restoration)     A Standard G(x)              B Rotated F(x) = R^-1 G R x
  C Rotation TTA (G(x) + F(x)) / 2 D Double Standard G(G(x))    E Rotation Sequential F(G(x))  (proposed)
  F Reverse Rotation Sequential G(F(x))
Run tags: 'none' for 0, '<bb>_<pipeline>' otherwise, bb in {mob, inc}.
Every run is read through run_files(): RQ4's own output first, else a verified reused RQ1/RQ3 run
(experiments/rq4/predictions/reuse_map.csv; eval1000 only).
"""
import contextlib
import csv
import io
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RQ4 = os.path.join(ROOT, 'experiments', 'rq4')
DS = {
    'eval': dict(pred=os.path.join(RQ4, 'predictions'), n=1000,
                 ann=os.path.join(ROOT, 'experiments/data/annotations/instances_eval1000.json'),
                 data=os.path.join(ROOT, 'experiments/data/eval1000')),
    'holdout': dict(pred=os.path.join(RQ4, 'holdout', 'predictions'), n=791,
                    ann=os.path.join(RQ4, 'data', 'instances_holdout791.json'),
                    data=os.path.join(RQ4, 'data', 'holdout791')),
}
PIPE = {'A': 'standard', 'B': 'rot90', 'C': 'tta', 'D': 'double', 'E': 'seq', 'F': 'revseq'}
LETTER_OF = {v: k for k, v in PIPE.items()}
METHODS = ['0', 'A', 'B', 'C', 'D', 'E', 'F']
RESTORE = ['A', 'B', 'C', 'D', 'E', 'F']
NAME = {'0': 'Blur only', 'A': 'Standard', 'B': 'Rotated 90°', 'C': 'Rotation TTA', 'D': 'Double Standard',
        'E': 'Rotation Sequential', 'F': 'Reverse Rotation Sequential'}
NAME_KO = {'0': '블러만(복원 없음)', 'A': '표준 복원', 'B': '90° 회전 복원', 'C': '회전 TTA', 'D': '두 번 표준 복원',
           'E': '회전 순차 복원(제안)', 'F': '역순 회전 순차 복원'}
FORMULA = {'0': 'x', 'A': 'G(x)', 'B': 'F(x)', 'C': '0.5·G(x) + 0.5·F(x)', 'D': 'G(G(x))', 'E': 'F(G(x))',
           'F': 'G(F(x))'}
N_PASS = {'0': 0, 'A': 1, 'B': 1, 'C': 2, 'D': 2, 'E': 2, 'F': 2}
BACKBONES = ['mob', 'inc']
BB_NAME = {'mob': 'MobileNet', 'inc': 'Inception'}
ANGLES = [0, 45, 90, 135]
LENGTHS = [11, 21, 31]
CMP_TYPES = ['0+90', '45+135', '0+45', '90+45']
CONF, IOU = 0.25, 0.5
HOLDOUT_METHODS = ['0', 'A', 'C', 'D', 'E']


def tag(bb, m):
    return 'none' if m == '0' else f'{bb}_{PIPE[m]}'


def dcond(angle, length):
    return f'dir_a{int(angle):03d}_l{int(length)}'


def dirs(length):
    return [dcond(a, length) for a in ANGLES]


def compound():
    """-> {type: dict(psnr=<condition>, same=<condition>, L=<length each step>, ...)} from the calibration."""
    cal = json.load(open(os.path.join(RQ4, 'calibration', 'compound_calibration.json')))['types']
    return {k: dict(psnr=cal[k]['condition'], same=cal[k]['condition_same_length'], L=cal[k]['length_each_step'],
                    diff_db=cal[k]['diff_db'], calib_psnr=cal[k]['calib_mean_psnr'],
                    calib_psnr_same=cal[k]['same_length_21_calib_mean_psnr']) for k in CMP_TYPES}


def reuse_map():
    path = os.path.join(DS['eval']['pred'], 'reuse_map.csv')
    return {(r['rq4_tag'], r['condition']): r for r in csv.DictReader(open(path))} if os.path.exists(path) else {}


def _rows(path):
    return list(csv.DictReader(open(path, newline=''))) if os.path.exists(path) else []


def load_results(ds):
    """(tag, condition) -> results.csv row (dict) for every COMPLETE run of the dataset (own + reused)."""
    out = {}
    if ds == 'eval':
        cache = {}
        for (t, c), r in reuse_map().items():
            src = os.path.join(ROOT, r['source_dir'], 'results.csv')
            if src not in cache:
                cache[src] = {(x['model_tag'], x['condition']): x for x in _rows(src)}
            row = dict(cache[src][(r['source_tag'], c)])
            row.update(model_tag=t, source=r['source_dir'] + ':' + r['source_tag'])
            out[(t, c)] = row
    pred = DS[ds]['pred']
    for r in _rows(os.path.join(pred, 'results.csv')):
        if r['n_images'] == str(DS[ds]['n']) and os.path.exists(
                os.path.join(pred, 'detections', f"{r['model_tag']}__{r['condition']}.json")):
            r = dict(r)
            r['source'] = 'rq4'
            out[(r['model_tag'], r['condition'])] = r
    return out


def run_files(ds, t, c):
    """-> (per_image csv, detections json) for a run."""
    pred = DS[ds]['pred']
    own = (os.path.join(pred, 'per_image', f'{t}__{c}.csv'), os.path.join(pred, 'detections', f'{t}__{c}.json'))
    if os.path.exists(own[1]):
        return own
    r = reuse_map().get((t, c)) if ds == 'eval' else None
    if r is None:
        raise FileNotFoundError(f'{ds} {t} {c}')
    return os.path.join(ROOT, r['per_image']), os.path.join(ROOT, r['detections'])


def load_coco(ds):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(DS[ds]['ann'])
