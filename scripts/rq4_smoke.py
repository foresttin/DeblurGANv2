"""RQ4 smoke test (plan section 9): implementation checks before the long runs.

  python scripts/rq4_smoke.py unit      # in-process checks on real images (checks 1-10, 15 + Predictor equality)
  python scripts/rq4_smoke.py repro     # evaluate.py --limit 100 runs: RQ3 A / B reproduction + throughput
  python scripts/rq4_smoke.py compare   # checks 11, 12 (and 13, 14 on the smoke runs) -> reuse decision

Outputs: experiments/rq4/smoke/{unit_checks.csv, unit_checks.json, predictions/, repro_compare.csv,
repro_decision.json, throughput.csv}. Nothing outside experiments/rq4/smoke is written.

Numbering = the 16 checks of the RQ4 request (section 15):
  1 rotation / inverse rotation exact      2 output size            3 TTA branches independent
  4 Sequential 2nd input = R(1st output)   5 Reverse order          6 Double vs Sequential not mixed up
  7 no quantisation between passes         8 2nd input range        9 no double normalisation
  10 YOLO input orientation / shape        11 RQ3 Standard reproduced   12 RQ3 Rotated reproduced
  13 TP sums                               14 image IDs (missing / duplicate)
  15 model state contamination             16 figure / document numbers = CSV (done by the report generator)
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
OUT = os.path.join(ROOT, 'experiments', 'rq4', 'smoke')
PY = sys.executable
EVAL = os.path.join(ROOT, 'experiments', 'data', 'eval1000')
BACKBONES = {'mob': ('fpn_mobilenet', 'weights/fpn_mobilenet.h5'), 'inc': ('fpn_inception', 'weights/fpn_inception.h5')}
PIPES = ['standard', 'rot90', 'tta', 'double', 'seq', 'revseq']
DIRS21 = [f'dir_a{a:03d}_l21' for a in (0, 45, 90, 135)]


def sha(arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def pick_images():
    files = sorted(os.listdir(os.path.join(EVAL, 'sharp')))
    want, got = ['landscape', 'portrait', 'odd'], {}
    for f in files:
        h, w = cv2.imread(os.path.join(EVAL, 'sharp', f)).shape[:2]
        kind = 'odd' if (h % 2 and w % 2) else ('landscape' if w > h else 'portrait' if h > w else None)
        if kind and kind not in got:
            got[kind] = f
        if len(got) == 3:
            break
    if 'odd' not in got:  # no image with both sides odd: take one whose sides are not multiples of 32
        for f in files:
            h, w = cv2.imread(os.path.join(EVAL, 'sharp', f)).shape[:2]
            if h % 32 and w % 32 and f not in got.values():
                got['odd'] = f
                break
    return [got[k] for k in want if k in got]


def unit():
    import torch
    from degradations import apply_condition
    from evaluate import Deblurrer, psnr, set_seed
    set_seed(0)
    os.makedirs(OUT, exist_ok=True)
    rows = []

    def check(no, name, ok, detail='', backbone=''):
        rows.append(dict(check=no, name=name, backbone=backbone, ok=bool(ok), detail=detail))
        print(f'[{"OK" if ok else "FAIL"}] {no:>2} {backbone:3s} {name}: {detail}')

    files = pick_images()
    sharp = {f: cv2.cvtColor(cv2.imread(os.path.join(EVAL, 'sharp', f)), cv2.COLOR_BGR2RGB) for f in files}
    conds = ['dir_a000_l21', 'dir_a090_l21', 'cdir_a045+135_l13.81+13.81']
    blurred = {(f, c): apply_condition(sharp[f], c) for f in files for c in conds}
    print('images:', {f: sharp[f].shape for f in files})

    # 1. rotation exactness (pure numpy, then through g_rot with G replaced by the identity)
    rng = np.random.default_rng(0)
    ok = True
    for shp in [(427, 640, 3), (640, 427, 3), (333, 501, 3)] + [sharp[f].shape for f in files]:
        x = rng.uniform(-1, 1, shp).astype(np.float32)
        ok &= np.array_equal(np.rot90(np.rot90(x, 1), -1), x) and np.rot90(x, 1).shape == (shp[1], shp[0], 3)
    check(1, 'np.rot90(np.rot90(x, 1), -1) == x (float32, odd / non-square shapes)', ok)

    for bb, (g_name, weights) in BACKBONES.items():
        d = Deblurrer(g_name, weights)
        model = d.p.model
        par0 = sha([p.detach().cpu().numpy() for p in model.parameters()])
        buf0 = sha([b.detach().cpu().numpy() for b in model.buffers()])
        f0, c0 = files[0], conds[0]
        x_img = blurred[(f0, c0)]
        x0, _ = d.p.normalize_fn(x_img, x_img)
        x0_copy = x0.copy()
        g_first = d.g_float(x0)
        g_first_rep = d.g_float(x0)
        check(0, 'determinism: G(x0) twice -> identical float output', np.array_equal(g_first, g_first_rep),
              f'max |diff| = {np.abs(g_first - g_first_rep).max():.3g}', bb)

        # identity-G rotation check through the real code path
        real = d.g_float
        d.g_float = lambda xf: xf.astype(np.float32)
        ok = all(np.array_equal(d.g_rot(d.p.normalize_fn(blurred[(f, c0)], blurred[(f, c0)])[0]),
                                d.p.normalize_fn(blurred[(f, c0)], blurred[(f, c0)])[0]) for f in files)
        d.g_float = real
        check(1, 'g_rot with identity G returns the input exactly (R then R^-1)', ok, '', bb)

        # 0. Predictor-path equality on every image / condition (RQ1-3 path vs new path)
        eq_std = eq_rot = True
        for (f, c), xb in blurred.items():
            ref, _, _ = d(xb)
            new, _, _, _ = d.pipeline(xb, 'standard')
            eq_std &= np.array_equal(ref, new)
            ref_r, _, _ = d(np.ascontiguousarray(np.rot90(xb, 1)))
            ref_r = np.ascontiguousarray(np.rot90(ref_r, -1))
            new_r, _, _, _ = d.pipeline(xb, 'rot90')
            eq_rot &= np.array_equal(ref_r, new_r)
        check(11, 'pipeline standard == Predictor path (uint8, all test images/conditions)', eq_std, '', bb)
        check(12, 'pipeline rot90 == RQ3 --rot_restore 90 path (uint8)', eq_rot, '', bb)

        # 2 / 10. sizes, dtype, orientation for every pipeline
        outs = {}
        ok2, ok10, det10 = True, True, []
        for (f, c), xb in blurred.items():
            for p in PIPES:
                o, _, _, n = d.pipeline(xb, p)
                outs[(f, c, p)] = o
                ok2 &= o.shape == xb.shape and o.dtype == np.uint8 and n == Deblurrer.PIPELINES[p]
                up, flip = psnr(o, sharp[f]), psnr(np.ascontiguousarray(np.rot90(o, 2)), sharp[f])
                ok10 &= up > flip + 3
                det10.append(up - flip)
        check(2, 'output shape == input shape (H, W, 3), uint8, forward count per pipeline', ok2,
              f'{len(outs)} outputs', bb)
        check(10, 'YOLO input upright: PSNR(out, sharp) > PSNR(rot180(out), sharp) + 3 dB', ok10,
              f'min margin {min(det10):.2f} dB', bb)

        # 3. TTA branches independent; x0 not mutated; output = separately computed average
        d.trace = []
        o_tta, _, _, _ = d.pipeline(x_img, 'tta')
        tr = d.trace
        d.trace = None
        ok3 = (len(tr) == 4 and np.array_equal(tr[0][1], x0) and np.array_equal(tr[2][1], np.rot90(x0, 1))
               and not np.array_equal(tr[2][1], np.rot90(tr[1][1], 1)))
        sep = d.to_uint8(np.ascontiguousarray(0.5 * d.g_float(x0) + 0.5 * d.g_rot(x0)))
        check(3, 'TTA: 2nd branch input = R(x0) (not the 1st output); x0 unchanged; = separate average',
              ok3 and np.array_equal(x0, x0_copy) and np.array_equal(sep, o_tta),
              f'output == separately computed: {np.array_equal(sep, o_tta)}', bb)

        def traced(p):
            d.trace = []
            o, _, _, _ = d.pipeline(x_img, p)
            t = d.trace
            d.trace = None
            return o, t

        o_seq, ts = traced('seq')
        o_rev, tv = traced('revseq')
        o_dbl, td = traced('double')
        check(4, 'Sequential: 1st input = x0, 2nd input = R(1st output) exactly',
              np.array_equal(ts[0][1], x0) and np.array_equal(ts[2][1], np.rot90(ts[1][1], 1)), '', bb)
        check(5, 'Reverse: 1st input = R(x0), 2nd input = R^-1(1st output) exactly',
              np.array_equal(tv[0][1], np.rot90(x0, 1)) and np.array_equal(tv[2][1], np.rot90(tv[1][1], -1)), '', bb)
        diff_de = float(np.mean(o_dbl != o_seq))
        check(6, 'Double: 2nd input = 1st output (unrotated); Double output != Sequential output',
              np.array_equal(td[2][1], td[1][1]) and diff_de > 0, f'pixels differing D vs E: {diff_de:.1%}', bb)
        y1 = ts[1][1]
        v = (y1.astype(np.float64) + 1) * 127.5
        off = float(np.mean(np.abs(v - np.round(v)) > 1e-3))
        check(7, '1st output passed on as float32, not quantised (share of values off the uint8 grid)',
              y1.dtype == np.float32 and ts[2][1].dtype == np.float32 and off > 0.5, f'{off:.1%} off-grid', bb)
        lo = min(t[2][1].min() for t in (ts, tv, td))
        hi = max(t[2][1].max() for t in (ts, tv, td))
        check(8, '2nd input within [-1, 1]', lo >= -1 and hi <= 1, f'[{lo:.4f}, {hi:.4f}]', bb)
        x0_ref = x_img.astype(np.float32) / 127.5 - 1
        check(9, 'single normalisation: x0 = img/127.5 - 1; 2nd input is the raw output (wide range kept)',
              np.allclose(x0, x0_ref, atol=1e-6) and hi - lo > 1.0 and np.array_equal(ts[2][1], np.rot90(y1, 1)),
              f'max |x0 - ref| {np.abs(x0 - x0_ref).max():.2g}; 2nd input span {hi - lo:.3f}', bb)

        # 15. model state: parameters unchanged, G(x0) unchanged after all other runs
        g_after = d.g_float(x0)
        par1 = sha([p.detach().cpu().numpy() for p in model.parameters()])
        buf1 = sha([b.detach().cpu().numpy() for b in model.buffers()])
        check(15, 'no contamination: parameters identical; G(x0) identical after all other pipelines',
              par0 == par1 and np.array_equal(g_first, g_after),
              f'buffers (BN/IN running stats, unused in train mode) changed: {buf0 != buf1}', bb)
        del d, model
        torch.cuda.empty_cache()

    with open(os.path.join(OUT, 'unit_checks.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    json.dump(dict(images=files, conditions=conds, all_ok=all(r['ok'] for r in rows), n=len(rows)),
              open(os.path.join(OUT, 'unit_checks.json'), 'w'), indent=1)
    print('ALL OK' if all(r['ok'] for r in rows) else 'SOME CHECKS FAILED')


def repro():
    """Group 1 (4 processes): standard + rot90 x 21 px 4 directions x 2 backbones on 100 images.
    Group 2 (8 processes): tta/double/seq/revseq x 2 backbones on 100 images of dir_a000_l21 (throughput).
    Also tiny path checks: a compound condition and the holdout data (20 images)."""
    pred = os.path.join(OUT, 'predictions')
    os.makedirs(os.path.join(pred, 'logs'), exist_ok=True)
    groups = [[('none', '', DIRS21 + ['sharp'])] + [(bb, p, DIRS21) for bb in BACKBONES for p in ('standard', 'rot90')],
              [(bb, p, ['dir_a000_l21']) for bb in BACKBONES for p in ('tta', 'double', 'seq', 'revseq')]]
    tput = []
    for gi, jobs in enumerate(groups, 1):
        t0 = time.time()
        procs = []
        for bb, p, conds in jobs:
            if bb == 'none':
                tag, model_args = 'none', []
            else:
                g_name, weights = BACKBONES[bb]
                tag, model_args = f'{bb}_{p}', ['--g_name', g_name, '--weights', weights, '--pipeline', p]
            cmd = [PY, 'scripts/evaluate.py', '--model_tag', tag, *model_args, '--conditions', *conds, '--limit', '100', '--out', 'experiments/rq4/smoke/predictions',
                   '--no_save_restored', '--jobs', '2']
            logf = open(os.path.join(pred, 'logs', f'{tag}.log'), 'w')
            procs.append((tag, conds, time.time(), subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                                                   env=dict(os.environ, OMP_NUM_THREADS='2')), logf))
        for tag, conds, ts, pr, logf in procs:
            rc = pr.wait()
            logf.close()
            tput.append(dict(group=gi, n_parallel=len(jobs), tag=tag, n_conditions=len(conds), images=100 * len(conds),
                             wall_s=round(time.time() - ts, 1), exit_code=rc))
            print(tput[-1])
        print(f'group {gi}: {time.time() - t0:.0f} s wall for {len(jobs)} processes')
        tput.append(dict(group=gi, n_parallel=len(jobs), tag='GROUP_WALL', n_conditions=sum(len(j[2]) for j in jobs),
                         images=100 * sum(len(j[2]) for j in jobs), wall_s=round(time.time() - t0, 1), exit_code=''))
    # path checks (not timed): compound condition on eval1000 and the holdout data
    path_cmds = [
        ('path_compound', [PY, 'scripts/evaluate.py', '--model_tag', 'mob_seq', '--g_name', 'fpn_mobilenet', '--weights',
                           'weights/fpn_mobilenet.h5', '--pipeline', 'seq', '--conditions', 'cdir_a045+135_l13.81+13.81',
                           '--limit', '20', '--out', 'experiments/rq4/smoke/path_check', '--no_save_restored', '--jobs', '2']),
        ('path_holdout', [PY, 'scripts/evaluate.py', '--model_tag', 'none', '--conditions', 'sharp', 'dir_a090_l21',
                          '--limit', '20', '--data', 'experiments/rq4/data/holdout791',
                          '--ann', 'experiments/rq4/data/instances_holdout791.json',
                          '--out', 'experiments/rq4/smoke/path_check', '--jobs', '2'])]
    for name, cmd in path_cmds:
        with open(os.path.join(pred, 'logs', f'{name}.log'), 'w') as logf:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
        print(name, 'exit', rc)
        tput.append(dict(group='path', n_parallel=1, tag=name, n_conditions='', images=20, wall_s='', exit_code=rc))
    with open(os.path.join(OUT, 'throughput.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(tput[0]))
        wr.writeheader()
        wr.writerows(tput)


def compare():
    from rq3_common import load_dets  # noqa: F401  (same JSON reader as RQ3)
    pred = os.path.join(OUT, 'predictions')
    src = {'standard': (os.path.join(ROOT, 'experiments', 'rq3', 'predictions'), {'mob': 'v2_mobilenet', 'inc': 'v2_inception'}),
           'rot90': (os.path.join(ROOT, 'experiments', 'rq3', 'diagnostic_rot90'),
                     {'mob': 'v2_mobilenet_rot90', 'inc': 'v2_inception_rot90'})}
    cols = ['image_id', 'file', 'psnr', 'ssim', 'lpips', 'n_det_c25', 'tp_c25', 'fp_c25', 'n_gt']
    rows, all_ok = [], True
    jobs = [('none', '', os.path.join(ROOT, 'experiments', 'rq3', 'predictions'), 'none', c) for c in DIRS21]
    jobs.append(('none', '', os.path.join(ROOT, 'experiments', 'eval'), 'none', 'sharp'))  # RQ1 sharp run
    for p, (sdir, names) in src.items():
        jobs += [(p, bb, sdir, old_tag, c) for bb, old_tag in names.items() for c in DIRS21]
    files100 = sorted(os.listdir(os.path.join(EVAL, 'sharp')))[:100]
    ids100 = [int(os.path.splitext(f)[0]) for f in files100]
    res_new = {(r['model_tag'], r['condition']): r for r in csv.DictReader(open(os.path.join(pred, 'results.csv')))}
    for p, bb, sdir, old_tag, c in jobs:
        new_tag = f'{bb}_{p}' if bb else 'none'
        old = {r['image_id']: r for r in csv.DictReader(open(os.path.join(sdir, 'per_image', f'{old_tag}__{c}.csv')))}
        new = list(csv.DictReader(open(os.path.join(pred, 'per_image', f'{new_tag}__{c}.csv'))))
        ids_ok = [int(r['image_id']) for r in new] == ids100 and len(set(r['image_id'] for r in new)) == 100
        per_ok = all(all(r[k] == old[r['image_id']][k] for k in cols) for r in new)
        n_mis = sum(any(r[k] != old[r['image_id']][k] for k in cols) for r in new)
        od = [d for d in json.load(open(os.path.join(sdir, 'detections', f'{old_tag}__{c}.json')))
              if d['image_id'] in set(ids100)]
        nd = json.load(open(os.path.join(pred, 'detections', f'{new_tag}__{c}.json')))
        key = lambda d: (d['image_id'], d['category_id'], tuple(d['bbox']), d['score'])  # noqa: E731
        det_ok = sorted(map(key, od)) == sorted(map(key, nd))
        rn = res_new[(new_tag, c)]
        tp_ok = sum(int(r['tp_c25']) for r in new) == int(rn['tp']) and \
            sum(int(r['n_gt']) for r in new) == int(rn['n_gt'])
        ok = ids_ok and per_ok and det_ok and tp_ok
        all_ok &= ok
        rows.append(dict(pipeline=p or 'none', backbone=bb, condition=c, rq3_tag=old_tag, n_images=len(new),
                         per_image_identical=per_ok, n_rows_mismatch=n_mis, detections_identical=det_ok,
                         n_det_rq3=len(od), n_det_new=len(nd), ids_ok=ids_ok, tp_sum_ok=tp_ok, ok=ok))
        print(rows[-1])
    with open(os.path.join(OUT, 'repro_compare.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    dec = dict(all_identical=all_ok, n_compared=len(rows),
               decision='reuse RQ3 0 / A (12 directional conditions) and B (21 px) and RQ1 none__sharp' if all_ok
               else 'do NOT reuse: rerun everything with the new code path',
               rule='RQ4_EXPERIMENT_PLAN.md section 4: reuse only if per-image PSNR and detections are identical')
    json.dump(dec, open(os.path.join(OUT, 'repro_decision.json'), 'w'), indent=1)
    print(dec)


if __name__ == '__main__':
    {'unit': unit, 'repro': repro, 'compare': compare}[sys.argv[1]]()
