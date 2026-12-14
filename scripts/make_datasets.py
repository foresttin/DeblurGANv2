"""Build the experiment datasets from COCO val2017 (step 3).

Stages (run in order; `all` runs every stage):
  split  : disjoint id splits -> eval (1000, images with >=1 non-crowd box), finetune (3000), calib (200)
           + COCO annotation subset for the eval split
  ft     : finetune set, linear blur only, L ~ U{5..25} px, angle ~ U[0,180)
  calib  : find trajectory max_len per level so that mean blur PSNR matches the linear blur of that level
           (on the separate calib split, never on eval images)
  eval   : eval set with linear_mid / linear_strong / traj_mid / traj_strong (+ sharp copies)
  calib5 : (direction change, 2026-12-14) five strength levels for BOTH blur types: find the linear length L
           and the trajectory max_len whose mean blur PSNR on the calib split equals each --targets value (dB)
  eval5  : eval set with {linear,traj}_<target>db for the five levels (same eval images, same per-image
           angle / trajectory draws as `eval`; only the size differs)

All randomness comes from --seed and the COCO image id, so every file can be regenerated exactly.
Within an image, mid and strong use the same angle (linear) / the same trajectory random draws (traj);
only the strength differs.

Usage:
  python scripts/make_datasets.py --stage all
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur_kernels import apply_kernel, linear_kernel, psnr, trajectory_kernel  # noqa: E402

TAG = {'ft': 1, 'linear': 2, 'traj': 3}
LEVELS = ('mid', 'strong')


def img_seed(seed, image_id, tag):
    return int(np.random.SeedSequence([seed, image_id, TAG[tag]]).generate_state(1)[0])


def stem(fn):
    return os.path.splitext(os.path.basename(fn))[0]


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def kernel_extent(k, thr=1e-3):
    """Bounding-box size (h, w) of kernel entries >= thr * max."""
    ys, xs = np.nonzero(k >= thr * k.max())
    return int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)


# ---------------------------------------------------------------------------------------------- split
def stage_split(a):
    ann = json.load(open(a.ann))
    n_boxes = {}
    for x in ann['annotations']:
        if not x['iscrowd']:
            n_boxes[x['image_id']] = n_boxes.get(x['image_id'], 0) + 1
    all_ids = sorted(im['id'] for im in ann['images'])
    rng = np.random.default_rng(a.seed)
    annotated = [i for i in all_ids if n_boxes.get(i, 0) > 0]
    eval_ids = sorted(rng.permutation(annotated)[:a.n_eval].tolist())
    rest = [i for i in all_ids if i not in set(eval_ids)]
    rest = rng.permutation(rest).tolist()
    ft_ids = sorted(rest[:a.n_ft])
    calib_ids = sorted(rest[a.n_ft:a.n_ft + a.n_calib])
    assert not (set(eval_ids) & set(ft_ids)) and not (set(eval_ids) & set(calib_ids)) and not (set(ft_ids) & set(calib_ids))
    splits = dict(seed=a.seed, source='COCO val2017', n_total=len(all_ids), n_annotated=len(annotated),
                  eval_rule='random among images with >=1 non-crowd annotation',
                  eval=eval_ids, finetune=ft_ids, calib=calib_ids)
    json.dump(splits, open(os.path.join(a.data, 'splits.json'), 'w'))

    keep = set(eval_ids)
    sub = dict(info=ann.get('info', {}), licenses=ann.get('licenses', []), categories=ann['categories'],
               images=[im for im in ann['images'] if im['id'] in keep],
               annotations=[x for x in ann['annotations'] if x['image_id'] in keep])
    os.makedirs(os.path.join(a.data, 'annotations'), exist_ok=True)
    out = os.path.join(a.data, 'annotations', f'instances_eval{a.n_eval}.json')
    json.dump(sub, open(out, 'w'))
    ft_unannotated = sum(1 for i in ft_ids if n_boxes.get(i, 0) == 0)
    print(f'[split] total={len(all_ids)} annotated={len(annotated)} -> eval={len(eval_ids)} ft={len(ft_ids)} '
          f'(no-box images in ft: {ft_unannotated}) calib={len(calib_ids)}')
    print(f'[split] eval annotations: {len(sub["annotations"])} '
          f'(non-crowd {sum(1 for x in sub["annotations"] if not x["iscrowd"])}) -> {out}')


def load_split(a):
    sp = json.load(open(os.path.join(a.data, 'splits.json')))
    ann = json.load(open(a.ann))
    id2file = {im['id']: im['file_name'] for im in ann['images']}
    return sp, id2file


def read(a, id2file, i):
    img = cv2.imread(os.path.join(a.images, id2file[i]), cv2.IMREAD_COLOR)
    assert img is not None, id2file[i]
    return img


# ------------------------------------------------------------------------------------------------- ft
def _ft_one(a, id2file, i):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(img_seed(a.seed, i, 'ft'))
    L = int(rng.integers(a.ft_min_len, a.ft_max_len + 1))
    ang = float(rng.uniform(0, 180))
    img = read(a, id2file, i)
    k = linear_kernel(L, ang)
    b = apply_kernel(img, k)
    name = stem(id2file[i]) + '.png'
    cv2.imwrite(os.path.join(a.data, 'ft3000', 'sharp', name), img)
    cv2.imwrite(os.path.join(a.data, 'ft3000', 'blur', name), b)
    return dict(image_id=i, file=name, h=img.shape[0], w=img.shape[1], blur='linear', length_px=L,
                angle_deg=round(ang, 3), psnr_blur=round(psnr(b, img), 4))


def stage_ft(a):
    sp, id2file = load_split(a)
    for d in ('sharp', 'blur'):
        os.makedirs(os.path.join(a.data, 'ft3000', d), exist_ok=True)
    rows = Parallel(n_jobs=a.jobs)(delayed(_ft_one)(a, id2file, i) for i in tqdm(sp['finetune'], desc='ft'))
    write_csv(os.path.join(a.data, 'ft3000', 'meta.csv'), rows)
    p = np.array([r['psnr_blur'] for r in rows])
    Ls = np.array([r['length_px'] for r in rows])
    print(f'[ft] n={len(rows)} L range {Ls.min()}-{Ls.max()} mean L {Ls.mean():.2f}; '
          f'blur PSNR mean {p.mean():.2f} dB (min {p.min():.2f}, max {p.max():.2f})')


# ---------------------------------------------------------------------------------------------- calib
def _calib_one(a, id2file, i, grid):
    cv2.setNumThreads(1)
    img = read(a, id2file, i)
    ang = float(np.random.default_rng(img_seed(a.seed, i, 'linear')).uniform(0, 180))
    out = dict(image_id=i)
    for lvl, L in zip(LEVELS, (a.lin_mid, a.lin_strong)):
        out[f'linear_{lvl}'] = psnr(apply_kernel(img, linear_kernel(L, ang)), img)
    s = img_seed(a.seed, i, 'traj')
    for m in grid:
        k, _ = trajectory_kernel(s, float(m))
        out[f'traj_{m:g}'] = psnr(apply_kernel(img, k), img)
    return out


def stage_calib(a):
    sp, id2file = load_split(a)
    grid = np.arange(a.grid_min, a.grid_max + 1e-9, a.grid_step)
    rows = Parallel(n_jobs=a.jobs)(delayed(_calib_one)(a, id2file, i, grid) for i in tqdm(sp['calib'], desc='calib'))
    os.makedirs(os.path.join(a.data, 'calibration'), exist_ok=True)
    write_csv(os.path.join(a.data, 'calibration', 'calib_per_image.csv'),
              [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    curve = np.array([np.mean([r[f'traj_{m:g}'] for r in rows]) for m in grid])
    res = dict(seed=a.seed, n_images=len(rows), psnr_mean_definition='mean over images of per-image PSNR (dB)',
               grid=grid.tolist(), traj_mean_psnr=curve.round(4).tolist(), levels={})
    for lvl, L in zip(LEVELS, (a.lin_mid, a.lin_strong)):
        target = float(np.mean([r[f'linear_{lvl}'] for r in rows]))
        # curve decreases with max_len; interpolate at the target (np.interp needs increasing x)
        if not (curve.min() <= target <= curve.max()):
            raise SystemExit(f'target {target:.2f} dB outside grid range {curve.min():.2f}-{curve.max():.2f}')
        if np.any(np.diff(curve) > 0):
            print('[calib] warning: curve not strictly decreasing; using first crossing')
        j = int(np.argmax(curve <= target))  # first grid index at/below target
        m0, m1, c0, c1 = grid[j - 1], grid[j], curve[j - 1], curve[j]
        max_len = float(m0 + (target - c0) * (m1 - m0) / (c1 - c0))
        res['levels'][lvl] = dict(linear_length_px=L, linear_mean_psnr=round(target, 4),
                                  traj_max_len_px=round(max_len, 1))
        print(f'[calib] {lvl}: linear L={L}px mean PSNR {target:.2f} dB -> traj max_len {max_len:.1f}px')
    json.dump(res, open(os.path.join(a.data, 'calibration', 'calibration.json'), 'w'), indent=1)


# ----------------------------------------------------------------------------------------------- eval
def _eval_one(a, id2file, i, cal):
    cv2.setNumThreads(1)
    img = read(a, id2file, i)
    name = stem(id2file[i]) + '.png'
    cv2.imwrite(os.path.join(a.data, 'eval1000', 'sharp', name), img)
    ang = float(np.random.default_rng(img_seed(a.seed, i, 'linear')).uniform(0, 180))
    s = img_seed(a.seed, i, 'traj')
    rows, kernels = [], {}
    for lvl in LEVELS:
        L = cal['levels'][lvl]['linear_length_px']
        m = cal['levels'][lvl]['traj_max_len_px']
        for blur, (k, extra) in (('linear', (linear_kernel(L, ang), dict(length_px=L, angle_deg=round(ang, 3)))),
                                 ('traj', _traj(s, m))):
            b = apply_kernel(img, k)
            cond = f'{blur}_{lvl}'
            cv2.imwrite(os.path.join(a.data, 'eval1000', cond, name), b)
            kh, kw = kernel_extent(k)
            rows.append(dict(image_id=i, file=name, h=img.shape[0], w=img.shape[1], condition=cond, blur=blur,
                             level=lvl, length_px=extra.get('length_px', ''), angle_deg=extra.get('angle_deg', ''),
                             traj_max_len_px=extra.get('max_len', ''), traj_expl=extra.get('expl', ''),
                             kernel_extent_h=kh, kernel_extent_w=kw, psnr_blur=round(psnr(b, img), 4)))
            kernels[cond] = k.astype(np.float16)
    return rows, (i, kernels)


def _traj(seed, max_len):
    k, expl = trajectory_kernel(seed, max_len)
    return k, dict(max_len=max_len, expl=expl)


def stage_eval(a):
    sp, id2file = load_split(a)
    cal = json.load(open(os.path.join(a.data, 'calibration', 'calibration.json')))
    conds = [f'{b}_{l}' for l in LEVELS for b in ('linear', 'traj')]
    for d in ['sharp'] + conds:
        os.makedirs(os.path.join(a.data, 'eval1000', d), exist_ok=True)
    out = Parallel(n_jobs=a.jobs)(delayed(_eval_one)(a, id2file, i, cal) for i in tqdm(sp['eval'], desc='eval'))
    rows = [r for rs, _ in out for r in rs]
    write_csv(os.path.join(a.data, 'eval1000', 'meta.csv'), rows)
    np.savez_compressed(os.path.join(a.data, 'eval1000', 'kernels.npz'),
                        **{f'{c}/{i}': ks[c] for _, (i, ks) in out for c in conds})
    summary = []
    for lvl in LEVELS:
        for blur in ('linear', 'traj'):
            sel = [r for r in rows if r['blur'] == blur and r['level'] == lvl]
            p = np.array([r['psnr_blur'] for r in sel])
            ext = np.array([max(r['kernel_extent_h'], r['kernel_extent_w']) for r in sel])
            summary.append(dict(level=lvl, blur=blur, n=len(sel),
                                param=(f"L={cal['levels'][lvl]['linear_length_px']}px" if blur == 'linear'
                                       else f"max_len={cal['levels'][lvl]['traj_max_len_px']}px"),
                                psnr_mean=round(p.mean(), 3), psnr_std=round(p.std(), 3),
                                psnr_median=round(float(np.median(p)), 3),
                                kernel_extent_mean_px=round(ext.mean(), 2)))
    write_csv(os.path.join(a.data, 'eval1000', 'summary.csv'), summary)
    for s in summary:
        print('[eval]', s)


# ------------------------------------------------------------------------- calib5 / eval5 (5 levels)
def _grid(spec):
    """'a:b:step,b:c:step,...' -> sorted unique sizes (inclusive ends)."""
    g = []
    for part in spec.split(','):
        lo, hi, st = (float(x) for x in part.split(':'))
        g += np.arange(lo, hi + 1e-9, st).round(4).tolist()
    return np.array(sorted(set(g)))


def _size_for_target(grid, curve, target):
    """Interpolate the kernel size whose mean PSNR equals target (curve decreases with size; first crossing)."""
    if not (curve.min() <= target <= curve.max()):
        raise SystemExit(f'target {target:.2f} dB outside grid range {curve.min():.2f}-{curve.max():.2f}')
    j = int(np.argmax(curve <= target))
    if j == 0:
        return float(grid[0])
    m0, m1, c0, c1 = grid[j - 1], grid[j], curve[j - 1], curve[j]
    return float(m0 + (target - c0) * (m1 - m0) / (c1 - c0))


def _kernels5(a, i, sizes):
    """Per image: the same angle / trajectory draws as stage `eval`; only the size changes."""
    ang = float(np.random.default_rng(img_seed(a.seed, i, 'linear')).uniform(0, 180))
    s = img_seed(a.seed, i, 'traj')
    out = {}
    for t, (L, m) in sizes.items():
        out[('linear', t)] = (linear_kernel(L, ang), dict(length_px=round(L, 3), angle_deg=round(ang, 3)))
        k, expl = trajectory_kernel(s, m)
        out[('traj', t)] = (k, dict(max_len=round(m, 3), expl=expl))
    return out


def _calib5_one(a, id2file, i, lin_grid, traj_grid):
    cv2.setNumThreads(1)
    img = read(a, id2file, i)
    ang = float(np.random.default_rng(img_seed(a.seed, i, 'linear')).uniform(0, 180))
    s = img_seed(a.seed, i, 'traj')
    out = dict(image_id=i)
    for L in lin_grid:
        out[f'linear_{L:g}'] = psnr(apply_kernel(img, linear_kernel(float(L), ang)), img)
    for m in traj_grid:
        out[f'traj_{m:g}'] = psnr(apply_kernel(img, trajectory_kernel(s, float(m))[0]), img)
    return out


def _verify5_one(a, id2file, i, sizes):
    cv2.setNumThreads(1)
    img = read(a, id2file, i)
    return {f'{b}_{t:g}': psnr(apply_kernel(img, k), img) for (b, t), (k, _) in _kernels5(a, i, sizes).items()}


def stage_calib5(a):
    sp, id2file = load_split(a)
    lin_grid, traj_grid = _grid(a.lin_grid5), _grid(a.traj_grid5)
    rows = Parallel(n_jobs=a.jobs)(delayed(_calib5_one)(a, id2file, i, lin_grid, traj_grid)
                                   for i in tqdm(sp['calib'], desc='calib5'))
    os.makedirs(os.path.join(a.data, 'calibration'), exist_ok=True)
    write_csv(os.path.join(a.data, 'calibration', 'calib5_per_image.csv'),
              [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    curves = {b: np.array([np.mean([r[f'{b}_{m:g}'] for r in rows]) for m in g])
              for b, g in (('linear', lin_grid), ('traj', traj_grid))}
    for b, c in curves.items():
        if np.any(np.diff(c) > 0):
            print(f'[calib5] note: {b} mean-PSNR curve is not strictly decreasing at '
                  f'{int(np.sum(np.diff(c) > 0))} grid steps; using the first crossing')
    sizes = {t: (_size_for_target(lin_grid, curves['linear'], t), _size_for_target(traj_grid, curves['traj'], t))
             for t in a.targets}
    # check: re-blur the calib images at the interpolated sizes and measure the actual mean PSNR
    ver = Parallel(n_jobs=a.jobs)(delayed(_verify5_one)(a, id2file, i, sizes) for i in tqdm(sp['calib'], desc='verify'))
    res = dict(seed=a.seed, n_images=len(rows), psnr_mean_definition='mean over images of per-image PSNR (dB)',
               targets_db=list(a.targets), linear_grid=lin_grid.tolist(),
               linear_mean_psnr=curves['linear'].round(4).tolist(), traj_grid=traj_grid.tolist(),
               traj_mean_psnr=curves['traj'].round(4).tolist(), levels={})
    for t, (L, m) in sizes.items():
        lv = float(np.mean([v[f'linear_{t:g}'] for v in ver]))
        tv = float(np.mean([v[f'traj_{t:g}'] for v in ver]))
        res['levels'][f'{t:g}'] = dict(target_db=t, linear_length_px=round(L, 3), linear_calib_mean_psnr=round(lv, 4),
                                       traj_max_len_px=round(m, 3), traj_calib_mean_psnr=round(tv, 4))
        print(f'[calib5] target {t:g} dB: linear L={L:.3f}px (calib mean {lv:.3f} dB) | '
              f'traj max_len={m:.3f}px (calib mean {tv:.3f} dB)')
    json.dump(res, open(os.path.join(a.data, 'calibration', 'calibration_5level.json'), 'w'), indent=1)


def _eval5_one(a, id2file, i, sizes):
    cv2.setNumThreads(1)
    img = read(a, id2file, i)
    name = stem(id2file[i]) + '.png'
    rows, kernels = [], {}
    for (blur, t), (k, extra) in _kernels5(a, i, sizes).items():
        cond = f'{blur}_{t:g}db'
        b = apply_kernel(img, k)
        cv2.imwrite(os.path.join(a.data, 'eval1000', cond, name), b)
        kh, kw = kernel_extent(k)
        rows.append(dict(image_id=i, file=name, h=img.shape[0], w=img.shape[1], condition=cond, blur=blur,
                         target_db=t, length_px=extra.get('length_px', ''), angle_deg=extra.get('angle_deg', ''),
                         traj_max_len_px=extra.get('max_len', ''), traj_expl=extra.get('expl', ''),
                         kernel_extent_h=kh, kernel_extent_w=kw, psnr_blur=round(psnr(b, img), 4)))
        kernels[cond] = k.astype(np.float16)
    return rows, (i, kernels)


def stage_eval5(a):
    sp, id2file = load_split(a)
    cal = json.load(open(os.path.join(a.data, 'calibration', 'calibration_5level.json')))
    sizes = {lv['target_db']: (lv['linear_length_px'], lv['traj_max_len_px']) for lv in cal['levels'].values()}
    conds = [f'{b}_{t:g}db' for t in sizes for b in ('linear', 'traj')]
    for d in conds:
        os.makedirs(os.path.join(a.data, 'eval1000', d), exist_ok=True)
    out = Parallel(n_jobs=a.jobs)(delayed(_eval5_one)(a, id2file, i, sizes) for i in tqdm(sp['eval'], desc='eval5'))
    rows = [r for rs, _ in out for r in rs]
    write_csv(os.path.join(a.data, 'eval1000', 'meta_5level.csv'), rows)
    np.savez_compressed(os.path.join(a.data, 'eval1000', 'kernels_5level.npz'),
                        **{f'{c}/{i}': ks[c] for _, (i, ks) in out for c in conds})
    summary = []
    for t in sizes:
        for blur in ('linear', 'traj'):
            sel = [r for r in rows if r['blur'] == blur and r['target_db'] == t]
            p = np.array([r['psnr_blur'] for r in sel])
            ext = np.array([max(r['kernel_extent_h'], r['kernel_extent_w']) for r in sel])
            lv = cal['levels'][f'{t:g}']
            summary.append(dict(condition=f'{blur}_{t:g}db', target_db=t, blur=blur, n=len(sel),
                                param=(f"L={lv['linear_length_px']}px" if blur == 'linear'
                                       else f"max_len={lv['traj_max_len_px']}px"),
                                calib_psnr_mean=lv[f'{blur}_calib_mean_psnr'],
                                psnr_mean=round(p.mean(), 3), psnr_std=round(p.std(), 3),
                                psnr_median=round(float(np.median(p)), 3),
                                kernel_extent_mean_px=round(ext.mean(), 2),
                                kernel_extent_max_px=int(ext.max())))
    write_csv(os.path.join(a.data, 'eval1000', 'summary_5level.csv'), summary)
    for s_ in summary:
        print('[eval5]', s_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['all', 'split', 'ft', 'calib', 'eval', 'calib5', 'eval5'])
    ap.add_argument('--data', default='experiments/data')
    ap.add_argument('--images', default='experiments/data/coco/val2017')
    ap.add_argument('--ann', default='experiments/data/coco/annotations/instances_val2017.json')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_eval', type=int, default=1000)
    ap.add_argument('--n_ft', type=int, default=3000)
    ap.add_argument('--n_calib', type=int, default=200)
    ap.add_argument('--ft_min_len', type=int, default=5)
    ap.add_argument('--ft_max_len', type=int, default=25)
    ap.add_argument('--lin_mid', type=int, default=11)
    ap.add_argument('--lin_strong', type=int, default=21)
    ap.add_argument('--grid_min', type=float, default=4)
    ap.add_argument('--grid_max', type=float, default=100)
    ap.add_argument('--grid_step', type=float, default=2)
    ap.add_argument('--targets', type=float, nargs='+', default=[28, 26, 24, 22, 20],
                    help='calib5/eval5: target mean blur PSNR (dB) per level')
    ap.add_argument('--lin_grid5', default='1:10:0.25,10:30:0.5,30:120:1',
                    help='calib5: linear length grid, "lo:hi:step,..." (px)')
    ap.add_argument('--traj_grid5', default='2:40:1,40:100:2,100:200:5,200:600:10',
                    help='calib5: trajectory max_len grid, "lo:hi:step,..." (px)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    stages = ['split', 'ft', 'calib', 'eval'] if a.stage == 'all' else [a.stage]
    for s in stages:
        globals()[f'stage_{s}'](a)


if __name__ == '__main__':
    main()
