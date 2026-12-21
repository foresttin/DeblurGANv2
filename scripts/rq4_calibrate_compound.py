"""RQ4 Exp2: PSNR-matched compound blur lengths on the CALIBRATION split only (plan section 4).

target  = mean over the 4 directions (0/45/90/135) of the mean PSNR of single 21 px blur on the calib images
compound type (a1, a2): both steps get the same length L_c; L_c is found by bisection (continuous, |dPSNR| < 0.01 dB)
          so that the calib mean PSNR of the compound blur equals the target; L_c is rounded to 2 decimals (the
          condition name carries it) and the calib PSNR of the rounded length is what is recorded.
No test / holdout image is read here.

Also: order check (a1 -> a2 vs a2 -> a1; and vs one convolution with the combined kernel) on 20 calib images.
Outputs: experiments/rq4/calibration/{compound_calibration.json, calibration_steps.csv, order_check.csv}
"""
import csv
import json
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from degradations import apply_compound, apply_condition, direction_kernel  # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'rq4', 'calibration')
TYPES = [(0, 90), (45, 135), (0, 45), (90, 45)]
IMGS = []


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def _load(paths):
    global IMGS
    cv2.setNumThreads(1)
    IMGS = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]


def _single(args):
    i, ang = args
    return psnr(apply_condition(IMGS[i], f'dir_a{ang:03d}_l21'), IMGS[i])


def _compound(args):
    i, a1, a2, L = args
    return psnr(apply_compound(IMGS[i], ((a1, L), (a2, L))), IMGS[i])


def main():
    os.makedirs(OUT, exist_ok=True)
    sp = json.load(open(os.path.join(ROOT, 'experiments', 'data', 'splits.json')))
    ann = json.load(open(os.path.join(ROOT, 'experiments', 'data', 'coco', 'annotations', 'instances_val2017.json')))
    id2file = {im['id']: im['file_name'] for im in ann['images']}
    ids = sorted(sp['calib'])
    paths = [os.path.join(ROOT, 'experiments', 'data', 'coco', 'val2017', id2file[i]) for i in ids]
    n = len(ids)
    with Pool(10, initializer=_load, initargs=(paths,)) as pool:
        single = {a: float(np.mean(pool.map(_single, [(i, a) for i in range(n)]))) for a in (0, 45, 90, 135)}
        target = float(np.mean(list(single.values())))
        print('single 21 px calib PSNR', single, 'target', round(target, 4))
        steps, res = [], {}
        for a1, a2 in TYPES:
            def mean_psnr(L):
                return float(np.mean(pool.map(_compound, [(i, a1, a2, L) for i in range(n)])))
            lo, hi = 1.0, 21.0
            p_hi = mean_psnr(hi)
            steps.append(dict(type=f'{a1}+{a2}', L=hi, mean_psnr=p_hi))
            assert p_hi < target
            for it in range(40):
                mid = (lo + hi) / 2
                p = mean_psnr(mid)
                steps.append(dict(type=f'{a1}+{a2}', L=mid, mean_psnr=p))
                if abs(p - target) < 0.01:
                    break
                lo, hi = (mid, hi) if p > target else (lo, mid)
            Lr = round(mid, 2)
            pr = mean_psnr(Lr)
            res[f'{a1}+{a2}'] = dict(a1=a1, a2=a2, length_each_step=Lr, calib_mean_psnr=pr, target=target,
                                     diff_db=pr - target, same_length_21_calib_mean_psnr=p_hi,
                                     condition=f'cdir_a{a1:03d}+{a2:03d}_l{Lr:g}+{Lr:g}',
                                     condition_same_length=f'cdir_a{a1:03d}+{a2:03d}_l21+21')
            print(res[f'{a1}+{a2}'])
    json.dump(dict(calib_image_ids=ids, n_calib=n, single_21px_calib_mean_psnr=single, target_mean_psnr=target,
                   rule='target = mean of the 4 single-direction 21 px means on calib; same length for both steps; '
                        'bisection on calib only; length rounded to 0.01 px', types=res),
              open(os.path.join(OUT, 'compound_calibration.json'), 'w'), indent=1)
    with open(os.path.join(OUT, 'calibration_steps.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['type', 'L', 'mean_psnr'])
        wr.writeheader()
        wr.writerows(steps)

    # order check on 20 calib images (both lengths)
    cv2.setNumThreads(4)
    rows = []
    for p in paths[:20]:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        for a1, a2 in TYPES:
            for L in (21.0, res[f'{a1}+{a2}']['length_each_step']):
                x = img.astype(np.float32)
                k1, k2 = direction_kernel(a1, L), direction_kernel(a2, L)
                f12 = cv2.filter2D(cv2.filter2D(x, -1, cv2.flip(k1, -1), borderType=cv2.BORDER_REFLECT), -1,
                                   cv2.flip(k2, -1), borderType=cv2.BORDER_REFLECT)
                f21 = cv2.filter2D(cv2.filter2D(x, -1, cv2.flip(k2, -1), borderType=cv2.BORDER_REFLECT), -1,
                                   cv2.flip(k1, -1), borderType=cv2.BORDER_REFLECT)
                kc = cv2.filter2D(np.pad(k1, ((k2.shape[0],) * 2, (k2.shape[1],) * 2)), -1, cv2.flip(k2, -1),
                                  borderType=cv2.BORDER_CONSTANT)
                ys, xs = np.nonzero(kc > 0)
                kc = kc[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                fc = cv2.filter2D(x, -1, cv2.flip(kc, -1), borderType=cv2.BORDER_REFLECT)
                m = int(max(k1.shape + k2.shape))  # border width affected by the boundary handling
                u12, u21 = (np.clip(np.round(v), 0, 255).astype(np.uint8) for v in (f12, f21))
                inner = (slice(m, -m), slice(m, -m))
                rows.append(dict(image=os.path.basename(p), type=f'{a1}+{a2}', L=L,
                                 max_abs_float_order=float(np.abs(f12 - f21).max()),
                                 max_abs_float_order_interior=float(np.abs(f12 - f21)[inner].max()),
                                 n_uint8_pixels_differ_order=int(np.sum(u12 != u21)),
                                 max_abs_float_vs_combined_kernel_interior=float(np.abs(f12 - fc)[inner].max()),
                                 border_px=m))
    with open(os.path.join(OUT, 'order_check.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby(['type', 'L'])[['max_abs_float_order', 'max_abs_float_order_interior', 'n_uint8_pixels_differ_order',
                                    'max_abs_float_vs_combined_kernel_interior']].max())


if __name__ == '__main__':
    main()
