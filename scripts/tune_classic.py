"""Choose the Wiener `nsr` and the Richardson-Lucy iteration count on the CALIBRATION split (never eval images).

For each of the 200 calibration images and each of the 10 question-1 conditions ({linear,traj} x 5 levels), the
image is blurred with its known kernel (same recipe as the eval sets), restored with every candidate parameter,
and PSNR to the sharp image is measured. The chosen value maximizes the mean PSNR over all 10 conditions
(one global value per method, used for every condition).

Output: experiments/q1_data/classic_params.json (chosen values + the full table)
Usage:  python scripts/tune_classic.py
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur_kernels import apply_kernel, psnr  # noqa: E402
from classic_deconv import _pad, richardson_lucy, wiener  # noqa: E402
from degradations import known_kernel  # noqa: E402

CONDS = [f'{b}_{t}db' for t in (28, 26, 24, 22, 20) for b in ('linear', 'traj')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='experiments/data')
    ap.add_argument('--images', default='experiments/data/coco/val2017')
    ap.add_argument('--nsr', type=float, nargs='+', default=[1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2])
    ap.add_argument('--iters', type=int, nargs='+', default=[10, 20, 30, 50, 75, 100, 150, 200])
    ap.add_argument('--out', default='experiments/q1_data/classic_params.json')
    a = ap.parse_args()
    sp = json.load(open(os.path.join(a.data, 'splits.json')))
    ann = json.load(open(os.path.join(a.data, 'coco', 'annotations', 'instances_val2017.json')))
    id2file = {im['id']: im['file_name'] for im in ann['images']}

    W = {(c, n): [] for c in CONDS for n in a.nsr}
    R = {(c, n): [] for c in CONDS for n in a.iters}
    for i in tqdm(sp['calib'], desc='tune'):
        sharp = cv2.imread(os.path.join(a.images, id2file[i]))
        for c in CONDS:
            k = known_kernel(c, i)
            blur = cv2.cvtColor(apply_kernel(sharp, k), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(blur).cuda().permute(2, 0, 1).float() / 255.0
            p = min(max(k.shape), x.shape[1] - 1, x.shape[2] - 1)
            y = _pad(x, p)
            to_img = lambda z: cv2.cvtColor((z[:, p:-p, p:-p].clamp(0, 1) * 255).round().byte()  # noqa: E731
                                            .permute(1, 2, 0).cpu().numpy(), cv2.COLOR_RGB2BGR)
            with torch.no_grad():
                for n in a.nsr:
                    W[(c, n)].append(psnr(to_img(wiener(y, k, n)), sharp))
                _, rec = richardson_lucy(y, k, max(a.iters), record=set(a.iters))
                for n in a.iters:
                    R[(c, n)].append(psnr(to_img(rec[n]), sharp))

    def table(D, grid):
        return {f'{n:g}': {c: round(float(np.mean(D[(c, n)])), 4) for c in CONDS} | {
            'mean_over_conditions': round(float(np.mean([np.mean(D[(c, n)]) for c in CONDS])), 4)} for n in grid}

    tw, tr = table(W, a.nsr), table(R, a.iters)
    best_w = max(a.nsr, key=lambda n: tw[f'{n:g}']['mean_over_conditions'])
    best_r = max(a.iters, key=lambda n: tr[f'{n:g}']['mean_over_conditions'])
    res = dict(split='calib (200 images, never eval)', criterion='mean over the 10 conditions of mean per-image PSNR',
               wiener=dict(nsr=best_w, table=tw), rl=dict(iters=best_r, table=tr))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('wiener nsr:', {k: v['mean_over_conditions'] for k, v in tw.items()}, '-> best', best_w)
    print('rl iters  :', {k: v['mean_over_conditions'] for k, v in tr.items()}, '-> best', best_r)


if __name__ == '__main__':
    main()
