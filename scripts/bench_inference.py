"""Per-image inference timing for DeblurGAN-v2 generators (step 2).

Measures, after warm-up, with torch.cuda.synchronize():
  - forward:     model forward pass only (input already on GPU)
  - end_to_end:  normalize + pad + H2D copy + forward + D2H copy + postprocess (no disk I/O)

Usage:
  python scripts/bench_inference.py --img test_img/000027.png \
      --models fpn_mobilenet:weights/fpn_mobilenet.h5 --out experiments/step2_inference/timing.csv
"""
import argparse
import csv
import os
import random
import statistics
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predict import Predictor  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def timed(fn, warmup, reps):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='test_img/000027.png')
    ap.add_argument('--models', nargs='+', default=['fpn_mobilenet:weights/fpn_mobilenet.h5'],
                    help='g_name:weights_path')
    ap.add_argument('--sizes', nargs='+', default=['native', '640x480'],
                    help="'native' or WxH (image is resized to this size before timing)")
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--reps', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='experiments/step2_inference/timing.csv')
    args = ap.parse_args()

    set_seed(args.seed)
    img0 = cv2.cvtColor(cv2.imread(args.img), cv2.COLOR_BGR2RGB)
    rows = []
    for spec in args.models:
        g_name, wpath = spec.split(':', 1)
        pred = Predictor(weights_path=wpath, model_name=g_name)
        n_params = sum(p.numel() for p in pred.model.parameters()) / 1e6
        for size in args.sizes:
            img = img0 if size == 'native' else cv2.resize(img0, tuple(map(int, size.split('x'))),
                                                           interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
            (x, _), _, _ = pred._preprocess(img, None)
            x = x.cuda()

            def fwd():
                with torch.no_grad():
                    pred.model(x)

            def e2e():
                pred(img, None)

            t_fwd = timed(fwd, args.warmup, args.reps)
            t_e2e = timed(e2e, args.warmup, args.reps)
            row = dict(model=g_name, weights=wpath, input_hw=f'{h}x{w}', padded_hw=f'{x.shape[2]}x{x.shape[3]}',
                       params_M=round(n_params, 2), precision='fp32',
                       forward_ms_median=round(statistics.median(t_fwd), 2),
                       forward_ms_mean=round(statistics.mean(t_fwd), 2),
                       e2e_ms_median=round(statistics.median(t_e2e), 2),
                       e2e_ms_mean=round(statistics.mean(t_e2e), 2),
                       fps_e2e=round(1000 / statistics.median(t_e2e), 1),
                       peak_vram_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
                       gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                       warmup=args.warmup, reps=args.reps)
            rows.append(row)
            print(row)
        del pred
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print('saved', args.out)


if __name__ == '__main__':
    main()
