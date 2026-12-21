"""RQ4 inference cost (RQ4_EXPERIMENT_PLAN.md section 7). Run ALONE on the GPU, after the accuracy runs.

  python scripts/rq4_latency.py            # all backbones x methods A-F, each in a fresh process
  python scripts/rq4_latency.py --one mob A   (internal: one measurement)

Input: the first 100 eval1000 images (file-name order) blurred with dir_a000_l21 (made in memory before timing).
Per image, measured independently for every method (no cache, no shared first pass):
  gen_ms       generator forward only: torch.cuda.Event around each model forward, summed over the passes
  pipeline_ms  restoration pipeline: normalise, pad, H2D, forward(s), D2H, crop, rotation(s), averaging, uint8,
               torch.cuda.synchronize() + perf_counter (Deblurrer.pipeline in scripts/evaluate.py, same code as
               the accuracy runs)
  e2e_ms       pipeline + YOLO11n predict on the restored image (imgsz 640, conf 0.001, same settings), synchronised.
               Blur synthesis and disk I/O are excluded.
10 warm-up images first (not timed). Peak GPU memory = torch.cuda.max_memory_allocated during the restoration
loop (generator only; YOLO is loaded afterwards), and separately during the YOLO loop.
Output: experiments/rq4/latency/{per_image_latency.csv, latency_summary.csv, environment.json}
"""
import argparse
import csv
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
OUT = os.path.join(ROOT, 'experiments', 'rq4', 'latency')
BB = {'mob': ('fpn_mobilenet', 'weights/fpn_mobilenet.h5'), 'inc': ('fpn_inception', 'weights/fpn_inception.h5')}
PIPE = {'A': 'standard', 'B': 'rot90', 'C': 'tta', 'D': 'double', 'E': 'seq', 'F': 'revseq'}
N, WARM, COND = 100, 10, 'dir_a000_l21'


def one(bb, m):
    import torch
    from degradations import apply_condition
    from evaluate import Deblurrer, set_seed
    set_seed(0)
    files = sorted(os.listdir(os.path.join(ROOT, 'experiments/data/eval1000/sharp')))
    imgs = [apply_condition(cv2.cvtColor(cv2.imread(os.path.join(ROOT, 'experiments/data/eval1000/sharp', f)),
                                         cv2.COLOR_BGR2RGB), COND) for f in files[:N]]
    d = Deblurrer(*BB[bb])
    ev_ms = []
    real_forward = d.p.model.forward

    def timed_forward(x):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        y = real_forward(x)
        e.record()
        torch.cuda.synchronize()
        ev_ms.append(s.elapsed_time(e))
        return y

    d.p.model.forward = timed_forward
    for x in imgs[:WARM]:
        d.pipeline(x, PIPE[m])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    rows, outs = [], []
    for i, x in enumerate(imgs):
        ev_ms.clear()
        out, _, pipe_ms, n = d.pipeline(x, PIPE[m])
        rows.append(dict(backbone=bb, method=m, image=files[i], n_forward=n, gen_ms=sum(ev_ms), pipeline_ms=pipe_ms))
        outs.append(out)
    peak_gen = torch.cuda.max_memory_allocated()
    from ultralytics import YOLO
    yolo = YOLO(os.path.join(ROOT, 'weights/yolo11n.pt'))
    kw = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, verbose=False)
    for x in imgs[:WARM]:
        o, _, _, _ = d.pipeline(x, PIPE[m])
        yolo.predict(o[:, :, ::-1], **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i, x in enumerate(imgs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o, _, _, _ = d.pipeline(x, PIPE[m])
        yolo.predict(o[:, :, ::-1], **kw)
        torch.cuda.synchronize()
        rows[i]['e2e_ms'] = (time.perf_counter() - t0) * 1000
        assert np.array_equal(o, outs[i])  # same output as the timed restoration loop
    peak_e2e = torch.cuda.max_memory_allocated()
    return rows, dict(peak_gen_mib=peak_gen / 2 ** 20, peak_e2e_mib=peak_e2e / 2 ** 20,
                      allocated_before_loop_mib=base / 2 ** 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one', nargs=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.one:
        rows, mem = one(*a.one)
        json.dump(dict(rows=rows, mem=mem), open(os.path.join(OUT, f'_tmp_{a.one[0]}_{a.one[1]}.json'), 'w'))
        return
    import torch
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if busy:
        sys.exit(f'GPU is not idle (pids: {busy}); the plan requires measuring alone on the GPU')
    allrows, summ = [], []
    t_start = time.time()
    for bb in BB:
        for m in PIPE:
            subprocess.check_call([sys.executable, os.path.abspath(__file__), '--one', bb, m], cwd=ROOT,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tmp = os.path.join(OUT, f'_tmp_{bb}_{m}.json')
            r = json.load(open(tmp))
            os.remove(tmp)
            allrows += r['rows']
            s = dict(backbone=bb, method=m, n_images=len(r['rows']), n_forward=r['rows'][0]['n_forward'])
            for k in ('gen_ms', 'pipeline_ms', 'e2e_ms'):
                v = np.array([x[k] for x in r['rows']])
                s.update({f'{k}_mean': v.mean(), f'{k}_median': np.median(v), f'{k}_p95': np.percentile(v, 95)})
            s['fps_pipeline'] = 1000 / s['pipeline_ms_mean']
            s['fps_e2e'] = 1000 / s['e2e_ms_mean']
            s.update(r['mem'])
            summ.append(s)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    for s in summ:
        a_ = next(x for x in summ if x['backbone'] == s['backbone'] and x['method'] == 'A')
        for k in ('gen_ms_mean', 'pipeline_ms_mean', 'e2e_ms_mean'):
            s[f'{k}_increase_vs_A_pct'] = 100 * (s[k] / a_[k] - 1)
    for name, rows in (('per_image_latency.csv', allrows), ('latency_summary.csv', summ)):
        with open(os.path.join(OUT, name), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(), n_images=N, warmup=WARM, condition=COND, batch_size=1,
                   wall_s=round(time.time() - t_start, 1)), open(os.path.join(OUT, 'environment.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
