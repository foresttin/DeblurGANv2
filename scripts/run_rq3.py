"""RQ3 STEP 3 runner: directional linear blur x {none, DeblurGAN-v2 MobileNet, Inception} -> YOLO11n.

Resumable: a (model_tag, condition) pair is skipped when experiments/rq3/predictions/results.csv already
has it with n_images == 1000 AND its detections JSON exists. Conditions run in the priority order of the
RQ3 spec: (1) 21 px 0/90, (2) 21 px 45/135, (3) 11 and 31 px, all angles.

  python scripts/run_rq3.py                 # all three methods in parallel (one process each)
  python scripts/run_rq3.py --methods none  # just one method
  python scripts/run_rq3.py --dry_run       # print what would run

Every launched command, its start/end time and exit code go to predictions/logs/run_log.csv; the
stdout/stderr of each process to predictions/logs/<tag>.log. Evaluation settings are evaluate.py's
defaults (the same as RQ1/RQ2: imgsz 640, conf 0.001, NMS IoU 0.7, max_det 300, seed 0, fp32,
DeblurGAN generator in the original train-mode BN as in predict.py).
"""
import argparse
import csv
import datetime
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, 'experiments', 'rq3', 'predictions')
PY = sys.executable
N_IMAGES = 1000

METHODS = {
    'none': [],
    'v2_mobilenet': ['--g_name', 'fpn_mobilenet', '--weights', 'weights/fpn_mobilenet.h5'],
    'v2_inception': ['--g_name', 'fpn_inception', '--weights', 'weights/fpn_inception.h5'],
}


def cond(angle, length):
    return f'dir_a{angle:03d}_l{length}'


PRIORITY = ([cond(a, 21) for a in (0, 90)] + [cond(a, 21) for a in (45, 135)]
            + [cond(a, L) for L in (11, 31) for a in (0, 45, 90, 135)])


def done_pairs():
    path = os.path.join(PRED, 'results.csv')
    out = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path, newline='')):
            if r.get('n_images') == str(N_IMAGES) and os.path.exists(
                    os.path.join(PRED, 'detections', f"{r['model_tag']}__{r['condition']}.json")):
                out.add((r['model_tag'], r['condition']))
    return out


def log_row(row):
    path = os.path.join(PRED, 'logs', 'run_log.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=list(METHODS))
    ap.add_argument('--jobs', type=int, default=4, help='CPU workers for SSIM per process')
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.join(PRED, 'logs'), exist_ok=True)
    done = done_pairs()
    procs = []
    for tag in a.methods:
        todo = [c for c in PRIORITY if (tag, c) not in done]
        if not todo:
            print(f'[skip] {tag}: all {len(PRIORITY)} conditions complete')
            continue
        cmd = [PY, 'scripts/evaluate.py', '--model_tag', tag, *METHODS[tag], '--conditions', *todo,
               '--out', 'experiments/rq3/predictions', '--no_save_restored', '--jobs', str(a.jobs)]
        print(f'[run] {tag}: {len(todo)} conditions -> {" ".join(cmd[1:])}')
        if a.dry_run:
            continue
        logf = open(os.path.join(PRED, 'logs', f'{tag}.log'), 'a')
        logf.write(f'\n===== {datetime.datetime.now().isoformat(timespec="seconds")} {" ".join(cmd)}\n')
        logf.flush()
        procs.append((tag, todo, cmd, time.time(), subprocess.Popen(cmd, cwd=ROOT, stdout=logf,
                                                                    stderr=subprocess.STDOUT), logf))
    for tag, todo, cmd, t0, p, logf in procs:
        rc = p.wait()
        logf.close()
        log_row(dict(model_tag=tag, n_conditions=len(todo), conditions=' '.join(todo),
                     command=' '.join(os.path.relpath(c, ROOT) if c == PY else c for c in cmd),
                     start=datetime.datetime.fromtimestamp(t0).isoformat(timespec='seconds'),
                     end=datetime.datetime.now().isoformat(timespec='seconds'),
                     wall_s=round(time.time() - t0, 1), exit_code=rc))
        print(f'[end] {tag}: exit {rc}, {time.time() - t0:.0f} s')
    left = [(t, c) for t in a.methods for c in PRIORITY if (t, c) not in done_pairs()]
    print('incomplete pairs:', left if left else 'none')


if __name__ == '__main__':
    main()
