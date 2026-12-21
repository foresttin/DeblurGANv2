"""RQ4 runner: rotation-based inference pipelines x blur conditions -> evaluate.py -> YOLO11n.

Order = RQ4_EXPERIMENT_PLAN.md section 10 (tiers T1..T6). Jobs are started in that order on a pool of
--workers concurrent evaluate.py processes (one process = one backbone x pipeline x a few conditions, so the
models are loaded once per job). Resumable: a (model_tag, condition) pair is skipped when that output's
results.csv has it with the full image count AND its detections JSON exists.

Reused runs (verified bit-identical by scripts/rq4_smoke.py, experiments/rq4/smoke/repro_decision.json) are
NOT rerun; they are listed in experiments/rq4/predictions/reuse_map.csv with their source files:
  none x 12 directional conditions (RQ3), {mob,inc}_standard x 12 directional conditions (RQ3 v2_*),
  {mob,inc}_rot90 x 21 px 4 directions (RQ3 rotation diagnostic), none x sharp (RQ1 experiments/eval).

  python scripts/run_rq4.py --dry_run          # list the jobs
  python scripts/run_rq4.py --workers 10       # run everything (resumable)
  python scripts/run_rq4.py --tiers T1 T2      # only some tiers

Tags: none, {mob|inc}_{standard|rot90|tta|double|seq|revseq} (A, B, C, D, E, F in the plan).
Outputs: experiments/rq4/predictions (eval1000), experiments/rq4/holdout/predictions (holdout 791):
results.csv, per_image/, detections/, logs/{run_log.csv, <job>.log}, logs/gpu_log.csv.
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
RQ4 = os.path.join(ROOT, 'experiments', 'rq4')
DATASETS = {
    'eval': dict(out='experiments/rq4/predictions', n=1000, args=[]),
    'holdout': dict(out='experiments/rq4/holdout/predictions', n=791,
                    args=['--data', 'experiments/rq4/data/holdout791',
                          '--ann', 'experiments/rq4/data/instances_holdout791.json']),
}
BACKBONES = {'mob': ('fpn_mobilenet', 'weights/fpn_mobilenet.h5'), 'inc': ('fpn_inception', 'weights/fpn_inception.h5')}
TWO = ['tta', 'double', 'seq', 'revseq']  # C, D, E, F
ALL = ['standard', 'rot90'] + TWO        # A .. F


def d(angle, length):
    return f'dir_a{angle:03d}_l{length}'


DIR21 = [d(a, 21) for a in (0, 45, 90, 135)]
DIR11 = [d(a, 11) for a in (0, 45, 90, 135)]
DIR31 = [d(a, 31) for a in (0, 45, 90, 135)]


def compound_conditions():
    cal = json.load(open(os.path.join(RQ4, 'calibration', 'compound_calibration.json')))['types']
    order = ['0+90', '45+135', '0+45', '90+45']
    return [cal[k]['condition'] for k in order], [cal[k]['condition_same_length'] for k in order]


def jobs():
    cmp_psnr, cmp_same = compound_conditions()
    J = []  # (tier, dataset, tag, conditions)
    for p in TWO:                                                    # T1 Exp1 21 px, C-F
        for bb in BACKBONES:
            J.append(('T1', 'eval', f'{bb}_{p}', DIR21))
    J.append(('T2', 'holdout', 'none', DIR21 + ['sharp']))           # T2 holdout: 0, A, C, D, E
    for p in ['standard', 'tta', 'double', 'seq']:
        for bb in BACKBONES:
            J.append(('T2', 'holdout', f'{bb}_{p}', DIR21))
    J.append(('T3', 'eval', 'none', cmp_psnr))                       # T3 Exp2 PSNR-matched compound
    for p in ALL:
        for bb in BACKBONES:
            J.append(('T3', 'eval', f'{bb}_{p}', cmp_psnr))
    for conds in (DIR11, DIR31):                                     # T4 Exp1 11 / 31 px, B-F
        for p in ['rot90'] + TWO:
            for bb in BACKBONES:
                J.append(('T4', 'eval', f'{bb}_{p}', conds))
    for p in ALL:                                                    # T5 Exp3 sharp, A-F
        for bb in BACKBONES:
            J.append(('T5', 'eval', f'{bb}_{p}', ['sharp']))
    J.append(('T6', 'eval', 'none', cmp_same))                       # T6 Exp2 same length 21 + 21
    for p in ALL:
        for bb in BACKBONES:
            J.append(('T6', 'eval', f'{bb}_{p}', cmp_same))
    return J


def done_pairs(ds):
    out_dir = os.path.join(ROOT, DATASETS[ds]['out'])
    path = os.path.join(out_dir, 'results.csv')
    done = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path, newline='')):
            if r.get('n_images') == str(DATASETS[ds]['n']) and os.path.exists(
                    os.path.join(out_dir, 'detections', f"{r['model_tag']}__{r['condition']}.json")):
                done.add((r['model_tag'], r['condition']))
    return done


def command(ds, tag, conds, n_jobs):
    cmd = [PY, 'scripts/evaluate.py', '--model_tag', tag]
    if tag != 'none':
        bb, p = tag.split('_', 1)
        g_name, weights = BACKBONES[bb]
        cmd += ['--g_name', g_name, '--weights', weights, '--pipeline', p]
    return cmd + ['--conditions', *conds, '--out', DATASETS[ds]['out'], *DATASETS[ds]['args'],
                  '--no_save_restored', '--jobs', str(n_jobs)]


def log_row(ds, row):
    path = os.path.join(ROOT, DATASETS[ds]['out'], 'logs', 'run_log.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


def gpu_sampler(stop, path, every=30):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        if new:
            f.write('time,memory_used_mib,utilization_gpu_pct,n_running\n')
        while not stop.is_set():
            try:
                q = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                             '--format=csv,noheader,nounits'], text=True).strip().split(', ')
                f.write(f'{datetime.datetime.now().isoformat(timespec="seconds")},{q[0]},{q[1]},'
                        f'{threading.active_count()}\n')
                f.flush()
            except Exception:
                pass
            stop.wait(every)


def write_reuse_map():
    rows = []
    src3, rot3, rq1 = 'experiments/rq3/predictions', 'experiments/rq3/diagnostic_rot90', 'experiments/eval'
    for c in DIR11 + DIR21 + DIR31:
        rows.append(dict(rq4_tag='none', condition=c, source_dir=src3, source_tag='none'))
        for bb, old in (('mob', 'v2_mobilenet'), ('inc', 'v2_inception')):
            rows.append(dict(rq4_tag=f'{bb}_standard', condition=c, source_dir=src3, source_tag=old))
    for c in DIR21:
        for bb, old in (('mob', 'v2_mobilenet_rot90'), ('inc', 'v2_inception_rot90')):
            rows.append(dict(rq4_tag=f'{bb}_rot90', condition=c, source_dir=rot3, source_tag=old))
    rows.append(dict(rq4_tag='none', condition='sharp', source_dir=rq1, source_tag='none'))
    for r in rows:
        r['per_image'] = f"{r['source_dir']}/per_image/{r['source_tag']}__{r['condition']}.csv"
        r['detections'] = f"{r['source_dir']}/detections/{r['source_tag']}__{r['condition']}.json"
        assert os.path.exists(os.path.join(ROOT, r['per_image'])) and os.path.exists(os.path.join(ROOT, r['detections']))
        r['verified_by'] = 'experiments/rq4/smoke/repro_compare.csv (100-image bit-identical reproduction)'
    path = os.path.join(ROOT, DATASETS['eval']['out'], 'reuse_map.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return {(r['rq4_tag'], r['condition']) for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=2, help='CPU workers for SSIM per process')
    ap.add_argument('--tiers', nargs='+', default=['T1', 'T2', 'T3', 'T4', 'T5', 'T6'])
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    dec = json.load(open(os.path.join(RQ4, 'smoke', 'repro_decision.json')))
    assert dec['all_identical'], 'reuse not verified: see experiments/rq4/smoke/repro_decision.json'
    reused = write_reuse_map()
    for ds in DATASETS:
        os.makedirs(os.path.join(ROOT, DATASETS[ds]['out'], 'logs'), exist_ok=True)
    queue = []
    for tier, ds, tag, conds in jobs():
        if tier not in a.tiers:
            continue
        done = done_pairs(ds)
        todo = [c for c in conds if (tag, c) not in done and not (ds == 'eval' and (tag, c) in reused)]
        if todo:
            queue.append((tier, ds, tag, todo))
    n_runs = sum(len(q[3]) for q in queue)
    print(f'{len(queue)} jobs, {n_runs} runs to do; {len(reused)} reused runs listed in reuse_map.csv')
    if a.dry_run:
        for q in queue:
            print(*q[:3], len(q[3]), ' '.join(q[3]))
        return
    stop = threading.Event()
    th = threading.Thread(target=gpu_sampler, args=(stop, os.path.join(ROOT, DATASETS['eval']['out'], 'logs',
                                                                        'gpu_log.csv')), daemon=True)
    th.start()
    t_all = time.time()
    running, finished = [], []
    while queue or running:
        while queue and len(running) < a.workers:
            tier, ds, tag, todo = queue.pop(0)
            cmd = command(ds, tag, todo, a.jobs)
            name = f'{tier}_{ds}_{tag}_{todo[0]}'
            logf = open(os.path.join(ROOT, DATASETS[ds]['out'], 'logs', f'{name}.log'), 'a')
            logf.write(f'\n===== {datetime.datetime.now().isoformat(timespec="seconds")} {" ".join(cmd[1:])}\n')
            logf.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, OMP_NUM_THREADS='2'))
            running.append((tier, ds, tag, todo, cmd, time.time(), p, logf))
            print(f'[start {datetime.datetime.now():%H:%M:%S}] {tier} {ds} {tag} x{len(todo)}', flush=True)
        time.sleep(5)
        for job in list(running):
            tier, ds, tag, todo, cmd, t0, p, logf = job
            rc = p.poll()
            if rc is None:
                continue
            running.remove(job)
            logf.close()
            log_row(ds, dict(tier=tier, model_tag=tag, n_conditions=len(todo), conditions=' '.join(todo),
                             command=' '.join(['python'] + cmd[1:]),
                             start=datetime.datetime.fromtimestamp(t0).isoformat(timespec='seconds'),
                             end=datetime.datetime.now().isoformat(timespec='seconds'),
                             wall_s=round(time.time() - t0, 1), exit_code=rc, workers=a.workers))
            finished.append(rc)
            print(f'[end   {datetime.datetime.now():%H:%M:%S}] {tier} {ds} {tag}: exit {rc}, {time.time() - t0:.0f} s '
                  f'({len(queue)} queued, {len(running)} running)', flush=True)
    stop.set()
    left = []
    for tier, ds, tag, conds in jobs():
        if tier in a.tiers:
            done = done_pairs(ds)
            left += [(ds, tag, c) for c in conds if (tag, c) not in done and not (ds == 'eval' and (tag, c) in reused)]
    print(f'total wall {time.time() - t_all:.0f} s; failed jobs: {sum(1 for r in finished if r)}; '
          f'incomplete runs: {left if left else "none"}')


if __name__ == '__main__':
    main()
