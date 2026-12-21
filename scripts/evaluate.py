"""Evaluation for step 4: (restoration model or none) x (test condition) -> one row in results.csv.

Conditions: sharp, linear_mid, linear_strong, traj_mid, traj_strong  (experiments/data/eval1000/<condition>)
  + (RQ3) dir_a<deg>_l<L>: sharp image blurred on the fly with one linear kernel (scripts/degradations.py)
  + (direction change) {linear,traj}_{28,26,24,22,20}db, and noisy variants '<blur>_<t>db+sp<d>' / '+g<s>' whose
    noise is added on the fly (scripts/degradations.py; nothing extra on disk)

Restoration (--method; the YOLO input is the restored image)
  none   : the condition image itself (optionally after --pre)
  v2     : DeblurGAN-v2 via predict.Predictor (--g_name, --weights)
  wiener / rl : non-blind deconvolution GIVEN the true kernel (scripts/classic_deconv.py), parameters from
           --classic_params (tuned on the calibration split)
  --pre median3 : 3x3 median filter (cv2.medianBlur, per channel) before the method; its time is in deblur_e2e_ms

Metrics
  restoration (vs sharp, full image, RGB uint8):
    psnr   : 10 log10(255^2 / MSE) per image, then mean over images
    ssim   : skimage structural_similarity, Wang et al. settings (gaussian window sigma=1.5,
             use_sample_covariance=False, data_range=255, channel_axis=2), mean over images
    lpips  : LPIPS v0.1, AlexNet, inputs scaled to [-1, 1], mean over images
  detection (YOLO -> pycocotools COCOeval bbox on the 1000 eval images):
    map50_95, map50, map_small, map_medium, map_large : COCOeval stats[0], [1], [3], [4], [5]
    ar100      : COCOeval stats[8] (recall averaged over IoU .50:.95, max 100 dets)
    precision_c{conf}, recall_c{conf} : micro-averaged over all classes, from COCOeval matching at
                 IoU 0.5 (area all, max 100 dets/img), counting detections with score >= --pr_conf
                 (crowd / ignored matches are excluded, as in COCOeval)
  speed:
    deblur_fwd_ms : model forward only (input already on GPU), torch.cuda.synchronize() around it
    deblur_e2e_ms : normalize + pad + H2D + forward + D2H + postprocess (Predictor.__call__), no disk I/O
    yolo_ms       : YOLO predict call per image (pre + inference + NMS)

Outputs (under --out, default experiments/eval):
  results.csv                         one row per (model_tag, condition); a rerun replaces that row
  per_image/<tag>__<cond>.csv         per-image metrics
  detections/<tag>__<cond>.json       COCO-format detections
  restored/<tag>/<cond>/*.png         restored images (only when a model is used; with --save_ids only those
                                      images, and also the processed input when --method none)

Usage:
  python scripts/evaluate.py --model_tag none --conditions sharp linear_mid linear_strong traj_mid traj_strong
  python scripts/evaluate.py --model_tag pretrained_mobilenet --g_name fpn_mobilenet \
      --weights weights/fpn_mobilenet.h5 --conditions linear_mid linear_strong traj_mid traj_strong
"""
import os

os.environ.setdefault('YOLO_AUTOINSTALL', 'False')  # never let ultralytics pip-install anything

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import fcntl  # noqa: E402
import datetime  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402
from tqdm import tqdm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from degradations import add_noise, apply_condition, known_kernel, parse_condition, source_dir  # noqa: E402

CONDITIONS = ['sharp', 'linear_mid', 'linear_strong', 'traj_mid', 'traj_strong']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def ssim_arrays(a, b):
    """a, b: uint8 RGB arrays (identical to the former file-based version: PNG is lossless)."""
    cv2.setNumThreads(1)
    return structural_similarity(a, b, channel_axis=2, data_range=255, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)


def git_rev():
    try:
        rev = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(['git', 'diff', '--quiet', 'HEAD'], cwd=ROOT) != 0
        return rev + ('+dirty' if dirty else '')
    except Exception:
        return ''


class Deblurrer:
    """Wraps predict.Predictor (same pre/post-processing as the original inference code) with timing."""

    def __init__(self, g_name, weights):
        from predict import Predictor
        self.p = Predictor(weights_path=weights, model_name=g_name)
        self.trace = None  # RQ4 smoke test: list that records every generator input / output when set
        self.fwd_ms, self.n_fwd = 0.0, 0

    def __call__(self, img_rgb):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        (x, _), h, w = self.p._preprocess(img_rgb, None)
        x = x.cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            y = self.p.model(x)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        out = self.p._postprocess(y)[:h, :w, :]
        t3 = time.perf_counter()
        return out, (t2 - t1) * 1000, (t3 - t0) * 1000

    # ---- RQ4 (2026-12-21): rotation-based inference pipelines -------------------------------------------
    # All steps work in the generator's normalised float domain ([-1, 1], float32). The first input is made
    # exactly as in Predictor._preprocess (same normalize_fn, same zero padding to (h // 32 + 1) * 32, same
    # _array_to_batch); a second pass takes the first pass's float output (already clamped to [-1, 1] by the
    # generator) without re-normalising or quantising; the uint8 image is made once at the end with the same
    # arithmetic as Predictor._postprocess. R = np.rot90(., 1) (counter-clockwise, exact), R^-1 = np.rot90(., -1).
    PIPELINES = {'standard': 1, 'rot90': 1, 'tta': 2, 'double': 2, 'seq': 2, 'revseq': 2}

    def g_float(self, xf):
        """One generator pass. xf: float32 HxWx3 in [-1, 1] -> float32 HxWx3 (cropped back to HxW)."""
        h, w, _ = xf.shape
        bs = 32
        xp = np.pad(xf, ((0, (h // bs + 1) * bs - h), (0, (w // bs + 1) * bs - w), (0, 0)), mode='constant',
                    constant_values=0)
        x = self.p._array_to_batch(xp).cuda()
        if self.trace is not None:
            self.trace.append(('in', xf.copy()))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            y = self.p.model(x)
        torch.cuda.synchronize()
        self.fwd_ms += (time.perf_counter() - t1) * 1000
        self.n_fwd += 1
        y = np.transpose(y[0].detach().cpu().float().numpy(), (1, 2, 0))[:h, :w, :]
        if self.trace is not None:
            self.trace.append(('out', y.copy()))
        return y

    def g_rot(self, xf):
        """F = R^-1 G R."""
        return np.rot90(self.g_float(np.ascontiguousarray(np.rot90(xf, 1))), -1)

    @staticmethod
    def to_uint8(yf):
        return ((yf + 1) / 2.0 * 255.0).astype('uint8')  # = Predictor._postprocess arithmetic

    def pipeline(self, img_rgb, name):
        """-> (uint8 output, generator forward ms (sum), pipeline ms incl. normalise/rotate/average, n passes)"""
        self.fwd_ms, self.n_fwd = 0.0, 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x0, _ = self.p.normalize_fn(img_rgb, img_rgb)
        G, F = self.g_float, self.g_rot
        if name == 'standard':
            y = G(x0)
        elif name == 'rot90':
            y = F(x0)
        elif name == 'tta':
            y = 0.5 * G(x0) + 0.5 * F(x0)
        elif name == 'double':
            y = G(G(x0))
        elif name == 'seq':
            y = F(G(x0))
        elif name == 'revseq':
            y = G(F(x0))
        else:
            raise ValueError(name)
        out = self.to_uint8(np.ascontiguousarray(y))
        t3 = time.perf_counter()
        assert self.n_fwd == self.PIPELINES[name] and out.shape == img_rgb.shape
        return out, self.fwd_ms, (t3 - t0) * 1000, self.n_fwd


def coco_eval(coco_gt, dets, img_ids, pr_conf):
    if not dets:
        return dict(map50_95=0.0, map50=0.0, map_small=0.0, map_medium=0.0, map_large=0.0, ar100=0.0,
                    precision=0.0, recall=0.0, per_img={})
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, 'bbox')
        ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    # micro P/R at IoU=0.5 (index 0), area 'all', from COCOeval's own matching (crowd/ignore handled there)
    all_rng = ev.params.areaRng[0]
    tp = fp = n_gt = 0
    per_img = {}  # image_id -> [tp, fp, n_gt] (summed over categories), same counting as the totals
    for e in ev.evalImgs:
        if e is None or e['aRng'] != all_rng:
            continue
        acc = per_img.setdefault(e['image_id'], [0, 0, 0])
        g = int(np.sum(np.asarray(e['gtIgnore']) == 0))
        n_gt += g
        acc[2] += g
        if len(e['dtIds']) == 0:
            continue
        scores = np.asarray(e['dtScores'])
        matched = e['dtMatches'][0] > 0
        ignored = e['dtIgnore'][0].astype(bool)
        keep = (scores >= pr_conf) & ~ignored
        t, f_ = int(np.sum(matched & keep)), int(np.sum(~matched & keep))
        tp += t
        fp += f_
        acc[0] += t
        acc[1] += f_
    return dict(map50_95=s[0], map50=s[1], map_small=s[3], map_medium=s[4], map_large=s[5], ar100=s[8],
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / n_gt if n_gt else 0.0,
                tp=tp, fp=fp, n_gt=n_gt, per_img=per_img)


def upsert_results(path, row, key=('model_tag', 'condition')):
    # (RQ3) exclusive lock so several evaluate.py processes can share one results.csv
    with open(path + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rows = []
        if os.path.exists(path):
            with open(path, newline='') as f:
                rows = [r for r in csv.DictReader(f) if tuple(r[k] for k in key) != tuple(str(row[k]) for k in key)]
        rows.append(row)
        fields = list(row.keys())
        for r in rows:  # keep columns added later
            fields += [k for k in r if k not in fields]
        tmp = path + '.tmp'
        with open(tmp, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        os.replace(tmp, path)


def fmt(x, nd=4):
    return '' if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_tag', required=True, help="'none' = no restoration")
    ap.add_argument('--method', choices=['none', 'v2', 'wiener', 'rl'], default=None,
                    help="default: 'none' if --model_tag none, else 'v2'")
    ap.add_argument('--pre', choices=['none', 'median3'], default='none', help='preprocessing before --method')
    ap.add_argument('--classic_params', default='experiments/q1_data/classic_params.json')
    ap.add_argument('--g_name', default='fpn_mobilenet')
    ap.add_argument('--weights', default='')
    ap.add_argument('--conditions', nargs='+', default=CONDITIONS)
    ap.add_argument('--data', default='experiments/data/eval1000')
    ap.add_argument('--ann', default='experiments/data/annotations/instances_eval1000.json')
    ap.add_argument('--out', default='experiments/eval')
    ap.add_argument('--yolo', default='weights/yolo11n.pt')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.001)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--max_det', type=int, default=300)
    ap.add_argument('--pr_conf', type=float, default=0.25)
    ap.add_argument('--limit', type=int, default=0, help='debug: only the first N images')
    ap.add_argument('--no_save_restored', action='store_true')
    ap.add_argument('--save_ids', default='', help='json with "image_ids": save restored images only for these')
    ap.add_argument('--g_eval_mode', action='store_true',
                    help='RQ3 design check only: put the DeblurGAN generator in eval mode (BatchNorm running stats). '
                         'Default = original predict.py behaviour (train mode, per-image statistics), used everywhere else')
    ap.add_argument('--rot_restore', type=int, default=0, choices=[0, 90],
                    help='RQ3 post-hoc diagnostic only: rotate the input 90 deg counter-clockwise before DeblurGAN '
                         'and rotate the output back (YOLO always sees the upright image). Default 0 = off')
    ap.add_argument('--pipeline', default='', choices=['', 'standard', 'rot90', 'tta', 'double', 'seq', 'revseq'],
                    help='RQ4 rotation-based inference (scripts/evaluate.py Deblurrer.pipeline). Default \'\' = the '
                         'original single pass of RQ1-RQ3 (Predictor path). standard = G(x), rot90 = R^-1 G R x, '
                         'tta = (G(x) + R^-1 G R x) / 2, double = G(G(x)), seq = R^-1 G R G(x), revseq = G(R^-1 G R x)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()

    set_seed(a.seed)
    method = a.method or ('none' if a.model_tag == 'none' else 'v2')
    use_model = method != 'none'
    if a.pipeline and (method != 'v2' or a.rot_restore or a.g_eval_mode):
        raise SystemExit('--pipeline needs --method v2 and excludes --rot_restore / --g_eval_mode')
    if method == 'v2' and not a.weights:
        raise SystemExit('--weights is required for --method v2')
    params = {}
    if method in ('wiener', 'rl'):
        cp = json.load(open(a.classic_params))
        params = dict(nsr=cp['wiener']['nsr']) if method == 'wiener' else dict(iters=cp['rl']['iters'])
    save_ids = set(json.load(open(a.save_ids))['image_ids']) if a.save_ids else None
    processed = use_model or a.pre != 'none'  # YOLO input differs from the condition image
    for d in ('per_image', 'detections'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(a.ann)
    files = sorted(os.listdir(os.path.join(a.data, 'sharp')))
    if a.limit:
        files = files[:a.limit]
    img_ids = [int(os.path.splitext(f)[0]) for f in files]
    assert set(img_ids) <= set(coco_gt.getImgIds())
    cat_ids = sorted(coco_gt.getCatIds())  # YOLO class i  <->  i-th COCO category id (names verified)

    from ultralytics import YOLO
    yolo = YOLO(a.yolo)
    assert len(yolo.names) == len(cat_ids) == 80
    if method == 'v2':
        deblur = Deblurrer(a.g_name, a.weights)
        if a.g_eval_mode:
            deblur.p.model.eval()
    elif method in ('wiener', 'rl'):
        from classic_deconv import KnownKernelDeconv
        deblur = KnownKernelDeconv(method, **params)
    else:
        deblur = None
    needs_kernel = method in ('wiener', 'rl')
    lpips_fn = None

    def pre(img):
        return cv2.medianBlur(img, 3) if a.pre == 'median3' else img

    for cond in a.conditions:
        src_dir = source_dir(a.data, cond)
        noise = parse_condition(cond)[1]
        run = f'{a.model_tag}__{cond}'
        print(f'=== {run}')
        restored_dir = os.path.join(a.out, 'restored', a.model_tag, cond)
        save_any = (processed or noise is not None) if save_ids is not None else (use_model and not a.no_save_restored)
        if save_any:
            os.makedirs(restored_dir, exist_ok=True)

        def restore(img, iid):
            """-> (YOLO input, deblur forward ms, end-to-end ms incl. --pre)"""
            t0 = time.perf_counter()
            x = pre(img)
            pre_ms = (time.perf_counter() - t0) * 1000
            if deblur is None:
                return x, None, (pre_ms if a.pre != 'none' else None)
            if a.pipeline:
                out, fwd, e2e, _ = deblur.pipeline(x, a.pipeline)
                return out, fwd, e2e + pre_ms
            if a.rot_restore and method == 'v2':
                out, fwd, e2e = deblur(np.ascontiguousarray(np.rot90(x, 1)))
                out = np.ascontiguousarray(np.rot90(out, -1))
                return out, fwd, e2e + pre_ms
            out, fwd, e2e = deblur(x, known_kernel(cond, iid)) if needs_kernel else deblur(x)
            return out, fwd, e2e + pre_ms

        # warm-up (not timed): first image through deblur + yolo
        img0 = add_noise(apply_condition(cv2.cvtColor(cv2.imread(os.path.join(src_dir, files[0])), cv2.COLOR_BGR2RGB),
                                         cond), noise, img_ids[0], a.seed)
        for _ in range(5):
            if deblur:
                restore(img0, img_ids[0])
            yolo.predict(img0[:, :, ::-1], imgsz=a.imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det,
                         verbose=False)

        per_img, dets, outs = [], [], []
        need_restore_metrics = cond != 'sharp' or processed
        if need_restore_metrics and lpips_fn is None:
            import lpips
            with contextlib.redirect_stdout(io.StringIO()):
                lpips_fn = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
        for f, iid in tqdm(list(zip(files, img_ids)), desc=run):
            sharp = cv2.cvtColor(cv2.imread(os.path.join(a.data, 'sharp', f)), cv2.COLOR_BGR2RGB)
            inp = add_noise(apply_condition(cv2.cvtColor(cv2.imread(os.path.join(src_dir, f)), cv2.COLOR_BGR2RGB), cond),
                            noise, iid, a.seed)
            out, fwd_ms, e2e_ms = restore(inp, iid)
            if save_any and (save_ids is None or iid in save_ids):
                cv2.imwrite(os.path.join(restored_dir, f), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            assert out.shape == sharp.shape, (f, out.shape, sharp.shape)
            if need_restore_metrics:
                outs.append((out, sharp))

            r = dict(image_id=iid, file=f)
            if need_restore_metrics:
                r['psnr'] = psnr(out, sharp)
                with torch.no_grad():
                    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1  # noqa: E731
                    r['lpips'] = float(lpips_fn(t(out), t(sharp)).item())

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = yolo.predict(out[:, :, ::-1], imgsz=a.imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det,
                               verbose=False)[0]
            torch.cuda.synchronize()
            r['yolo_ms'] = (time.perf_counter() - t0) * 1000
            b = res.boxes
            xyxy, conf, cls = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), s, c in zip(xyxy, conf, cls):
                dets.append(dict(image_id=iid, category_id=cat_ids[c],
                                 bbox=[round(float(x1), 2), round(float(y1), 2),
                                       round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                                 score=round(float(s), 5)))
            r['n_det_c25'] = int(np.sum(conf >= a.pr_conf))
            r['deblur_fwd_ms'] = fwd_ms
            r['deblur_e2e_ms'] = e2e_ms
            per_img.append(r)

        if need_restore_metrics:
            ss = Parallel(n_jobs=a.jobs)(delayed(ssim_arrays)(p, q) for p, q in outs)
            for r, s in zip(per_img, ss):
                r['ssim'] = s
        outs = None

        json.dump(dets, open(os.path.join(a.out, 'detections', f'{run}.json'), 'w'))
        m = coco_eval(coco_gt, dets, img_ids, a.pr_conf)
        for r in per_img:
            r['tp_c25'], r['fp_c25'], r['n_gt'] = m['per_img'].get(r['image_id'], [0, 0, 0])
        cols = ['image_id', 'file', 'psnr', 'ssim', 'lpips', 'n_det_c25', 'tp_c25', 'fp_c25', 'n_gt',
                'deblur_fwd_ms', 'deblur_e2e_ms', 'yolo_ms']
        with open(os.path.join(a.out, 'per_image', f'{run}.csv'), 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=cols)
            wr.writeheader()
            for r in per_img:
                wr.writerow({k: (fmt(r[k], 5) if isinstance(r.get(k), float) else r.get(k, '')) for k in cols})

        def agg(k, fn=statistics.mean):
            v = [r[k] for r in per_img if r.get(k) is not None]
            return fn(v) if v else None

        pc = f'{a.pr_conf:g}'.replace('.', '')
        row = dict(timestamp=datetime.datetime.now().isoformat(timespec='seconds'),
                   model_tag=a.model_tag, g_name=a.g_name if method == 'v2' else '',
                   weights=a.weights if method == 'v2' else '',
                   condition=cond, n_images=len(files),
                   psnr=fmt(agg('psnr')), ssim=fmt(agg('ssim')), lpips=fmt(agg('lpips')),
                   map50_95=fmt(m['map50_95']), map50=fmt(m['map50']), map_small=fmt(m['map_small']),
                   map_medium=fmt(m['map_medium']), map_large=fmt(m['map_large']), ar100=fmt(m['ar100']),
                   **{f'precision_c{pc}': fmt(m['precision']), f'recall_c{pc}': fmt(m['recall'])},
                   tp=m.get('tp', ''), fp=m.get('fp', ''), n_gt=m.get('n_gt', ''),
                   deblur_fwd_ms_mean=fmt(agg('deblur_fwd_ms'), 2),
                   deblur_fwd_ms_median=fmt(agg('deblur_fwd_ms', statistics.median), 2),
                   deblur_e2e_ms_mean=fmt(agg('deblur_e2e_ms'), 2),
                   deblur_e2e_ms_median=fmt(agg('deblur_e2e_ms', statistics.median), 2),
                   yolo_ms_mean=fmt(agg('yolo_ms'), 2),
                   yolo=os.path.basename(a.yolo), imgsz=a.imgsz, yolo_conf=a.conf, yolo_iou=a.iou, max_det=a.max_det,
                   seed=a.seed, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, git=git_rev(),
                   method=method, pre=a.pre, method_params=json.dumps(params) if params else '',
                   g_mode='eval' if (method == 'v2' and a.g_eval_mode) else ('train' if method == 'v2' else ''),
                   rot_restore=a.rot_restore if method == 'v2' else '',
                   pipeline=a.pipeline if method == 'v2' else '',
                   n_gen_passes=(Deblurrer.PIPELINES[a.pipeline] if a.pipeline else 1) if method == 'v2' else 0,
                   data=a.data)
        upsert_results(os.path.join(a.out, 'results.csv'), row)
        print({k: row[k] for k in ('model_tag', 'condition', 'psnr', 'ssim', 'lpips', 'map50_95', 'map50',
                                   f'precision_c{pc}', f'recall_c{pc}', 'deblur_e2e_ms_mean')})


if __name__ == '__main__':
    main()
