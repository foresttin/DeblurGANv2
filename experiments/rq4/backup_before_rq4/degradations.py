"""Test-condition helpers shared by evaluation and figure scripts (direction change, 2026-12-14).

Condition names
  <blur>_<t>db              blurred eval set on disk: experiments/data/eval1000/<blur>_<t>db  (question 1)
  <blur>_<t>db+sp<d>        + salt & pepper noise, density d %                                 (question 2)
  <blur>_<t>db+g<s>         + additive Gaussian noise, sigma s (0-255 scale)                     (question 2)
  Older names (sharp, linear_mid, ...) are plain directories and have no noise part.
  dir_a<deg>_l<L>           (RQ3, 2026-12-20) the SHARP image blurred on the fly with one linear kernel of length
                            L px at angle <deg> (image coordinates, x right / y down; see scripts/rq3_common.py),
                            the same kernel for every image; nothing on disk.

Noise is added AFTER the blur, to the uint8 blurred image (blur -> sensor noise, as in a camera):
  salt & pepper : a fraction d/100 of the PIXELS is replaced, half by black (0,0,0) and half by white
                  (255,255,255); all three channels of a hit pixel change together.
  Gaussian      : x + sigma * z per pixel and channel, z ~ N(0, 1), then rounded and clipped to [0, 255].
Noise is deterministic per (seed, image id, noise type) and shares random numbers across strengths:
  the pixels hit at 1 % are a subset of those hit at 3 % and 5 %, and Gaussian noise at sigma 5/10/15 is the
  same field z scaled. Linear and trajectory blur of one image get the same noise field.

known_kernel(): the exact blur kernel used to make an eval image (for non-blind baselines that are given the
kernel: Wiener, Richardson-Lucy). Recomputed from the seeds, identical to scripts/make_datasets.py stage eval5.
"""
import functools
import json
import os
import re

import numpy as np

from blur_kernels import apply_kernel, linear_kernel, trajectory_kernel
from make_datasets import img_seed

NOISE_TAG = 7  # seed stream separate from the blur draws (make_datasets.TAG uses 1-3)
NOISE_KIND = {'sp': 1, 'g': 2}
_COND = re.compile(r'^(?P<base>[a-z]+_[0-9.]+db)(\+(?P<kind>sp|g)(?P<level>[0-9.]+))?$')
_DIR = re.compile(r'^dir_a(?P<ang>[0-9]+)_l(?P<len>[0-9]+)$')


def parse_direction(cond):
    """'dir_a090_l21' -> (90.0, 21.0); anything else -> None."""
    m = _DIR.match(cond)
    return None if not m else (float(m.group('ang')), float(m.group('len')))


@functools.lru_cache(maxsize=None)
def direction_kernel(angle, length):
    return linear_kernel(length, angle)


def apply_condition(img, cond):
    """Blur generated on the fly (RQ3 'dir_' conditions); any other condition is returned unchanged."""
    d = parse_direction(cond)
    return img if d is None else apply_kernel(img, direction_kernel(*d))


def parse_condition(cond):
    """'linear_24db+sp3' -> ('linear_24db', ('sp', 3.0)); 'traj_20db' -> ('traj_20db', None); 'sharp' -> ('sharp', None)."""
    m = _COND.match(cond)
    if not m or not m.group('kind'):
        return cond, None
    return m.group('base'), (m.group('kind'), float(m.group('level')))


def add_noise(img, spec, image_id, seed=0):
    """img: uint8 HxWx3. spec: ('sp', density_percent) or ('g', sigma). Returns uint8."""
    if spec is None:
        return img
    kind, level = spec
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(image_id), NOISE_TAG, NOISE_KIND[kind]]))
    h, w = img.shape[:2]
    if kind == 'sp':
        u = rng.random((h, w))
        salt = rng.random((h, w)) < 0.5
        hit = u < level / 100.0
        out = img.copy()
        out[hit & salt] = 255
        out[hit & ~salt] = 0
        return out
    z = rng.standard_normal(img.shape)
    return np.clip(np.round(img.astype(np.float64) + level * z), 0, 255).astype(np.uint8)


_CAL = {}


def known_kernel(cond, image_id, seed=0, cal_path='experiments/data/calibration/calibration_5level.json'):
    """Blur kernel of eval image `image_id` under condition `cond` (noise part ignored)."""
    base, _ = parse_condition(cond)
    m = re.match(r'^(linear|traj)_([0-9.]+)db$', base)
    if not m:
        raise ValueError(f'no known kernel for condition {cond!r}')
    if cal_path not in _CAL:
        _CAL[cal_path] = json.load(open(cal_path))
    lv = _CAL[cal_path]['levels'][f'{float(m.group(2)):g}']
    if m.group(1) == 'linear':
        ang = float(np.random.default_rng(img_seed(seed, int(image_id), 'linear')).uniform(0, 180))
        return linear_kernel(lv['linear_length_px'], ang)
    return trajectory_kernel(img_seed(seed, int(image_id), 'traj'), lv['traj_max_len_px'])[0]


def source_dir(data, cond):
    """Directory of the (noise-free) images of a condition (RQ3 'dir_' conditions start from the sharp images)."""
    if parse_direction(cond) is not None:
        return os.path.join(data, 'sharp')
    return os.path.join(data, parse_condition(cond)[0])
