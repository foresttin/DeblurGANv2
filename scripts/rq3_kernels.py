"""RQ3 step 2: build and verify the 12 directional linear-blur kernels (4 angles x 3 lengths).

Kernels come from scripts/blur_kernels.linear_kernel (the same function as questions 1/2): points sampled 16 per px
along a centred segment of Euclidean length L-1 between its end-point pixel centres (a horizontal kernel covers
exactly L pixels), splatted bilinearly (sub-pixel, anti-aliased), normalised to sum 1, centre of mass on the centre
pixel. Blurring: scripts/blur_kernels.apply_kernel (true convolution, reflect border, float32 then rounded to
uint8, no JPEG, no resize), applied to the original-resolution sharp PNG.

Checks written to experiments/rq3/kernels/kernel_check.csv
  sum                   kernel sum (must be 1)
  centroid_dx/dy        centre of mass minus centre pixel (px, must be 0)
  axis_deg              principal axis of the weight distribution (second moments, image coords x right /
                        y down, 0..180) vs the intended angle
  eff_length_px         sqrt(12 * variance along the axis): length of the uniform segment with the same spread
  perp_std_px           spread across the axis (from the bilinear splat; 0 for 0 and 90 degrees)
  support_w/h_px        width / height of the cells with weight >= 0.1 % of the maximum
  delta_ok              blurring a single bright pixel reproduces the kernel at the same place (no shift / flip)
  line_parallel_maxdiff blurring a 1-px line PARALLEL to the blur leaves it unchanged away from the line ends
                        (max abs difference, grey levels), i.e. the blur really runs along the intended direction
  line_perp_maxdiff     the same for a line PERPENDICULAR to the blur (must be large)
Figures: kernels.{png,svg} (kernel shapes on one canvas with axis and length), direction_demo.png (one image).
Usage: python scripts/rq3_kernels.py
"""
import math
import os
import sys

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blur_kernels import apply_kernel  # noqa: E402
from degradations import apply_condition, direction_kernel  # noqa: E402
from rq3_common import ANGLE_COLOR, ANGLES, DATA, INK, LENGTHS, OUT, cond_name, savefig  # noqa: E402

K = os.path.join(OUT, 'kernels')


def moments(k):
    h, w = k.shape
    ys, xs = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    mx, my = (k * xs).sum(), (k * ys).sum()
    dx, dy = xs - mx, ys - my
    cxx, cyy, cxy = (k * dx * dx).sum(), (k * dy * dy).sum(), (k * dx * dy).sum()
    ev, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
    major = evec[:, 1]
    axis = math.degrees(math.atan2(major[1], major[0])) % 180
    return mx - cx, my - cy, axis, math.sqrt(12 * ev[1]), math.sqrt(max(ev[0], 0))


def line_test(k, angle_line):
    """1-px line through the centre of a 201x201 float canvas at angle_line; blur; compare away from the ends."""
    n = 201
    img = np.zeros((n, n), np.float32)
    c = n // 2
    t = np.linspace(-90, 90, 4000)
    a = math.radians(angle_line)
    xs, ys = np.round(c + t * math.cos(a)).astype(int), np.round(c + t * math.sin(a)).astype(int)
    img[ys, xs] = 255.0
    out = cv2.filter2D(img, -1, cv2.flip(k, -1), borderType=cv2.BORDER_REFLECT)
    m = np.zeros_like(img, bool)
    m[c - 40:c + 41, c - 40:c + 41] = True  # central part only (line ends are far away)
    return float(np.abs(out - img)[m].max())


def main():
    os.makedirs(K, exist_ok=True)
    rows, ks = [], {}
    for L in LENGTHS:
        for ang in ANGLES:
            k = direction_kernel(float(ang), float(L))
            ks[cond_name(ang, L)] = k
            dx, dy, axis, eff, perp = moments(k.astype(np.float64))
            sup = k >= 1e-3 * k.max()
            yy, xx = np.where(sup)
            # delta test
            n = 81
            img = np.zeros((n, n), np.float32)
            img[n // 2, n // 2] = 1.0
            out = cv2.filter2D(img, -1, cv2.flip(k, -1), borderType=cv2.BORDER_CONSTANT)
            r = k.shape[0] // 2
            delta_ok = bool(np.allclose(out[n // 2 - r:n // 2 + r + 1, n // 2 - r:n // 2 + r + 1], k, atol=1e-7))
            rows.append(dict(condition=cond_name(ang, L), angle_deg=ang, length_px=L, kernel_size=k.shape[0],
                             sum=float(k.astype(np.float64).sum()), centroid_dx=dx, centroid_dy=dy, axis_deg=axis,
                             axis_error_deg=min(abs(axis - ang), 180 - abs(axis - ang)), eff_length_px=eff,
                             perp_std_px=perp, support_w_px=int(xx.max() - xx.min() + 1),
                             support_h_px=int(yy.max() - yy.min() + 1), n_nonzero=int((k > 0).sum()),
                             delta_ok=delta_ok, line_parallel_maxdiff=line_test(k, ang),
                             line_perp_maxdiff=line_test(k, ang + 90)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(K, 'kernel_check.csv'), index=False)
    np.savez(os.path.join(K, 'kernels.npz'), **ks)

    # determinism / equality with the pipeline function on a real image
    f = sorted(os.listdir(os.path.join(DATA, 'sharp')))[0]
    im = cv2.cvtColor(cv2.imread(os.path.join(DATA, 'sharp', f)), cv2.COLOR_BGR2RGB)
    same = all(np.array_equal(apply_condition(im, c), apply_kernel(im, ks[c])) for c in ks)
    rep = all(np.array_equal(apply_condition(im, c), apply_condition(im, c)) for c in ks)
    with open(os.path.join(K, 'pipeline_check.txt'), 'w') as fh:
        fh.write(f'apply_condition == apply_kernel(stored kernel) on {f}: {same}\nrepeatable: {rep}\n')

    # figure: kernels on a common canvas
    S = max(k.shape[0] for k in ks.values())
    fig, axes = plt.subplots(len(LENGTHS), len(ANGLES), figsize=(10, 7.8), dpi=100)
    for i, L in enumerate(LENGTHS):
        for j, ang in enumerate(ANGLES):
            k = ks[cond_name(ang, L)]
            can = np.zeros((S, S))
            o = (S - k.shape[0]) // 2
            can[o:o + k.shape[0], o:o + k.shape[0]] = k
            ax = axes[i, j]
            ax.imshow(can, cmap='Greys', interpolation='nearest', extent=(-S / 2, S / 2, S / 2, -S / 2))
            r = df[(df.angle_deg == ang) & (df.length_px == L)].iloc[0]
            ax.plot([0], [0], '+', color='#d62728', ms=10, mew=1.5)
            a = math.radians(ang)
            ax.annotate('', xy=(0.42 * S * math.cos(a), 0.42 * S * math.sin(a)), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color=ANGLE_COLOR[ang], lw=1.6))
            ax.set_title(f'θ={ang}°, L={L}px\naxis {r.axis_deg:.1f}°, eff. length {r.eff_length_px:.2f}px',
                         fontsize=9, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('RQ3 blur kernels (image coordinates: x right, y down; red + = centre pixel, arrow = intended '
                 'direction)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    savefig(fig, os.path.join(K, 'kernels'))
    plt.close(fig)

    # direction demo on one image (21 px)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), dpi=100)
    h, w = im.shape[:2]
    s = min(h, w, 300)
    y0, x0 = (h - s) // 2, (w - s) // 2
    for ax, (lab, c) in zip(axes, [('sharp', None)] + [(f'θ={a}°, L=21', cond_name(a, 21)) for a in ANGLES]):
        x = im if c is None else apply_condition(im, c)
        ax.imshow(x[y0:y0 + s, x0:x0 + s])
        ax.set_title(lab, fontsize=10)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(K, 'direction_demo.png'), dpi=110, facecolor='white')
    plt.close(fig)
    pd.set_option('display.width', 250)
    print(df.round(4).to_string(index=False))
    print(open(os.path.join(K, 'pipeline_check.txt')).read())


if __name__ == '__main__':
    main()
