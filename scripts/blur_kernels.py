"""Blur kernels for the experiments (step 3).

1) Linear motion blur: a straight line of length L px at angle theta.
2) Trajectory blur: random camera-shake trajectory (Boracchi & Foi, 2012) as used by
   DeblurGAN v1 (Kupyn et al., arXiv 1711.07064; reference code: KupynOrest/DeblurGAN,
   motion_blur/generate_trajectory.py and generate_PSF.py).

Both kernels are rendered the same way: points sampled uniformly in time along the path are
splatted with bilinear (triangle) weights onto the pixel grid, then normalized to sum 1.
The path is shifted so that its center of mass is exactly the kernel's center pixel, so blurring
does not translate the image (important for PSNR and for detection boxes).
Differences from the DeblurGAN v1 reference code are marked "DIFF".
"""
import math

import cv2
import numpy as np

# DeblurGAN v1 (motion_blur/blur_image.py) picks the exploration parameter from this list.
DEBLURGAN_EXPL = (0.01, 0.009, 0.008, 0.007, 0.005, 0.003)


def rasterize(points: np.ndarray) -> np.ndarray:
    """Splat complex points (x + iy, equal weight each) onto an odd-sized grid centered at their mean."""
    p = points - points.mean()  # DIFF: center of mass -> kernel center (reference centers the bounding box)
    r = int(math.ceil(max(np.abs(p.real).max(), np.abs(p.imag).max()))) + 1
    size = 2 * r + 1
    x, y = p.real + r, p.imag + r
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    k = np.zeros((size, size), np.float64)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(k, (y0 + dy, x0 + dx), w)
    k /= k.sum()
    return k.astype(np.float32)


def linear_kernel(length: float, angle_deg: float, samples_per_px: int = 16) -> np.ndarray:
    """Straight-line PSF. A horizontal line of length L covers exactly L pixels (endpoints at +-(L-1)/2)."""
    half = (length - 1) / 2.0
    n = max(2, int(math.ceil(length * samples_per_px)))
    t = np.linspace(-half, half, n)
    a = math.radians(angle_deg)
    return rasterize(t * math.cos(a) + 1j * t * math.sin(a))


def trajectory(rng: np.random.Generator, max_len: float, expl: float, iters: int = 2000) -> np.ndarray:
    """Random camera trajectory, a direct port of DeblurGAN v1 Trajectory.fit().

    Markov process on the velocity: each step adds a Gaussian random term, a centripetal term pulling
    back toward the start, and (rarely) a large impulsive shake; speed is renormalized so the total
    path length equals max_len px. Random draws are consumed in the same order for any max_len, so a
    fixed seed gives the same random choices at every blur strength.
    """
    centripetal = 0.7 * rng.uniform()
    prob_big_shake = 0.2 * rng.uniform()
    gaussian_shake = 10 * rng.uniform()
    init_angle = 360 * rng.uniform()
    v0 = complex(math.cos(math.radians(init_angle)), math.sin(math.radians(init_angle)))
    step = max_len / (iters - 1)
    v = v0 * expl if expl > 0 else v0 * step
    x = np.zeros(iters, np.complex128)
    for t in range(iters - 1):
        if rng.uniform() < prob_big_shake * expl:
            next_direction = 2 * v * np.exp(1j * (np.pi + (rng.uniform() - 0.5)))
        else:
            next_direction = 0
        dv = next_direction + expl * (gaussian_shake * complex(rng.standard_normal(), rng.standard_normal())
                                      - centripetal * x[t]) * step
        v += dv
        v = (v / abs(v)) * step
        x[t + 1] = x[t] + v
    return x


def trajectory_kernel(seed: int, max_len: float, expl: float = None, iters: int = 2000):
    """Trajectory PSF with full exposure. DIFF: the reference also picks an exposure fraction
    (1/10, 1/2 or 1 of the path); here strength is controlled only by max_len (fraction = 1)."""
    rng = np.random.default_rng(seed)
    if expl is None:
        expl = float(rng.choice(DEBLURGAN_EXPL))
    return rasterize(trajectory(rng, max_len, expl, iters)), expl


def apply_kernel(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convolve a uint8 HxWx3 image with PSF k (true convolution; reflect border) -> uint8."""
    out = cv2.filter2D(img.astype(np.float32), -1, cv2.flip(k, -1), borderType=cv2.BORDER_REFLECT)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
