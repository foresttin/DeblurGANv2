"""Non-blind deconvolution baselines that are GIVEN the true blur kernel (question 1 reference).

  wiener : X = conj(K) Y / (|K|^2 + nsr)          one global noise-to-signal constant `nsr`
  rl     : Richardson-Lucy, x <- x * (k' * (y / (k * x))), started from the blurred image, `iters` iterations

Both run per RGB channel on the GPU with float32 FFTs. The blurred image is first padded by reflection (the eval
blur was made with a reflect border) by one kernel size on every side (at most the image size minus 1), which keeps the FFT's circular
wrap-around away from the image; the result is cropped back and rounded to uint8.
The parameters (nsr, iters) are chosen once on the calibration split, never on eval images
(scripts/tune_classic.py -> experiments/q1_data/classic_params.json).
"""
import time

import numpy as np
import torch


def psf2otf(k, shape, device):
    """Kernel (odd size, center = middle pixel) -> optical transfer function of `shape` (H, W)."""
    kh, kw = k.shape
    pad = torch.zeros(shape, dtype=torch.float32, device=device)
    pad[:kh, :kw] = torch.as_tensor(k, dtype=torch.float32, device=device)
    pad = torch.roll(pad, shifts=(-(kh // 2), -(kw // 2)), dims=(0, 1))
    return torch.fft.rfft2(pad)


def _pad(x, p):
    return torch.nn.functional.pad(x[None], (p, p, p, p), mode='reflect')[0]


def wiener(y, k, nsr):
    """y: float32 tensor (3, H, W) in [0, 1] (already padded). Returns same shape."""
    K = psf2otf(k, y.shape[1:], y.device)
    Y = torch.fft.rfft2(y)
    return torch.fft.irfft2(torch.conj(K) * Y / (K.abs() ** 2 + nsr), s=y.shape[1:])


def richardson_lucy(y, k, iters, eps=1e-6, record=None):
    """record: optional set of iteration counts -> yields (n, x) after those iterations (for tuning)."""
    K = psf2otf(k, y.shape[1:], y.device)
    Kc = torch.conj(K)
    conv = lambda x, H: torch.fft.irfft2(torch.fft.rfft2(x) * H, s=y.shape[1:])  # noqa: E731
    x = y.clamp_min(eps).clone()
    out = {}
    for n in range(1, iters + 1):
        x = x * conv(y / conv(x, K).clamp_min(eps), Kc)
        x = x.clamp_min(0)
        if record and n in record:
            out[n] = x.clone()
    return (x, out) if record else x


class KnownKernelDeconv:
    """Callable like evaluate.Deblurrer, but also needs the kernel: (img_rgb uint8, kernel) -> (out, fwd_ms, e2e_ms)."""

    def __init__(self, method, nsr=None, iters=None):
        assert method in ('wiener', 'rl')
        self.method, self.nsr, self.iters = method, nsr, iters

    def restore(self, x, k):
        p = min(max(k.shape), x.shape[1] - 1, x.shape[2] - 1)  # reflect padding needs p < image size
        y = _pad(x, p)
        z = wiener(y, k, self.nsr) if self.method == 'wiener' else richardson_lucy(y, k, self.iters)
        return z[:, p:-p, p:-p]

    def __call__(self, img_rgb, k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x = torch.from_numpy(img_rgb).cuda().permute(2, 0, 1).float() / 255.0
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        z = self.restore(x, k)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        out = (z.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        t3 = time.perf_counter()
        return np.ascontiguousarray(out), (t2 - t1) * 1000, (t3 - t0) * 1000
