"""Stable ROI feature extraction.

anchors (SIFT keypoints inside the ROI)  ->  scale/orientation-normalised log-polar
sampling  ->  two-level Haar approximation L_i (4x4 block means)  ->  low-frequency DCT
spectrum with spectral equalisation  ->  key-dependent random projections  ->  sign bits.

Each anchor i yields a signature B_i of n bits (n = number of watermark bits) together
with signed margins (distance to the decision boundary) that act as bit reliabilities,
and a short digest d_i that is carried by the RONI payload.
"""
import functools

import cv2
import numpy as np

from . import chaos
from .imageio import luma, luma_u8


def make_sift(cfg):
    s = cfg.sift
    return cv2.SIFT_create(nfeatures=0, contrastThreshold=float(s.contrast_threshold),
                           edgeThreshold=float(s.edge_threshold), sigma=float(s.sigma))


def detect_keypoints(gray_u8, cfg, mask=None):
    """SIFT keypoints as arrays: pts (N,2), sigma (N), angle_deg (N), response (N), des (N,128)."""
    m = None if mask is None else (np.asarray(mask) > 0).astype(np.uint8) * 255
    kps, des = make_sift(cfg).detectAndCompute(gray_u8, m)
    if not kps:
        z = np.zeros((0,), np.float32)
        return np.zeros((0, 2), np.float32), z, z, z, np.zeros((0, 128), np.float32)
    pts = np.array([k.pt for k in kps], np.float32)
    sig = np.array([k.size / 2.0 for k in kps], np.float32)
    ang = np.array([k.angle if k.angle >= 0 else 0.0 for k in kps], np.float32)
    rsp = np.array([k.response for k in kps], np.float32)
    return pts, sig, ang, rsp, des


def smooth_luma(img, cfg):
    g = luma(img).astype(np.float32)
    s = float(cfg.feature.presmooth_sigma)
    return cv2.GaussianBlur(g, (0, 0), s) if s > 0 else g


def _entropy(patch_u8):
    h = np.bincount(patch_u8.ravel(), minlength=256).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def footprint_margin(cfg):
    """Extra clearance (px) so that the pre-smoothed sampling footprint stays inside the ROI."""
    return int(np.ceil(3.0 * float(cfg.feature.presmooth_sigma))) + 1


def roi_clearance(roi):
    """Distance (px) from every ROI pixel to the nearest non-ROI pixel or image border."""
    pad = cv2.copyMakeBorder(roi.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]


def select_anchors(gray_u8, roi, cfg):
    """Top-K anchors (x, y, R, theta_deg).  The sampling disc of every anchor lies entirely
    inside the ROI, so the feature maps depend on ROI pixels only (they are identical for the
    original and the protected image).  anchor.clearance keeps the discs that many pixels
    further away from the ROI boundary.  The safety margin of the masks brings the acquisition
    frame inside the ROI (border of the ultrasound sector, edge of the film, text printed near
    the border of the field); an anchor placed on the frame yields the same signature in every
    image of the same device and is therefore not specific to the image.  Deterministic for a
    given image."""
    a = cfg.anchor
    clear = roi_clearance(roi) - footprint_margin(cfg) - float(a.get("clearance", 0) or 0)
    if a.mode == "grid":
        return grid_anchors(roi, int(a.K), float(a.radius_min + a.radius_max) / 2.0, clear)
    pts, sig, ang, rsp, _ = detect_keypoints(gray_u8, cfg, roi)
    sel = []
    for relax in (1.0, 0.75, 0.5):
        cand = []
        for i in range(len(pts)):
            if sig[i] < a.min_sigma * relax:
                continue
            x, y = float(pts[i, 0]), float(pts[i, 1])
            fit = float(clear[int(round(y)), int(round(x))])
            if fit < a.radius_min * relax:
                continue
            r = min(float(np.clip(a.radius_factor * sig[i], a.radius_min, a.radius_max)), fit)
            score = float(rsp[i])
            if a.rank == "entropy":
                ri = int(r)
                score = _entropy(gray_u8[int(y) - ri:int(y) + ri + 1, int(x) - ri:int(x) + ri + 1])
            cand.append((score, x, y, r, float(ang[i])))
        cand.sort(key=lambda t: (-t[0], t[1], t[2]))
        sel = []
        for _, x, y, r, th in cand:
            if all((x - sx) ** 2 + (y - sy) ** 2 >= (a.min_dist_factor * relax * max(r, sr)) ** 2
                   for sx, sy, sr, _ in sel):
                sel.append((x, y, r, th))
                if len(sel) == a.K:
                    return sel
    if len(sel) < a.K:                                    # textureless ROI: complete with grid points
        sel = sel + grid_anchors(roi, int(a.K) - len(sel), float(a.radius_min), clear, avoid=sel)
    return sel


def grid_anchors(roi, k, radius, clear=None, avoid=()):
    """Farthest-point sampling of k anchor centres with clearance >= radius (orientation 0)."""
    if clear is None:
        clear = roi_clearance(roi)
    r = float(radius)
    while r > 4 and (clear >= r).sum() < 50:               # shrink the radius for thin ROIs
        r *= 0.8
    ys, xs = np.nonzero(clear >= r)
    if len(xs) == 0:
        ys, xs = np.nonzero(roi)
    pts = np.stack([xs, ys], 1).astype(np.float64)[::5]
    chosen = [np.array(p[:2], float) for p in avoid]
    out = []
    if not chosen:
        c = pts.mean(0)
        i = int(np.argmin(((pts - c) ** 2).sum(1)))
        chosen.append(pts[i])
        out.append((float(pts[i, 0]), float(pts[i, 1]), r, 0.0))
    d = np.min([((pts - c) ** 2).sum(1) for c in chosen], axis=0)
    while len(out) < k:
        i = int(np.argmax(d))
        out.append((float(pts[i, 0]), float(pts[i, 1]), r, 0.0))
        d = np.minimum(d, ((pts - pts[i]) ** 2).sum(1))
    return out[:k]


def _sampling_grid(x, y, radius, theta_deg, cfg):
    f = cfg.feature
    th = np.deg2rad(theta_deg) if f.normalize_orientation else 0.0
    if f.transform == "logpolar":
        j = np.arange(f.n_rad, dtype=np.float64) / (f.n_rad - 1)
        rho = float(f.rmin_ratio) ** (1.0 - j)                          # rmin .. 1 (log-spaced)
        phi = 2.0 * np.pi * np.arange(f.n_theta, dtype=np.float64) / f.n_theta + th
        mx = x + radius * rho[None, :] * np.cos(phi[:, None])
        my = y + radius * rho[None, :] * np.sin(phi[:, None])
    elif f.transform == "cartesian":
        n = f.n_rad
        u = (np.arange(n, dtype=np.float64) + 0.5) / n * 2.0 - 1.0
        uu, vv = np.meshgrid(u, u)
        mx = x + radius * (uu * np.cos(th) - vv * np.sin(th))
        my = y + radius * (uu * np.sin(th) + vv * np.cos(th))
    else:
        raise ValueError(f.transform)
    return mx.astype(np.float32), my.astype(np.float32)


def anchor_map(gray_f32, anchor, cfg, valid=None):
    """Two-level Haar approximation (LL2) of the normalised log-polar patch of one anchor and
    the fraction of its samples that fall on valid (non-padded) pixels."""
    x, y, radius, th = anchor
    mx, my = _sampling_grid(x, y, radius, th, cfg)
    lp = cv2.remap(gray_f32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    m = int(cfg.feature.ll_size)
    fy, fx = lp.shape[0] // m, lp.shape[1] // m
    ll = lp[:m * fy, :m * fx].reshape(m, fy, m, fx).mean(axis=(1, 3))
    vf = 1.0
    if valid is not None:
        v = cv2.remap(valid.astype(np.float32), mx, my, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        vf = float(v.mean())
    return ll.astype(np.float32), vf


def extract_maps(img, anchors, cfg, valid=None):
    """LL2 maps (K, m, m) of all anchors and their valid fractions (K,)."""
    g = smooth_luma(img, cfg)
    lls, vfs = [], []
    for a in anchors:
        ll, v = anchor_map(g, a, cfg, valid)
        lls.append(ll)
        vfs.append(v)
    return np.stack(lls), np.array(vfs)


@functools.lru_cache(maxsize=128)
def _projection(x0, mu, n_out, n_in):
    orbit = chaos.logistic_orbit(4, chaos.Key(x0, mu))
    seed = [int(v * 2 ** 32) for v in orbit]
    return np.random.default_rng(seed).standard_normal((n_out, n_in)).astype(np.float32)


def projection(key, n_out, n_in):
    """Key-dependent Gaussian projection matrix (seeded by the chaotic orbit of the key)."""
    return _projection(float(key.x0), float(key.mu), int(n_out), int(n_in))


def spectrum(ll, n_low, gamma):
    """Equalised low-frequency DCT spectrum of every LL2 map: (K, n_low^2), unit norm.
    The DC term is discarded (invariance to brightness offsets); the weights (1+u+v)^gamma
    compensate the spectral decay so that no single coefficient dominates the signature."""
    u = np.arange(n_low, dtype=np.float32)
    wgt = (1.0 + u[:, None] + u[None, :]) ** float(gamma)
    out = np.empty((len(ll), n_low * n_low), np.float32)
    for i in range(len(ll)):
        d = cv2.dct(np.ascontiguousarray(ll[i], dtype=np.float32))[:n_low, :n_low] * wgt
        d[0, 0] = 0.0
        v = d.ravel()
        out[i] = v / (np.linalg.norm(v) + 1e-9)
    return out


def signature(ll, key, cfg, n_bits):
    """Signed margins (K, n_bits), unit variance per anchor.  The signature bits are margins > 0.
    binarize = projection: sign of keyed random projections of the equalised spectrum.
    binarize = median:     median thresholding of the LL2 map (rule of the original manuscript)."""
    f = cfg.feature
    if f.binarize == "projection":
        x = spectrum(ll, int(f.n_low), float(f.gamma))
        m = x @ projection(key, n_bits, x.shape[1]).T
    elif f.binarize == "median":
        s = int(round(np.sqrt(n_bits)))
        if s * s != n_bits:
            raise ValueError("median binarisation needs a square number of bits")
        m = np.stack([cv2.resize(l, (s, s), interpolation=cv2.INTER_AREA).ravel() for l in ll])
        m = m - np.median(m, axis=1, keepdims=True)
    else:
        raise ValueError(f.binarize)
    return (m / (m.std(axis=1, keepdims=True) + 1e-9)).astype(np.float32)


def digest_bits_per_anchor(k, cfg):
    """Digest bits carried for each anchor (multiple of the BCH message length 7)."""
    return max(7, 7 * (int(cfg.digest.max_bits) // (7 * int(k))))


def digest(ll, key, cfg, n_per):
    """Per-anchor digest (K, n_per): sign bits of keyed projections of a lower-frequency,
    mildly equalised spectrum (more robust than the signature because no voting protects it)."""
    x = spectrum(ll, int(cfg.digest.n_low), float(cfg.digest.gamma))
    return ((x @ projection(key, n_per, x.shape[1]).T) > 0).astype(np.uint8)


def usable(ll, vf, min_valid=0.75, min_std=0.5):
    """Anchors whose footprint is (mostly) present and not flat."""
    ok = (np.asarray(vf) >= min_valid) & (ll.reshape(len(ll), -1).std(axis=1) > min_std)
    return ok


def pixel_majority(bits):
    """F(u) = 1 if sum_i B_i(u) >= ceil(K/2)  (feature-level fusion rule of the original manuscript)."""
    k = bits.shape[0]
    return (bits.sum(0) >= int(np.ceil(k / 2.0))).astype(np.uint8)
