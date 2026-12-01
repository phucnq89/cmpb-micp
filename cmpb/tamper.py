"""Malicious manipulations used in the security and integrity experiments.

ROI manipulations (clinically relevant content changes; every function returns the tampered
image and the ground-truth mask of modified pixels):
    lesion_removal   - a lesion-like structure inside the ROI is removed by inpainting
    lesion_insertion - a synthetic blob (darker or brighter) is blended into the ROI
    copy_move        - a lesion-like structure is duplicated at another ROI location
    local_resize     - a structure is enlarged by a local radial magnification (structural alteration)
    splice           - a patch of another image is pasted into the ROI
The removal, copy-move and resize operations act on the most salient structure of the given
size (largest contrast between a disc and its surroundings), i.e. on lesion-like content.
Region-level manipulations (protocol attacks on the dual-path design):
    roni_wipe, roni_blur, roni_replace, roi_substitute
"""
import cv2
import numpy as np


def _clearance(roi):
    pad = cv2.copyMakeBorder(roi.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]


def site(roi, size, rng, avoid=None, min_sep=0.0):
    """Random centre (x, y) such that a disc of diameter `size` lies inside the ROI."""
    clear = _clearance(roi)
    need = size / 2.0 + 1.0
    while need > 2 and (clear >= need).sum() < 20:
        need *= 0.8
    ys, xs = np.nonzero(clear >= need)
    if len(xs) == 0:
        y, x = np.unravel_index(int(np.argmax(clear)), clear.shape)
        return int(x), int(y)
    if avoid is not None:
        far = (xs - avoid[0]) ** 2 + (ys - avoid[1]) ** 2 >= min_sep ** 2
        if far.any():
            xs, ys = xs[far], ys[far]
    i = int(rng.integers(len(xs)))
    return int(xs[i]), int(ys[i])


def salient_site(img, roi, size, rng, top=0.02):
    """Centre of a lesion-like structure: a disc of diameter `size` inside the ROI whose mean
    intensity differs most from its surroundings (random choice among the top candidates)."""
    g = img.astype(np.float32).mean(axis=2) if img.ndim == 3 else img.astype(np.float32)
    k = int(size) | 1
    inner = cv2.boxFilter(g, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    outer = cv2.boxFilter(g, -1, (2 * k + 1, 2 * k + 1), borderType=cv2.BORDER_REFLECT_101)
    contrast = np.abs(inner - outer)
    clear = _clearance(roi)
    need = size / 2.0 + 1.0
    while need > 2 and (clear >= need).sum() < 20:
        need *= 0.8
    ok = clear >= need
    if not ok.any():
        return site(roi, size, rng)
    thr = np.quantile(contrast[ok], 1.0 - top)
    ys, xs = np.nonzero(ok & (contrast >= thr))
    i = int(rng.integers(len(xs)))
    return int(xs[i]), int(ys[i])


def disc(shape, cx, cy, size):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= (size / 2.0) ** 2


def _blend(img, patch, alpha):
    a = alpha[..., None] if img.ndim == 3 else alpha
    return np.clip(np.rint(img.astype(np.float32) * (1 - a) + patch.astype(np.float32) * a), 0, 255).astype(np.uint8)


def _feather(mask, sigma=1.5):
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma), 0, 1) * mask


def lesion_removal(img, roi, rng, size):
    cx, cy = salient_site(img, roi, size, rng)
    m = disc(img.shape[:2], cx, cy, size) & roi
    out = cv2.inpaint(img, m.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    return out, m


def lesion_insertion(img, roi, rng, size, contrast=40.0):
    cx, cy = site(roi, size, rng)
    m = disc(img.shape[:2], cx, cy, size) & roi
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (size / 4.0) ** 2)).astype(np.float32) * m
    g = img.astype(np.float32).mean(axis=2) if img.ndim == 3 else img.astype(np.float32)
    sign = -1.0 if g[cy, cx] > 127 else 1.0                  # darker on bright tissue, brighter on dark tissue
    delta = sign * float(contrast) * blob
    out = img.astype(np.float32) + (delta[..., None] if img.ndim == 3 else delta)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), m


def copy_move(img, roi, rng, size):
    sx, sy = salient_site(img, roi, size, rng)               # the copied structure
    dx_, dy_ = site(roi, size, rng, avoid=(sx, sy), min_sep=size)
    h, w = img.shape[:2]
    m = disc((h, w), dx_, dy_, size) & roi
    shift = np.float32([[1, 0, dx_ - sx], [0, 1, dy_ - sy]])
    moved = cv2.warpAffine(img, shift, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return _blend(img, moved, _feather(m)), m


def local_resize(img, roi, rng, size, strength=0.45):
    """Structural alteration: the structure at a salient site is enlarged by a smooth radial
    magnification inside a disc (the border of the disc stays fixed)."""
    cx, cy = salient_site(img, roi, size, rng)
    h, w = img.shape[:2]
    m = disc((h, w), cx, cy, size) & roi
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    rad = size / 2.0
    f = 1.0 - float(strength) * np.clip(1.0 - (r / rad) ** 2, 0, 1)      # sampling radius factor (< 1: magnify)
    warped = cv2.remap(img, (cx + dx * f).astype(np.float32), (cy + dy * f).astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    out = img.copy()
    out[m] = warped[m]
    return out, m


def splice(img, roi, rng, size, donor):
    cx, cy = site(roi, size, rng)
    m = disc(img.shape[:2], cx, cy, size) & roi
    d = donor
    if d.shape[:2] != img.shape[:2]:
        d = cv2.resize(d, img.shape[1::-1])
    if d.ndim != img.ndim:
        d = cv2.cvtColor(d, cv2.COLOR_GRAY2BGR) if img.ndim == 3 else d.mean(axis=2).astype(np.uint8)
    return _blend(img, d, _feather(m)), m


ROI_TAMPERS = {"removal": lesion_removal, "insertion": lesion_insertion, "copy_move": copy_move, "resize": local_resize,
               "splice": splice}


def _match_donor(img, donor):
    d = donor
    if d.shape[:2] != img.shape[:2]:
        d = cv2.resize(d, img.shape[1::-1])
    if d.ndim != img.ndim:
        d = np.repeat(d[..., None], 3, axis=2) if img.ndim == 3 else np.rint(d.astype(np.float32).mean(axis=2)).astype(np.uint8)
    return d


def roni_wipe(img, roi):
    """Payload removal: every RONI pixel is set to the median RONI intensity (flat background)."""
    out = img.copy()
    if img.ndim == 3:
        out[~roi] = np.median(img[~roi], axis=0).astype(np.uint8)
    else:
        out[~roi] = np.uint8(np.median(img[~roi]))
    return out


def roni_blur(img, roi, sigma=4.0):
    """Strong low-pass filtering restricted to the RONI."""
    out = img.copy()
    sm = cv2.GaussianBlur(img, (0, 0), float(sigma))
    out[~roi] = sm[~roi]
    return out


def roni_replace(img, roi, donor):
    """The RONI (and its payload) is replaced by the RONI of another protected image."""
    out = img.copy()
    d = _match_donor(img, donor)
    out[~roi] = d[~roi]
    return out


def roi_substitute(img, roi, donor):
    """The ROI content is replaced by that of another image while the RONI payload is kept."""
    out = img.copy()
    d = _match_donor(img, donor)
    out[roi] = d[roi]
    return out
