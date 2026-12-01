"""RONI embedding: quantisation index modulation (QIM) of one transform coefficient per block.

The RONI (minus a guard band around the ROI) is partitioned into non-overlapping b x b
luminance blocks ("slots"); each slot carries one coded bit in a single coefficient c of an
orthonormal block transform:

    coef = "haar" : slot = two horizontally adjacent b x b blocks;
                    c = (sum(left block) - sum(right block)) / sqrt(2 b^2)
                    (first horizontal Haar coefficient = difference of the two block DC values;
                    immune to common-mode intensity shifts)
    coef = "dc"   : slot = one b x b block;  c = sum(block) / b   (DC coefficient)

    QIM rule:  c' = k * Delta + Delta/4  (bit 0)      c' = k * Delta + 3*Delta/4  (bit 1)

with the integer k (negative values allowed) that minimises |c' - c| among the values
reachable without leaving [0, 255].  Extraction reads the phase of c modulo Delta, which is
well defined for negative coefficients.  The change is realised with identical integer
offsets on all colour channels: only the luminance is modified and the chrominance (Cb, Cr)
is left untouched.  ROI pixels are never written.
"""
import numpy as np

from .imageio import luma
from .roi import safe_roni

_LUMA_W = np.array([0.299, 0.587, 0.114])


def slot_shape(block, coef):
    """(height, width) of a slot: b x b for "dc", b x 2b (two adjacent blocks) for "haar"."""
    if coef == "dc":
        return block, block
    if coef == "haar":
        return block, 2 * block
    raise ValueError(coef)


def roni_slots(roi_mask, guard, block, coef="haar"):
    """(n, 2) array of top-left corners (y, x) of slots lying entirely in the safe RONI."""
    bh, bw = slot_shape(block, coef)
    safe = safe_roni(roi_mask, guard)
    h, w = safe.shape
    hb, wb = h // bh, w // bw
    full = safe[:hb * bh, :wb * bw].reshape(hb, bh, wb, bw).all(axis=(1, 3))
    ys, xs = np.nonzero(full)
    return np.stack([ys * bh, xs * bw], 1).astype(np.int32)


def _index(slots, block, coef):
    bh, bw = slot_shape(block, coef)
    iy = slots[:, 0][:, None, None] + np.arange(bh)[None, :, None]
    ix = slots[:, 1][:, None, None] + np.arange(bw)[None, None, :]
    return iy, ix


def _signs(block, coef):
    """+1 / -1 weight of every pixel of a slot (row-major) for the selected coefficient."""
    bh, bw = slot_shape(block, coef)
    s = np.ones((bh, bw))
    if coef == "haar":
        s[:, bw // 2:] = -1.0
    return s.ravel()


def block_coef(img, slots, block, coef="haar"):
    """Orthonormal coefficient of every slot: signed luminance sum / sqrt(number of pixels)."""
    iy, ix = _index(slots, block, coef)
    y = luma(img)[iy, ix].reshape(len(slots), -1)
    sg = _signs(block, coef)
    return (y * sg).sum(1) / np.sqrt(sg.size)


def _fit(px, total, cap):
    """Integer per-pixel offsets (same on all channels, |offset| <= cap) with sum == total, or None."""
    lo, hi = np.maximum(-px.min(axis=1), -cap), np.minimum(255 - px.max(axis=1), cap)
    if total > hi.sum() or total < lo.sum():
        return None
    off = np.zeros(len(px), np.int64)
    rem = int(total)
    while rem != 0:
        room = (hi - off) if rem > 0 else (off - lo)
        idx = np.nonzero(room > 0)[0]
        step = max(1, abs(rem) // len(idx))
        for i in idx:
            d = int(min(step, room[i], abs(rem)))
            off[i] += d if rem > 0 else -d
            rem -= d if rem > 0 else -d
            if rem == 0:
                break
    return off


def _distribute(px, total, rank, cap):
    """Add `total[i]` (integer) to the luminance sum of group i, spreading it evenly.
    Returns the new pixels and a flag per group (False: not realisable, group left unchanged)."""
    p = px.shape[1]
    q = np.floor_divide(total, p)
    off = q[:, None] + (rank[None, :] < (total - q * p)[:, None])
    new = px + off[:, :, None]
    ok = np.ones(len(px), bool)
    for i in np.nonzero(((new < 0) | (new > 255)).any(axis=(1, 2)))[0]:
        fit = _fit(px[i], int(total[i]), cap)
        ok[i] = fit is not None
        new[i] = px[i] + (fit[:, None] if fit is not None else 0)
    return new, ok


def embed(img, slots, bits, delta, block, coef="haar", seed=0):
    """Embed one bit per slot.  Returns (protected image, number of slots left unchanged)."""
    out = img.astype(np.int32)
    gray = out.ndim == 2
    if gray:
        out = out[..., None]
    out = out.copy()
    bh, bw = slot_shape(block, coef)
    n, b2, norm = len(slots), bh * bw, float(np.sqrt(bh * bw))
    iy, ix = _index(slots, block, coef)
    px = out[iy, ix].reshape(n, b2, -1)
    w = _LUMA_W if px.shape[2] == 3 else np.ones(1)
    lum = (px * w).sum(axis=2)                                       # (n, b2) luminance
    sg = _signs(block, coef)
    grp_a, grp_b = np.nonzero(sg > 0)[0], np.nonzero(sg < 0)[0]
    up, down = 255 - px.max(axis=2), px.min(axis=2)                   # per-pixel head-room
    up_a, dn_a = up[:, grp_a].sum(1), down[:, grp_a].sum(1)
    up_b, dn_b = (up[:, grp_b].sum(1), down[:, grp_b].sum(1)) if len(grp_b) else (np.zeros(n, int), np.zeros(n, int))
    s = (lum * sg).sum(1)                                            # signed luminance sum = norm * c
    lo, hi = s - dn_a - up_b, s + up_a + dn_b                        # reachable range of norm * c
    d = delta * (0.25 + 0.5 * np.asarray(bits, np.float64))
    k = np.rint((s / norm - d) / delta)
    tgt = (k * delta + d) * norm
    k = np.where(tgt < lo, k + 1, np.where(tgt > hi, k - 1, k))
    tgt = (k * delta + d) * norm
    ok = (tgt >= lo) & (tgt <= hi)
    total = np.where(ok, np.rint(tgt - s), 0).astype(np.int64)        # change of the signed sum
    da = np.clip(np.where(total >= 0, (total + 1) // 2, -((-total + 1) // 2)), -dn_a, up_a)
    db = np.clip(da - total, -dn_b, up_b)                             # change of group B sum
    da = total + db
    rng = np.random.default_rng(seed)
    cap = int(np.ceil(2.0 * delta / norm))                           # bound on the per-pixel change
    new = px.copy()
    new[:, grp_a], ok_a = _distribute(px[:, grp_a], da, rng.permutation(len(grp_a)), cap)
    ok &= ok_a
    if len(grp_b):
        new[:, grp_b], ok_b = _distribute(px[:, grp_b], db, rng.permutation(len(grp_b)), cap)
        ok &= ok_b
    new[~ok] = px[~ok]                                               # unrealisable slots stay untouched
    out[iy, ix] = new.reshape(n, bh, bw, -1)
    out = out.astype(np.uint8)
    return (out[..., 0] if gray else out), int((~ok).sum())


def extract_soft(img, slots, delta, block, coef="haar", valid=None):
    """Soft value per slot: > 0 means bit 0, < 0 means bit 1, 0 means erasure."""
    soft = np.sin(2.0 * np.pi * block_coef(img, slots, block, coef) / delta)
    if valid is not None:
        iy, ix = _index(slots, block, coef)
        soft = np.where(valid[iy, ix].reshape(len(slots), -1).all(1), soft, 0.0)
    return soft
