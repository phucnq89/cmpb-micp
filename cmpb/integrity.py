"""ROI integrity code (tamper detection and localisation inside the ROI).

The robust signatures of Path 1 are, by design, insensitive to small local changes.  To make
clinically relevant modifications of the ROI visible, the registration record additionally
stores a compact integrity code: the mean luminance of every t x t tile that lies entirely
inside the ROI (one byte per tile).  Nothing is embedded in the ROI.

At verification the tile means are recomputed in the re-aligned frame and compared with the
code after a robust photometric fit y = a*x + b.  The residual r of a tile is judged against
a scale that is estimated from the suspicious image itself,

    s_t^2 = s0^2 + c^2 x_t^2 + b^2 rho_t^2 ,

where x_t is the reference mean and rho_t the local range of the reference means around the
tile.  The three terms describe additive noise, multiplicative noise and the smoothing of
edges by filtering or resampling; their parameters are obtained by robust (median based)
estimation, so that a local manipulation does not influence them.  A tile is marked when
|r_t| > max(k * s_t, t_abs).  Benign processing changes all tiles in a statistically
homogeneous way and is absorbed by the model, whereas a manipulation produces a spatially
compact cluster of marked tiles.  The size of the largest cluster is the tamper score.
"""
import cv2
import numpy as np

from .imageio import luma


def _tile_means(img, t):
    g = luma(img).astype(np.float32)
    ny, nx = g.shape[0] // t, g.shape[1] // t
    return g[:ny * t, :nx * t].reshape(ny, t, nx, t).mean(axis=(1, 3))


def _tile_all(mask, t):
    ny, nx = mask.shape[0] // t, mask.shape[1] // t
    return mask[:ny * t, :nx * t].reshape(ny, t, nx, t).all(axis=(1, 3))


def signature(img, roi, cfg):
    """Integrity code of the ROI: {'tile', 'inside' (ny, nx) bool, 'mean' (n_inside,) uint8}."""
    t = int(cfg.integrity.tile)
    inside = _tile_all(roi, t)
    mean = _tile_means(img, t)
    return {"tile": t, "inside": inside, "mean": np.clip(np.rint(mean[inside]), 0, 255).astype(np.uint8)}


def _mad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else 0.0


def residuals(aligned, valid, sig):
    """Tile residuals and their scale model.  Returns None when too few tiles can be tested,
    otherwise a dict: r (residuals), s (scale per tile), use (tested tiles), gain, offset and
    the estimated parameters s0 (additive), c (multiplicative), b (edge smoothing)."""
    t = int(sig["tile"])
    inside = sig["inside"]
    ref = np.zeros(inside.shape, np.float32)
    ref[inside] = sig["mean"].astype(np.float32)
    cur = _tile_means(aligned, t)
    use = inside & _tile_all(valid, t)
    if use.sum() < 64:
        return None
    x, y = ref[use].astype(np.float64), cur[use].astype(np.float64)
    a, b = 1.0, 0.0
    for _ in range(3):                                       # robust photometric fit y = a x + b
        r = y - (a * x + b)
        med = np.median(r)
        s = max(1.4826 * np.median(np.abs(r - med)), 1.0)
        inl = np.abs(r - med) <= 2.5 * s
        if inl.sum() >= 16 and np.ptp(x[inl]) > 8:
            a, b = np.polyfit(x[inl], y[inl], 1)
    r = y - (a * x + b)
    r = r - np.median(r)
    lo = np.where(inside, ref, 255.0).astype(np.float32)
    hi = np.where(inside, ref, 0.0).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    rho = np.maximum((cv2.dilate(hi, k3) - cv2.erode(lo, k3))[use].astype(np.float64), 0.0)

    # (1) noise terms from the flat half of the tiles (small local range): s^2 = s0^2 + c^2 x^2
    flat = rho <= np.median(rho)
    order = np.argsort(x[flat], kind="stable")
    bins = [i for i in np.array_split(order, 6) if len(i) >= 8]
    xb = np.array([np.mean(x[flat][i]) for i in bins])
    vb = np.array([_mad(r[flat][i]) ** 2 for i in bins])
    if len(bins) >= 3:
        coef, *_ = np.linalg.lstsq(np.stack([np.ones_like(xb), xb ** 2], axis=1), vb, rcond=None)
        if coef[1] <= 0:
            coef = np.array([np.median(vb), 0.0])
        elif coef[0] < 0:
            coef = np.array([0.0, np.median(vb / np.maximum(xb ** 2, 1.0))])
    else:
        coef = np.array([_mad(r[flat]) ** 2, 0.0])
    s0, c = float(np.sqrt(max(coef[0], 0.0))), float(np.sqrt(max(coef[1], 0.0)))
    noise2 = coef[0] + coef[1] * x ** 2
    # (2) edge-smoothing term from the other half: excess residual proportional to the local range
    edge = ~flat & (rho > 4)
    b_hat = 0.0
    if edge.sum() >= 16:
        ratio = np.abs(r[edge]) / rho[edge]
        b2 = (1.4826 * np.median(ratio)) ** 2 - float(np.median(noise2[edge] / rho[edge] ** 2))
        b_hat = float(np.sqrt(max(b2, 0.0)))
    s_t = np.sqrt(noise2 + (b_hat * rho) ** 2)
    return {"r": r, "s": s_t, "use": use, "gain": float(a), "offset": float(b), "s0": s0, "c": c, "b": b_hat}


def decide(res, shape, k_sigma, t_abs, sigma_floor, min_cluster):
    """Tamper map, tamper score (largest cluster) and alarm from the tile residuals."""
    a = max(res["gain"], 0.25)
    tol = np.maximum(k_sigma * np.maximum(res["s"], sigma_floor), t_abs * a)
    grid = np.zeros(shape, np.uint8)
    grid[res["use"]] = np.abs(res["r"]) > tol
    nb = cv2.filter2D(grid.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - grid
    keep = ((grid > 0) & (nb >= 1)).astype(np.uint8)         # drop isolated tiles
    n, lab, stats, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    return keep.astype(bool), largest, bool(largest >= int(min_cluster))


def check(aligned, valid, sig, cfg):
    """Compare the integrity code with the re-aligned suspicious image.

    Returns a dict with the tamper map (ny, nx), the number of marked tiles, the size of the
    largest connected cluster (tamper score), the alarm flag and the fitted model."""
    c = cfg.integrity
    shape = sig["inside"].shape
    out = {"tamper_tiles": 0, "largest_cluster": 0, "tamper_frac": 0.0, "alarm": False, "n_tiles": 0,
           "noise_sigma": 0.0, "gain": 1.0, "offset": 0.0, "map": np.zeros(shape, bool)}
    res = residuals(aligned, valid, sig)
    if res is None:
        return out
    keep, largest, alarm = decide(res, shape, float(c.k_sigma), float(c.t_abs), float(c.sigma_floor), int(c.min_cluster))
    n = int(res["use"].sum())
    out.update(tamper_tiles=int(keep.sum()), largest_cluster=largest, tamper_frac=float(keep.sum()) / n, alarm=alarm,
               n_tiles=n, noise_sigma=res["s0"], gain=res["gain"], offset=res["offset"], map=keep)
    return out


def upsample(tile_map, tile, shape):
    """Tile map -> pixel mask of the given image shape."""
    m = np.kron(tile_map.astype(np.uint8), np.ones((tile, tile), np.uint8)).astype(bool)
    out = np.zeros(shape, bool)
    out[:m.shape[0], :m.shape[1]] = m[:shape[0], :shape[1]]
    return out
