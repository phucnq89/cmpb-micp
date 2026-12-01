"""ROI / RONI localisation.

The framework only needs a binary ROI mask.  In clinical use it comes from an expert
annotation or a segmentation model; for the experiments a deterministic classical
segmentation is used so that every mask can be regenerated exactly:

  foreground : anatomy / field of view on a dark background (MRI, endoscopy)
  body       : cross-section of the patient on a windowed CT image (fat included, couch excluded)
  field      : field of view of an endoscope on a black frame (same procedure as body: dark lumen included)
  sector     : convex hull of the insonified sector (ultrasound)
  lesion     : pigmented lesion on skin (dermoscopy); Lab score + Otsu + GrabCut refinement
  central    : full-frame images without background (chest X-ray); centred elliptical region

Masks are stored as PNG files (data/masks) and can be replaced by clinical masks.
"""
import cv2
import numpy as np

from .imageio import luma_u8


def _largest_component(mask_u8):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n <= 1:
        return mask_u8
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == k).astype(np.uint8) * 255


def _fill_holes(mask_u8):
    h, w = mask_u8.shape
    pad = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = pad.copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(ff)[1:-1, 1:-1]
    return cv2.bitwise_or(mask_u8, holes)


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def segment_foreground(img, thr=None):
    g = cv2.GaussianBlur(luma_u8(img), (5, 5), 0)
    if thr is None:
        otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(np.clip(0.5 * otsu, 10, 40))
    m = (g > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(11))
    m = _largest_component(m)
    m = _fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(7))
    return _largest_component(m) > 0


def segment_body(img, thr=10, detach=13, regrow=64):
    """CT: cross-section of the patient.  A display window maps air to zero, whereas subcutaneous fat
    stays dark (about 30 grey levels in a soft-tissue window) and falls below the adaptive threshold
    of segment_foreground.  A fixed low threshold therefore separates the body from the air.  The
    couch touches the body: an opening with a kernel wider than the couch keeps the body alone, a
    geodesic dilation of limited size inside the threshold mask gives back what the opening took
    from the body (thin walls over bowel gas), and after hole filling the same opening removes what
    the dilation gave back of the couch."""
    g = cv2.GaussianBlur(luma_u8(img), (5, 5), 0)
    m = (g > thr).astype(np.uint8) * 255
    body = _largest_component(cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(detach)))
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(regrow):
        grown = cv2.bitwise_and(cv2.dilate(body, k3), m)
        if not (grown != body).any():
            break
        body = grown
    body = cv2.morphologyEx(_fill_holes(body), cv2.MORPH_OPEN, _ellipse(detach))
    return _largest_component(body) > 0


def _sector(g, thr):
    m = (g > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(5))
    m = _largest_component(cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(25)))
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.fillConvexPoly(out, cv2.convexHull(max(cnt, key=cv2.contourArea)), 255)
    return out > 0


def segment_sector(img, thr=8):
    """Ultrasound: convex hull of the insonified sector (dark cavities belong to the ROI).
    A fixed low threshold is used; if the background is not black (hull > 85 % of the frame)
    the threshold is raised to half of the Otsu level."""
    g = cv2.GaussianBlur(luma_u8(img), (5, 5), 0)
    m = _sector(g, thr)
    if m.mean() > 0.85:
        otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = _sector(g, 0.5 * otsu)
    return m


def segment_central(img, fraction=0.7):
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(fraction * w / 2), int(fraction * h / 2)), 0, 0, 360, 255, -1)
    return m > 0


def segment_lesion(img, grabcut_iter=5):
    rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _ellipse(9))           # hair removal
    _, hair = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    clean = cv2.inpaint(rgb, hair, 3, cv2.INPAINT_TELEA)
    lab = cv2.cvtColor(clean, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    score = 0.55 * (1.0 - lab[..., 0]) + 0.25 * lab[..., 1] + 0.20 * lab[..., 2]
    score = cv2.GaussianBlur(score, (5, 5), 0)
    score = (score - score.min()) / (score.max() - score.min() + 1e-8)
    _, m = cv2.threshold((score * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(11))
    m = _largest_component(m)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(13))
    coarse = m > 0
    if grabcut_iter > 0 and 0.02 < coarse.mean() < 0.9:
        gc = np.full(coarse.shape, cv2.GC_PR_BGD, np.uint8)
        gc[coarse] = cv2.GC_PR_FGD
        gc[cv2.erode(m, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_FGD
        gc[cv2.dilate(m, np.ones((25, 25), np.uint8)) == 0] = cv2.GC_BGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.setRNGSeed(0)
        cv2.grabCut(clean, gc, None, bgd, fgd, grabcut_iter, cv2.GC_INIT_WITH_MASK)
        m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(9))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(9))
        m = _fill_holes(_largest_component(m))
    return m > 0


def segment_roi(img, method="foreground", central_fraction=0.7):
    if method == "foreground":
        return segment_foreground(img)
    if method in ("body", "field"):
        return segment_body(img)
    if method == "sector":
        return segment_sector(img)
    if method == "lesion":
        return segment_lesion(img)
    if method == "central":
        return segment_central(img, central_fraction)
    raise ValueError("unknown ROI method: %s" % method)


def safe_roni(roi_mask, guard=4):
    """RONI minus a guard band around the ROI (admissible embedding region)."""
    roi_u8 = roi_mask.astype(np.uint8)
    if guard > 0:
        roi_u8 = cv2.dilate(roi_u8, _ellipse(2 * guard + 1))
    return roi_u8 == 0


def perturb_mask(mask, kind="dilate", px=4):
    """Boundary perturbations used to emulate segmentation errors."""
    m = mask.astype(np.uint8)
    if px == 0:
        return mask.copy()
    if kind == "dilate":
        return cv2.dilate(m, _ellipse(2 * px + 1)) > 0
    if kind == "erode":
        return cv2.erode(m, _ellipse(2 * px + 1)) > 0
    if kind in ("shift_x", "shift_y"):
        mat = np.float32([[1, 0, px if kind == "shift_x" else 0], [0, 1, px if kind == "shift_y" else 0]])
        return cv2.warpAffine(m, mat, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0
    raise ValueError(kind)


def save_mask(path, mask):
    cv2.imwrite(path, mask.astype(np.uint8) * 255)


def load_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return m > 127
