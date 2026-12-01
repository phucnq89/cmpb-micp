"""Post-attack relocation: SIFT template matching + RANSAC similarity registration.

The registration record stores a template (coordinates + descriptors of ROI keypoints).
A suspicious image is matched against the template and 4-DoF similarity transforms are
estimated.  `candidates` returns a short list of alignment hypotheses (the identity is
always one of them); the verification stage keeps the hypothesis with the highest
inter-anchor consensus (scheme.verify), so that a weak or wrong estimate is never preferred
over a better alternative.  In the selected frame the stored ROI mask, anchors and RONI
slot layout are valid again.
"""
import cv2
import numpy as np

from .features import detect_keypoints, make_sift
from .imageio import luma_u8


def build_template(img, roi, cfg):
    pts, sig, ang, rsp, des = detect_keypoints(luma_u8(img), cfg, roi)
    order = np.argsort(-rsp, kind="stable")[: int(cfg.register.n_template)]
    return pts[order].astype(np.float32), np.clip(np.rint(des[order]), 0, 255).astype(np.uint8)


def decompose(mat):
    """(scale, angle_deg, tx, ty) of a 2x3 similarity matrix (identity for None)."""
    if mat is None:
        return 1.0, 0.0, 0.0, 0.0
    return (float(np.hypot(mat[0, 0], mat[1, 0])), float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))),
            float(mat[0, 2]), float(mat[1, 2]))


def _near_identity(mat):
    s, a, tx, ty = decompose(mat)
    return abs(s - 1.0) < 2e-3 and abs(a) < 0.1 and abs(tx) < 0.5 and abs(ty) < 0.5


def _match(gray_u8, tmpl_pts, tmpl_des, cfg):
    """Similarity transform suspicious -> original frame: (matrix or None, inliers, matches)."""
    r = cfg.register
    kps, des = make_sift(cfg).detectAndCompute(gray_u8, None)
    if des is None or len(kps) < 4 or len(tmpl_des) < 4:
        return None, 0, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(tmpl_des.astype(np.float32), des, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < r.ratio * p[1].distance]
    if len(good) < 3:
        return None, 0, len(good)
    src = np.float32([kps[m.trainIdx].pt for m in good])
    dst = np.float32([tmpl_pts[m.queryIdx] for m in good])
    mat, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                           ransacReprojThreshold=float(r.ransac_thr),
                                           maxIters=2000, confidence=0.999, refineIters=10)
    n_in = int(inl.sum()) if inl is not None else 0
    if mat is None:
        return None, 0, len(good)
    s = decompose(mat)[0]
    if not (0.2 <= s <= 5.0):
        return None, n_in, len(good)
    return mat, n_in, len(good)


_PRE = (("raw", lambda g: g),
        ("median5", lambda g: cv2.medianBlur(g, 5)),
        ("gauss2", lambda g: cv2.GaussianBlur(g, (0, 0), 2.0)))


def candidates(img_s, tmpl_pts, tmpl_des, shape, cfg):
    """Alignment hypotheses [{mat, label, inliers, matches}], identity first.

    The template is matched against the suspicious image as it is; when this does not yield a
    confident estimate (>= min_inliers RANSAC inliers) the matching is repeated on two
    denoised copies.  Estimates supported by at least min_inliers_weak inliers are kept as
    hypotheses."""
    r = cfg.register
    h, w = shape
    hs, ws = img_s.shape[:2]
    ident = None if (hs, ws) == (h, w) else np.float32([[w / float(ws), 0, 0], [0, h / float(hs), 0]])
    hyps = [{"mat": ident, "label": "identity", "inliers": 0, "matches": 0}]
    if not r.enabled:
        return hyps
    gray = luma_u8(img_s)
    for name, pre in _PRE:
        mat, n_in, n_match = _match(pre(gray), tmpl_pts, tmpl_des, cfg)
        strong = mat is not None and n_in >= int(r.min_inliers)
        if mat is not None and n_in >= int(r.min_inliers_weak):
            if ident is None and _near_identity(mat):
                hyps[0].update(inliers=max(hyps[0]["inliers"], n_in), matches=max(hyps[0]["matches"], n_match))
            elif not any(h_["mat"] is not None and np.allclose(h_["mat"], mat, atol=1e-3) for h_ in hyps[1:]):
                hyps.append({"mat": mat, "label": name, "inliers": n_in, "matches": n_match})
        if strong:
            break
    return hyps


def apply(img_s, mat, shape):
    """Re-sample the suspicious image into the original frame; returns (aligned, valid mask)."""
    h, w = shape
    if mat is None:
        return img_s, np.ones((h, w), bool)
    out = cv2.warpAffine(img_s, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.ones(img_s.shape[:2], np.float32)
    valid = cv2.warpAffine(ones, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
    return out, valid


def sift_choice(hyps, cfg):
    """Selection without consensus validation (ablation / K < 3): the most strongly supported
    SIFT estimate if it is confident, the identity otherwise.  Returns (index, confident)."""
    best = max(range(len(hyps)), key=lambda i: (hyps[i]["inliers"], -i))
    if hyps[best]["inliers"] >= int(cfg.register.min_inliers):
        return best, True
    return 0, False


def registration_error(mat, truth, pts):
    """RMS distance (px) between the original points `pts` and their images under the true
    attack geometry `truth` (3x3, original -> attacked) followed by the estimated alignment."""
    p = np.concatenate([pts.astype(np.float64), np.ones((len(pts), 1))], axis=1)
    q = (truth @ p.T).T
    q = q[:, :2] / q[:, 2:3]
    if mat is not None:
        q = (np.asarray(mat, np.float64) @ np.concatenate([q, np.ones((len(q), 1))], axis=1).T).T
    return float(np.sqrt(((q - pts) ** 2).sum(1).mean()))
