"""Quality and robustness metrics."""
import cv2
import numpy as np


def psnr(a, b, mask=None, peak=255.0):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d2 = (a - b) ** 2
    if mask is not None:
        d2 = d2[np.asarray(mask, bool)]
    mse = float(d2.mean()) if d2.size else 0.0
    return float("inf") if mse <= 1e-12 else float(10.0 * np.log10(peak * peak / mse))


def ssim(a, b):
    """Mean SSIM (Wang et al. 2004), 11x11 Gaussian window, on single-channel uint8/float."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    va = blur(a * a) - mu_a ** 2
    vb = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def ber(a, b):
    a = np.asarray(a, dtype=np.uint8).ravel()
    b = np.asarray(b, dtype=np.uint8).ravel()
    return float(np.mean(a != b))


def nc(w, w_hat):
    """Normalised correlation on {0,1} maps (definition used in the manuscript)."""
    a = np.asarray(w, dtype=np.float64).ravel()
    b = np.asarray(w_hat, dtype=np.float64).ravel()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def roc_curve(pos, neg):
    """ROC for 'accept if score >= t'.  Returns thresholds, TPR, FPR, AUC."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    thr = np.unique(np.concatenate([pos, neg, [-np.inf, np.inf]]))[::-1]
    tpr = np.array([(pos >= t).mean() for t in thr])
    fpr = np.array([(neg >= t).mean() for t in thr])
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    return thr, tpr, fpr, auc


def eer(pos, neg):
    thr, tpr, fpr, _ = roc_curve(pos, neg)
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    return float((fnr[i] + fpr[i]) / 2.0), float(thr[i])


def dprime(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    s = np.sqrt(0.5 * (pos.var() + neg.var()))
    return float((pos.mean() - neg.mean()) / s) if s > 0 else float("inf")
