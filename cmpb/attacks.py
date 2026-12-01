"""Attack suite (conventional signal processing, geometric, compound).

Every attack is a function img(uint8) -> img(uint8).  Noise attacks take an explicit
numpy Generator so that each (image, attack) pair is reproducible.  Noise variances are
defined on the [0, 1] intensity scale.
"""
import cv2
import numpy as np


def gaussian_noise(img, var, rng):
    x = img.astype(np.float64) / 255.0 + rng.normal(0.0, np.sqrt(var), img.shape)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def speckle_noise(img, var, rng):
    x = img.astype(np.float64) / 255.0
    x = x + x * rng.normal(0.0, np.sqrt(var), img.shape)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def salt_pepper(img, density, rng):
    out = img.copy()
    u = rng.random(img.shape[:2])
    out[u < density / 2.0] = 0
    out[u > 1.0 - density / 2.0] = 255
    return out


def jpeg(img, quality):
    src = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", src, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    dec = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return dec if img.ndim == 2 else cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def median_filter(img, k):
    return cv2.medianBlur(img, int(k))


def average_filter(img, k):
    return cv2.blur(img, (int(k), int(k)))


def gaussian_filter(img, k):
    return cv2.GaussianBlur(img, (int(k), int(k)), 0)


def rotation(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def scaling(img, factor):
    """Rescale by `factor` and resample back to the original size (resolution change)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(round(w * factor))), max(1, int(round(h * factor)))),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def cropping(img, ratio):
    """Remove a border so that (1 - ratio) of the width and height remains; resize back."""
    h, w = img.shape[:2]
    kh, kw = max(1, int(round(h * (1 - ratio)))), max(1, int(round(w * (1 - ratio))))
    y0, x0 = (h - kh) // 2, (w - kw) // 2
    return cv2.resize(img[y0:y0 + kh, x0:x0 + kw], (w, h), interpolation=cv2.INTER_CUBIC)


def translation(img, ratio):
    """Shift to the right by ratio * width; the vacated strip is filled with zeros."""
    h, w = img.shape[:2]
    m = np.float32([[1, 0, int(round(w * ratio))], [0, 1, 0]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def clipping_x(img, ratio):
    out = img.copy()
    out[:, : int(round(img.shape[1] * ratio))] = 0
    return out


def clipping_y(img, ratio):
    out = img.copy()
    out[: int(round(img.shape[0] * ratio))] = 0
    return out


_NOISE = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)


def _gt_rotation(angle):
    def f(h, w):
        return np.vstack([cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0), [0, 0, 1]])
    return f


def _gt_cropping(ratio):
    def f(h, w):
        kh, kw = max(1, int(round(h * (1 - ratio)))), max(1, int(round(w * (1 - ratio))))
        y0, x0 = (h - kh) // 2, (w - kw) // 2
        sx, sy = w / float(kw), h / float(kh)
        return np.array([[sx, 0, sx * (0.5 - x0) - 0.5], [0, sy, sy * (0.5 - y0) - 0.5], [0, 0, 1.0]])
    return f


def _gt_translation(ratio):
    return lambda h, w: np.array([[1, 0, int(round(w * ratio))], [0, 1, 0], [0, 0, 1.0]])


_GT_ID = lambda h, w: np.eye(3)


def build_suite():
    """Ordered list of dicts: name, group, family, label, param, fn(img, rng), gt(h, w).
    gt returns the true geometry of the attack (3x3 matrix, original -> attacked coordinates);
    it is used only to measure the relocation error."""
    s = []

    def add(name, group, family, label, param, fn, gt=_GT_ID):
        s.append({"name": name, "group": group, "family": family, "label": label, "param": param, "fn": fn, "gt": gt})

    for v in _NOISE:
        add("gauss_%.2f" % v, "conventional", "Noise", "Gaussian noise", "Variance = %.2f" % v,
            lambda im, rng, v=v: gaussian_noise(im, v, rng))
    for v in _NOISE:
        add("sp_%.2f" % v, "conventional", "Noise", "Salt & pepper noise", "Density = %.2f" % v,
            lambda im, rng, v=v: salt_pepper(im, v, rng))
    for v in _NOISE:
        add("speckle_%.2f" % v, "conventional", "Noise", "Speckle noise", "Variance = %.2f" % v,
            lambda im, rng, v=v: speckle_noise(im, v, rng))
    for q in (90, 70, 50):
        add("jpeg_%d" % q, "conventional", "Compression", "JPEG compression", "Quality factor = %d" % q,
            lambda im, rng, q=q: jpeg(im, q))
    for name, lab, fn in (("median", "Median filtering", median_filter), ("average", "Average filtering", average_filter),
                          ("gaussf", "Gaussian filtering", gaussian_filter)):
        for k in (3, 5):
            add("%s_%d" % (name, k), "conventional", "Filtering", lab, "%dx%d" % (k, k),
                lambda im, rng, k=k, fn=fn: fn(im, k))

    for a in (5, 10, 15, 20, 30):
        for sgn in (1, -1):
            add("rot_%+d" % (sgn * a), "geometric", "Spatial misalignment", "Rotation", "%+d deg" % (sgn * a),
                lambda im, rng, a=sgn * a: rotation(im, a), _gt_rotation(sgn * a))
    for f in (0.5, 0.9, 1.1, 2.0):
        add("scale_%.1f" % f, "geometric", "Spatial misalignment", "Scaling", "%.1fx" % f,
            lambda im, rng, f=f: scaling(im, f))
    for r in (0.05, 0.10, 0.15, 0.20):
        add("trans_%.2f" % r, "geometric", "Translation", "Translation", "%d%%" % round(r * 100),
            lambda im, rng, r=r: translation(im, r), _gt_translation(r))
    for r in (0.05, 0.10, 0.15, 0.20):
        add("crop_%.2f" % r, "geometric", "Partial content loss", "Cropping", "%d%%" % round(r * 100),
            lambda im, rng, r=r: cropping(im, r), _gt_cropping(r))
    for r in (0.03, 0.10, 0.15, 0.20, 0.25):
        add("clipx_%.2f" % r, "geometric", "Partial content loss", "Clipping (X-direction)", "%d%%" % round(r * 100),
            lambda im, rng, r=r: clipping_x(im, r))
    for r in (0.03, 0.10, 0.15, 0.20, 0.25):
        add("clipy_%.2f" % r, "geometric", "Partial content loss", "Clipping (Y-direction)", "%d%%" % round(r * 100),
            lambda im, rng, r=r: clipping_y(im, r))

    def comp(name, family, label, param, *steps):
        def fn(im, rng):
            for st, _ in steps:
                im = st(im, rng)
            return im

        def gt(h, w):
            m = np.eye(3)
            for _, g in steps:
                m = g(h, w) @ m
            return m
        add(name, "compound", family, label, param, fn, gt)

    G = lambda v: ((lambda im, rng: gaussian_noise(im, v, rng)), _GT_ID)
    M = lambda k: ((lambda im, rng: median_filter(im, k)), _GT_ID)
    J = lambda q: ((lambda im, rng: jpeg(im, q)), _GT_ID)
    S = lambda f: ((lambda im, rng: scaling(im, f)), _GT_ID)
    C = lambda r: ((lambda im, rng: cropping(im, r)), _gt_cropping(r))
    R = lambda a: ((lambda im, rng: rotation(im, a)), _gt_rotation(a))
    comp("gauss0.10+median3", "Signal-processing combinations", "Gaussian noise + Median filtering", "(Var = 0.10, 3x3)", G(0.10), M(3))
    comp("gauss0.20+median5", "Signal-processing combinations", "Gaussian noise + Median filtering", "(Var = 0.20, 5x5)", G(0.20), M(5))
    comp("jpeg70+median3", "Signal-processing combinations", "JPEG compression + Median filtering", "(Q = 70, 3x3)", J(70), M(3))
    comp("jpeg50+median5", "Signal-processing combinations", "JPEG compression + Median filtering", "(Q = 50, 5x5)", J(50), M(5))
    comp("scale0.5+crop0.05", "Geometric combinations", "Scaling + Cropping", "(0.5x, 5%)", S(0.5), C(0.05))
    comp("scale0.25+crop0.10", "Geometric combinations", "Scaling + Cropping", "(0.25x, 10%)", S(0.25), C(0.10))
    comp("rot5+scale0.5", "Geometric combinations", "Rotation + Scaling", "(5 deg, 0.5x)", R(5), S(0.5))
    comp("rot10+scale0.5", "Geometric combinations", "Rotation + Scaling", "(10 deg, 0.5x)", R(10), S(0.5))
    comp("jpeg70+rot10", "Cross-domain combinations", "JPEG compression + Rotation", "(Q = 70, 10 deg)", J(70), R(10))
    comp("gauss0.05+crop0.10", "Cross-domain combinations", "Gaussian noise + Cropping", "(Var = 0.05, 10%)", G(0.05), C(0.10))
    return s


CORE = ("gauss_0.01", "gauss_0.05", "gauss_0.20", "sp_0.05", "sp_0.20", "speckle_0.05", "speckle_0.20", "jpeg_90", "jpeg_50",
        "median_5", "average_5", "gaussf_5", "rot_+5", "rot_-30", "scale_0.5", "scale_2.0", "trans_0.20", "crop_0.10",
        "crop_0.20", "clipx_0.25", "clipy_0.25", "gauss0.20+median5", "jpeg50+median5", "scale0.25+crop0.10",
        "rot10+scale0.5", "jpeg70+rot10", "gauss0.05+crop0.10")


MINI = ("gauss_0.05", "sp_0.05", "jpeg_50", "median_5", "rot_+5", "scale_0.5", "crop_0.10", "clipy_0.25", "jpeg70+rot10",
        "gauss0.05+crop0.10")


def mini_suite():
    """Ten settings used by the quick end-to-end check (smoke mode)."""
    by = {a["name"]: a for a in build_suite()}
    return [by[n] for n in MINI]


def core_suite():
    """Representative subset (27 settings) used for parameter sweeps."""
    by = {a["name"]: a for a in build_suite()}
    return [by[n] for n in CORE]


def attack_rng(seed, image_name, attack_name):
    """Independent, reproducible generator for one (image, attack) pair."""
    h = np.frombuffer(("%s|%s" % (image_name, attack_name)).encode(), dtype=np.uint8)
    return np.random.default_rng([int(seed)] + [int(x) for x in h])
