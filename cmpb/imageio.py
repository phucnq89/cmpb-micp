"""Image / dataset I/O."""
import os
import re

import cv2
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_raw(path):
    """Read an image file as uint8 without resizing.  Returns HxW (gray) or HxWx3 (RGB)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 3:
        b, g, r = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
        if np.abs(b - g).max() <= 2 and np.abs(g - r).max() <= 2:
            img = img[..., 1].copy()                       # stored as RGB but actually grey
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img)


def resize_square(img, size, nearest=False):
    """Resize to size x size (area interpolation when shrinking, bicubic when enlarging)."""
    if img.shape[:2] == (size, size):
        return img
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC)
    return np.ascontiguousarray(cv2.resize(img, (size, size), interpolation=interp))


def center_square(img):
    """Largest centred square of an image (keeps the aspect ratio of the anatomy)."""
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def read_image(path, size=None):
    """Read an image as uint8.  Returns HxW (gray) or HxWx3 (RGB) depending on content."""
    img = load_raw(path)
    return img if size is None else resize_square(img, size)


def write_image(path, img):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


def read_watermark(path, size=32):
    """Binary watermark as uint8 {0,1} of shape (size, size); 1 = white."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    if g.shape != (size, size):
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_NEAREST)
    return (g > 127).astype(np.uint8)


def luma(img):
    """Luminance (ITU-R BT.601) as float64, HxW."""
    if img.ndim == 2:
        return img.astype(np.float64)
    x = img.astype(np.float64)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def luma_u8(img):
    return np.clip(np.rint(luma(img)), 0, 255).astype(np.uint8)


def _natural(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_dataset(root):
    """[(name, modality, path)] for data/host/<Modality>/<file>, files in natural order
    (CT_2 before CT_10), so that images added later with higher numbers keep the order of the
    existing ones."""
    items = []
    for mod in sorted(os.listdir(root)):
        d = os.path.join(root, mod)
        if mod.startswith(".") or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d), key=_natural):
            if not f.startswith(".") and f.lower().endswith(IMG_EXT):
                items.append((os.path.splitext(f)[0], mod, os.path.join(d, f)))
    return items
