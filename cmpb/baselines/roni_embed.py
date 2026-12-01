"""Region-based embedding baseline: robust watermarking in the RONI.

The scrambled watermark itself is embedded into the RONI slots (repetition with key-controlled
interleaving, differential block QIM with the same step as the proposed framework), the ROI
is left intact.  Extraction reads the slots at their original positions; as in conventional
ROI/RONI embedding schemes there is no zero-watermark and no geometric re-synchronisation.
"""
import cv2
import numpy as np

from .. import chaos, ecc, embed as emb

name = "RONI-QIM embedding"


def _layout(n_slots, n_bits, key):
    return ecc.slot_layout(n_slots, n_bits, chaos.permutation(n_slots, key))


def embed(img, roi, wm, key, cfg):
    """Returns (watermarked image, slots).  Raises ValueError when the RONI is too small."""
    slots = emb.roni_slots(roi, int(cfg.roi.guard), int(cfg.embed.block), cfg.embed.coef)
    if len(slots) < wm.size:
        raise ValueError("RONI capacity %d slots < %d watermark bits" % (len(slots), wm.size))
    bits = chaos.scramble(wm.ravel(), key)[_layout(len(slots), wm.size, key)]
    out, _ = emb.embed(img, slots, bits, float(cfg.embed.delta), int(cfg.embed.block), cfg.embed.coef)
    return out, slots


def extract(img_s, slots, shape, wm_shape, key, cfg):
    if img_s.shape[:2] != tuple(shape):
        img_s = cv2.resize(img_s, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    n = int(np.prod(wm_shape))
    soft = emb.extract_soft(img_s, slots, float(cfg.embed.delta), int(cfg.embed.block), cfg.embed.coef)
    acc = ecc.soft_combine(soft, _layout(len(slots), n, key), n)
    return chaos.unscramble((acc < 0).astype(np.uint8), key).reshape(wm_shape)
