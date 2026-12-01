"""Zero-watermarking baselines built on a short global feature vector.

Both baselines follow the construction that is common to transform-domain and deep-feature
zero-watermarking schemes for medical images: a feature vector FV of n_f sign bits is
extracted from the whole image, the binary watermark is scrambled with a chaotic key and the
zero-watermark is the XOR of every watermark row with FV.  Verification re-extracts FV from
the suspicious image and inverts the two steps.  No embedding and no geometric
re-synchronisation take place.

DwtDctHash   FV = signs of the 4 x 8 low-frequency DCT coefficients of the level-3 Haar
             approximation of the image (classical transform-domain perceptual hash).
DeepDctHash  FV = sign bits of the DCT of deep features of an ImageNet pre-trained VGG19
             (class scores, or globally averaged activations of the last convolutional block);
             deep-feature perceptual hash without task-specific fine-tuning.
"""
import cv2
import numpy as np

from .. import chaos
from ..imageio import luma

N_F = 32


class _HashZW:
    name = "base"

    def features(self, img):
        raise NotImplementedError

    def register(self, img, wm, key):
        """Zero-watermark (same shape as the watermark) of an image."""
        fv = self.features(img)
        return chaos.scramble(wm, key) ^ np.resize(fv, wm.shape[1])[None, :], fv

    def recover(self, img_s, zw, key):
        fv = self.features(img_s)
        return chaos.unscramble(zw ^ np.resize(fv, zw.shape[1])[None, :], key), fv

    @staticmethod
    def recover_from_fv(fv, zw, key):
        return chaos.unscramble(zw ^ np.resize(fv, zw.shape[1])[None, :], key)


class DwtDctHash(_HashZW):
    name = "DWT-DCT hash"

    def features(self, img):
        g = luma(img).astype(np.float32)
        if g.shape != (512, 512):
            g = cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA)
        ll3 = g.reshape(64, 8, 64, 8).mean(axis=(1, 3)) * 8.0           # level-3 Haar approximation
        d = cv2.dct(ll3)
        return (d[:4, :8] >= 0).astype(np.uint8).ravel()


class DeepDctHash(_HashZW):
    """layer = 'fc':   class scores (1000 values) -> DCT -> first 32 sign bits
    layer = 'conv': global average of the last convolutional block (512 values) -> DCT ->
                    sign bits of coefficients 1..32 (the DC term is always positive)"""
    name = "VGG19-DCT hash"

    def __init__(self, net, layer="fc"):
        self.net, self.layer = net, layer

    @staticmethod
    def hash_fc(scores):
        return (cv2.dct(scores.astype(np.float32).reshape(-1, 1)).ravel()[:N_F] >= 0).astype(np.uint8)

    @staticmethod
    def hash_conv(gap):
        return (cv2.dct(gap.astype(np.float32).reshape(-1, 1)).ravel()[1:N_F + 1] >= 0).astype(np.uint8)

    def features(self, img):
        scores, gap = self.net.forward(img, both=True)
        return self.hash_fc(scores) if self.layer == "fc" else self.hash_conv(gap)
