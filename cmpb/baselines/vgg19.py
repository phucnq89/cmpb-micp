"""VGG19 (ImageNet weights) forward pass in NumPy.

The weights are read directly from a PyTorch state-dict file (zip format) with a minimal
unpickler, so the deep-feature baseline does not require PyTorch at run time.
Input: RGB uint8 image (any size, resized to 224 x 224).  Output: the 1000 class scores.
"""
import collections
import pickle
import zipfile

import cv2
import numpy as np

_CFG = (64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M")
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16, "LongStorage": np.int64}


def load_state_dict(path):
    """{name: ndarray} from a PyTorch state-dict saved in the zip format (PyTorch >= 1.6)."""
    zf = zipfile.ZipFile(path)
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return lambda storage, offset, size, stride, *rest: (storage, int(offset), tuple(size))
            if module == "torch" and name in _DTYPES:
                return name
            raise pickle.UnpicklingError("unsupported object %s.%s" % (module, name))

        def persistent_load(self, pid):
            return pid                                         # ('storage', type, key, location, numel)

    obj = _Unpickler(zf.open(pkl)).load()
    out = {}
    for name, (storage, offset, size) in obj.items():
        _, stype, key, _, numel = storage
        raw = np.frombuffer(zf.read(prefix + "data/" + str(key)), dtype=_DTYPES[stype])
        n = int(np.prod(size)) if size else 1
        out[name] = raw[offset: offset + n].reshape(size)
    return out


def _conv3x3(x, w2, b):
    """x: (H, W, Cin) float32;  w2: (Cin * 9, Cout);  returns (H, W, Cout) after ReLU."""
    h, w, cin = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(0, 1)).reshape(h * w, cin * 9)
    out = cols @ w2
    out += b
    np.maximum(out, 0, out=out)
    return out.reshape(h, w, -1)


class VGG19:
    def __init__(self, path):
        sd = load_state_dict(path)
        self.conv = []
        idx = 0
        for v in _CFG:
            if v == "M":
                idx += 1
                continue
            w = sd["features.%d.weight" % idx].astype(np.float32)           # (Cout, Cin, 3, 3)
            self.conv.append((np.ascontiguousarray(w.reshape(w.shape[0], -1).T), sd["features.%d.bias" % idx].astype(np.float32)))
            idx += 2
        self.fc = [(np.ascontiguousarray(sd["classifier.%d.weight" % i].astype(np.float32)), sd["classifier.%d.bias" % i].astype(np.float32))
                   for i in (0, 3, 6)]

    @staticmethod
    def preprocess(img):
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        x = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return (x - _MEAN) / _STD

    def forward(self, img, both=False):
        """Class scores (1000,) of an RGB / grey uint8 image.  With both=True the globally
        averaged activations of the last convolutional block (512,) are returned as well."""
        x = self.preprocess(img)
        it = iter(self.conv)
        for v in _CFG:
            if v == "M":
                h, w, c = x.shape
                x = x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))
            else:
                w2, b = next(it)
                x = _conv3x3(x, w2, b)
        gap = x.mean(axis=(0, 1))
        v = np.ascontiguousarray(x.transpose(2, 0, 1)).reshape(-1)          # PyTorch flatten order (C, H, W)
        for i, (w, b) in enumerate(self.fc):
            v = w @ v + b
            if i < 2:
                np.maximum(v, 0, out=v)
        return (v, gap) if both else v
