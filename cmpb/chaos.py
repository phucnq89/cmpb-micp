"""Key-controlled chaotic scrambling (logistic map).

A key is a pair (x0, mu) with x0 in (0, 1) and mu in [3.90, 4.00).  It can be derived
deterministically from a pass-phrase.  The scrambling operator Pi_k consists of a
permutation (confusion) followed by an XOR mask (diffusion); both are generated from
the logistic orbit x_{n+1} = mu * x_n * (1 - x_n).
"""
import hashlib
from dataclasses import dataclass

import numpy as np

BURN_IN = 1000


@dataclass(frozen=True)
class Key:
    x0: float
    mu: float

    @staticmethod
    def from_passphrase(text, min_lyapunov=0.5):
        """Derive (x0, mu) from a pass-phrase.  mu is drawn from [3.99, 4.00) and keys that
        fall into a periodic window of the logistic map (weak keys) are rejected by a
        Lyapunov-exponent test and re-derived with a counter."""
        for counter in range(1000):
            h = hashlib.sha256(("%s#%d" % (text, counter)).encode("utf-8")).digest()
            a = int.from_bytes(h[:8], "big") / 2.0 ** 64          # [0, 1)
            b = int.from_bytes(h[8:16], "big") / 2.0 ** 64
            key = Key(x0=0.05 + 0.90 * a, mu=3.99 + 0.0099999 * b)
            if lyapunov_exponent(key, n=4000) >= min_lyapunov:
                return key
        raise RuntimeError("no strong key found")

    def perturbed(self, dx0=0.0, dmu=0.0):
        return Key(self.x0 + dx0, self.mu + dmu)


def logistic_orbit(n, key, burn=BURN_IN):
    x = float(key.x0)
    mu = float(key.mu)
    for _ in range(burn):
        x = mu * x * (1.0 - x)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        x = mu * x * (1.0 - x)
        out[i] = x
    return out


def permutation(n, key):
    """Chaotic permutation of range(n) (argsort of the logistic orbit)."""
    return np.argsort(logistic_orbit(n, key), kind="stable")


def keystream(n, key):
    """Binary mask derived from a second, decorrelated segment of the orbit."""
    orbit = logistic_orbit(2 * n, key)[n:]
    return (np.floor(orbit * 1e6).astype(np.int64) & 1).astype(np.uint8)


def scramble(bits, key):
    """Pi_k: permutation followed by XOR mask.  Works on any array shape."""
    flat = np.asarray(bits, dtype=np.uint8).ravel()
    perm = permutation(flat.size, key)
    out = flat[perm] ^ keystream(flat.size, key)
    return out.reshape(np.shape(bits))


def unscramble(bits, key):
    """Inverse of `scramble`."""
    flat = np.asarray(bits, dtype=np.uint8).ravel()
    perm = permutation(flat.size, key)
    tmp = flat ^ keystream(flat.size, key)
    out = np.empty_like(tmp)
    out[perm] = tmp
    return out.reshape(np.shape(bits))


def lyapunov_exponent(key, n=20000):
    """Numerical Lyapunov exponent of the logistic map for this key (security analysis)."""
    x = logistic_orbit(n, key)
    return float(np.mean(np.log(np.abs(key.mu * (1.0 - 2.0 * x)) + 1e-300)))


# ---------------------------------------------------------------------------------------------
# One-dimensional chaotic maps used in the comparison of chaotic sources (experiment E6).
# All maps act on (0, 1) and are parametrised by r in (0, 4].  LSS and LTS are the compound
# logistic-sine and logistic-tent systems; their defining equations are given below so that the
# comparison is reproducible.  Each entry: (step function, derivative).
# ---------------------------------------------------------------------------------------------
def _logistic(x, r):
    return r * x * (1.0 - x)


def _tent(x, r):
    return np.where(x < 0.5, r * x / 2.0, r * (1.0 - x) / 2.0)


def _sine(x, r):
    return r * np.sin(np.pi * x) / 4.0


def _lss(x, r):
    return np.mod(r * x * (1.0 - x) + (4.0 - r) * np.sin(np.pi * x) / 4.0, 1.0)


def _lts(x, r):
    return np.mod(r * x * (1.0 - x) + np.where(x < 0.5, (4.0 - r) * x / 2.0, (4.0 - r) * (1.0 - x) / 2.0), 1.0)


MAPS = {
    "logistic": (_logistic, lambda x, r: r * (1.0 - 2.0 * x)),
    "tent": (_tent, lambda x, r: np.where(x < 0.5, r / 2.0, -r / 2.0)),
    "sine": (_sine, lambda x, r: r * np.pi * np.cos(np.pi * x) / 4.0),
    "logistic-sine": (_lss, lambda x, r: r * (1.0 - 2.0 * x) + (4.0 - r) * np.pi * np.cos(np.pi * x) / 4.0),
    "logistic-tent": (_lts, lambda x, r: r * (1.0 - 2.0 * x) + np.where(x < 0.5, 1.0, -1.0) * (4.0 - r) / 2.0),
}


def map_orbit(name, n, x0, r, burn=BURN_IN):
    """Orbit(s) of a map.  x0 and r may be arrays (vectorised over keys): returns (n, ...) values."""
    f = MAPS[name][0]
    x = np.asarray(x0, dtype=np.float64) + 0.0 * np.asarray(r, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    for _ in range(burn):
        x = f(x, r)
    out = np.empty((n,) + x.shape, dtype=np.float64)
    for i in range(n):
        x = f(x, r)
        out[i] = x
    return out


def map_lyapunov(name, x0, r, n=3000, burn=BURN_IN):
    """Lyapunov exponent(s) of a map for the given parameter value(s)."""
    f, df = MAPS[name]
    x = np.asarray(x0, dtype=np.float64) + 0.0 * np.asarray(r, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    for _ in range(burn):
        x = f(x, r)
    acc = np.zeros_like(x)
    for _ in range(n):
        acc += np.log(np.abs(df(x, r)) + 1e-300)
        x = f(x, r)
    return acc / n
