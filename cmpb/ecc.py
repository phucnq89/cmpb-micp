"""Error-correcting coding for the RONI payload.

Outer code : binary BCH(15, 7, t=2), systematic.  Hard decoding uses a syndrome table; soft
             decoding is maximum-likelihood (correlation with the 128 codewords).
Inner code : repetition over the available RONI slots with key-controlled interleaving
             and soft combining (erasures contribute zero).
"""
import itertools

import numpy as np

_G = 0b111010001          # g(x) = x^8 + x^7 + x^6 + x^4 + 1  (BCH(15,7), t = 2)
_N, _K = 15, 7


def _poly_mod(v, g=_G):
    glen = g.bit_length()
    while v.bit_length() >= glen:
        v ^= g << (v.bit_length() - glen)
    return v


def _build_tables():
    enc = np.zeros(1 << _K, dtype=np.int32)
    for m in range(1 << _K):
        enc[m] = (m << (_N - _K)) | _poly_mod(m << (_N - _K))
    dec = np.arange(1 << _N, dtype=np.int32) >> (_N - _K)      # default: systematic part
    for m in range(1 << _K):
        cw = int(enc[m])
        dec[cw] = m
        for w in (1, 2):
            for pos in itertools.combinations(range(_N), w):
                e = 0
                for p in pos:
                    e |= 1 << p
                dec[cw ^ e] = m
    return enc, dec


_ENC, _DEC = _build_tables()
_W7 = (1 << np.arange(_K - 1, -1, -1)).astype(np.int32)
_W15 = (1 << np.arange(_N - 1, -1, -1)).astype(np.int32)


def coded_length(n_msg, ecc="bch15_7"):
    if ecc == "none":
        return int(n_msg)
    return int(np.ceil(n_msg / _K)) * _N


def encode(bits, ecc="bch15_7"):
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    if ecc == "none":
        return bits.copy()
    pad = (-bits.size) % _K
    m = np.concatenate([bits, np.zeros(pad, np.uint8)]).reshape(-1, _K).astype(np.int32)
    cw = _ENC[m @ _W7]
    return ((cw[:, None] >> np.arange(_N - 1, -1, -1)) & 1).astype(np.uint8).ravel()


def decode(coded, n_msg, ecc="bch15_7"):
    coded = np.asarray(coded, dtype=np.uint8).ravel()
    if ecc == "none":
        return coded[:n_msg].copy()
    r = coded.reshape(-1, _N).astype(np.int32) @ _W15
    m = _DEC[r]
    bits = ((m[:, None] >> np.arange(_K - 1, -1, -1)) & 1).astype(np.uint8).ravel()
    return bits[:n_msg]


_SIGNS = 1.0 - 2.0 * ((_ENC[:, None] >> np.arange(_N - 1, -1, -1)) & 1)      # (128, 15), +1 for bit 0


def decode_soft(soft, n_msg, ecc="bch15_7"):
    """Maximum-likelihood decoding from soft values (> 0: bit 0, < 0: bit 1, 0: erasure)."""
    soft = np.asarray(soft, dtype=np.float64).ravel()
    if ecc == "none":
        return (soft[:n_msg] < 0).astype(np.uint8)
    m = np.argmax(soft.reshape(-1, _N) @ _SIGNS.T, axis=1)
    bits = ((m[:, None] >> np.arange(_K - 1, -1, -1)) & 1).astype(np.uint8).ravel()
    return bits[:n_msg]


def slot_layout(n_slots, n_coded, perm):
    """Coded-bit index carried by each slot.  `perm` interleaves the slots."""
    idx = np.empty(n_slots, dtype=np.int64)
    idx[perm] = np.arange(n_slots) % n_coded
    return idx


def soft_combine(soft_slots, layout, n_coded):
    """Sum the soft values of all slots carrying the same coded bit (repetition decoding)."""
    acc = np.zeros(n_coded, dtype=np.float64)
    np.add.at(acc, layout, soft_slots)
    return acc
