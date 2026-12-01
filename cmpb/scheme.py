"""Protection generation and dual-path verification.

protect():  image + ROI mask + watermark + keys  ->  protected image, registration record
verify():   suspicious image + record + keys     ->  scores of both paths, decision, integrity report

Path 1 (zero-watermark, registered on the server)
    shares  Z_i = B_i xor Pi_kw(W)  for every anchor i;  verification recovers one copy of the
    scrambled watermark per anchor and fuses the copies by (confidence-weighted) majority voting.
    S_w = NC(W_hat, W).
Path 2 (image-carried, embedded in the RONI)
    payload = BCH(Pi_kf(d_1 | ... | d_K)), d_i = digest of anchor i;  S_f = 1 - BER(d_s, d_hat).
Decision (two nested levels, see decide())
    S_w >= tau_w                                              (ownership level, Path 1 only)
    S_w >= tau_w  and  S_final >= tau                         (dual-path authentication)
    with S_final = alpha * S_w + (1 - alpha) * S_f
ROI integrity
    tile code registered with the record, see integrity.py.
"""
import functools
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import chaos, ecc, embed as emb, features as ft, integrity as integ, metrics, register as reg
from .imageio import luma_u8


class CapacityError(RuntimeError):
    pass


@dataclass
class Record:
    """Registration record kept by the verification server."""
    shape: tuple
    z: np.ndarray                 # zero-watermark shares: (K, n) or (1, n) bits
    anchors: list                 # [(x, y, R, theta_deg)]
    roi: np.ndarray               # ROI mask (bool)
    slots: np.ndarray             # RONI slot layout (re-derivable from the mask)
    tmpl_pts: np.ndarray          # registration template: keypoint coordinates
    tmpl_des: np.ndarray          # registration template: SIFT descriptors (uint8)
    integrity: dict = None        # ROI integrity code
    meta: dict = field(default_factory=dict)

    def storage(self):
        """Bytes needed to store each component of the record."""
        png = cv2.imencode(".png", self.roi.astype(np.uint8) * 255)[1]
        return {"shares": int(np.ceil(self.z.size / 8.0)), "anchors": 16 * len(self.anchors),
                "template": int(self.tmpl_pts.nbytes + self.tmpl_des.nbytes), "roi_mask_png": int(png.nbytes),
                "integrity_code": 0 if self.integrity is None else int(self.integrity["mean"].nbytes)}


@functools.lru_cache(maxsize=4096)
def _key(text):
    return chaos.Key.from_passphrase(text)


def make_keys(cfg, uid=""):
    """kw / kf: scrambling keys (diversified per image when secret.per_image is set);
    kp / kd: projection keys of the signature and of the digest (owner level)."""
    s = cfg.secret
    tag = ("|" + str(uid)) if (uid and s.per_image) else ""
    return {"kw": _key(s.kw + tag), "kf": _key(s.kf + tag), "kp": _key(s.kw + "|projection"), "kd": _key(s.kf + "|projection")}


class _Clock:
    def __init__(self, sink):
        self.sink, self.t = sink, time.perf_counter()

    def lap(self, name):
        if self.sink is not None:
            now = time.perf_counter()
            self.sink[name] = self.sink.get(name, 0.0) + (now - self.t)
            self.t = now


def _payload_layout(n_slots, n_coded, kf):
    return ecc.slot_layout(n_slots, n_coded, chaos.permutation(n_slots, kf))


def protect(img, roi, wm, keys, cfg, timer=None):
    """Generate the protected image and the registration record."""
    ck = _Clock(timer)
    anchors = ft.select_anchors(luma_u8(img), roi, cfg)
    ck.lap("anchor_selection")
    ll, _ = ft.extract_maps(img, anchors, cfg)
    bits = (ft.signature(ll, keys["kp"], cfg, wm.size) > 0).astype(np.uint8)
    ck.lap("feature_extraction")
    w_s = chaos.scramble(wm.ravel(), keys["kw"])
    mode = cfg.feature.fusion
    if mode == "pixel_majority":
        z = (ft.pixel_majority(bits) ^ w_s)[None]
    elif mode in ("vote", "vote_soft"):
        z = bits ^ w_s[None]
    else:
        raise ValueError(mode)
    ck.lap("zero_watermark")

    n_per = ft.digest_bits_per_anchor(len(anchors), cfg)
    dig = ft.digest(ll, keys["kd"], cfg, n_per)
    coded = ecc.encode(chaos.scramble(dig.ravel(), keys["kf"]), cfg.embed.ecc)
    slots = emb.roni_slots(roi, int(cfg.roi.guard), int(cfg.embed.block), cfg.embed.coef)
    if len(slots) < len(coded):
        raise CapacityError("RONI capacity %d slots < %d coded bits" % (len(slots), len(coded)))
    layout = _payload_layout(len(slots), len(coded), keys["kf"])
    protected, n_fail = emb.embed(img, slots, coded[layout], float(cfg.embed.delta), int(cfg.embed.block), cfg.embed.coef)
    ck.lap("payload_embedding")

    tp, td = reg.build_template(img, roi, cfg)
    ck.lap("registration_template")
    code = integ.signature(img, roi, cfg) if cfg.integrity.enabled else None
    ck.lap("integrity_code")
    rec = Record(shape=img.shape[:2], z=z.astype(np.uint8), anchors=anchors, roi=roi.copy(), slots=slots,
                 tmpl_pts=tp, tmpl_des=td, integrity=code,
                 meta={"n_coded": int(len(coded)), "digest_bits": int(dig.size), "n_per": int(n_per),
                       "n_slots": int(len(slots)), "repetition": float(len(slots)) / len(coded),
                       "embed_failed_slots": int(n_fail), "k_eff": len(anchors), "digest": dig.copy(),
                       "wm_shape": tuple(wm.shape)})
    return protected, rec


def _recover(z, margins, ok, mode):
    """Scrambled watermark recovered from the shares and the re-extracted signatures.
    Returns (bits, consensus, number of anchors used).

    The consensus measures how strongly the anchors agree on a common watermark.  It is the
    normalised vote margin, expressed as the excess over the value expected from random votes
    (0 = chance level, 1 = unanimous), and is meaningful when at least three anchors vote.  It
    is high only when the suspicious image is synchronised with the record."""
    b = margins > 0
    if mode == "pixel_majority":
        return (z[0] ^ ft.pixel_majority(b)).astype(np.uint8), float("nan"), len(b)
    k = min(len(b), len(z))
    use = ok[:k] if ok[:k].any() else np.ones(k, bool)
    s = 1.0 - 2.0 * (z[:k] ^ b[:k])[use].astype(np.float32)             # +1 votes for bit 0, -1 for bit 1
    wgt = np.abs(margins[:k][use]) if mode == "vote_soft" else np.ones_like(s)
    t = (wgt * s).sum(axis=0)
    bits = (t < 0).astype(np.uint8)
    tie = t == 0
    if tie.any():
        bits[tie] = (s[0] < 0)[tie]
    n_used = int(use.sum())
    if n_used < 3:
        return bits, 0.0, n_used
    tot = float(wgt.sum()) + 1e-9
    c = float(np.abs(t).sum()) / tot
    c0 = float(np.sqrt(2.0 / np.pi) * np.sqrt((wgt ** 2).sum(axis=0)).sum()) / tot      # random-vote level
    return bits, float(np.clip((c - c0) / max(1e-6, 1.0 - c0), 0.0, 1.0)), n_used


def decide(s_w, s_f, cfg, alpha=None, tau=None, tau_w=None):
    """Both decision levels from the scores of the two paths (scalars, arrays or pandas Series).

        ownership level     own    = S_w >= tau_w
        dual-path level     accept = own and S_final >= tau,    S_final = alpha S_w + (1 - alpha) S_f

    The levels are nested: an image that is authenticated at the dual-path level has passed the
    ownership level as well.  S_final >= tau alone only guarantees S_w >= (tau - (1 - alpha)) / alpha
    (0.833 for alpha = 0.6 and tau = 0.90), which can lie below tau_w.  Returns (S_final, own, accept)."""
    d = cfg.decision
    alpha = float(d.alpha if alpha is None else alpha)
    tau = float(d.tau if tau is None else tau)
    tau_w = float(d.tau_w if tau_w is None else tau_w)
    s = alpha * s_w + (1.0 - alpha) * s_f
    own = s_w >= tau_w
    return s, own, own & (s >= tau)


def verify(img_s, rec, wm, keys, cfg, tau=None, alpha=None, timer=None):
    """Dual-path verification of a suspicious image against a registration record."""
    ck = _Clock(timer)
    mode = cfg.feature.fusion
    hyps = reg.candidates(img_s, rec.tmpl_pts, rec.tmpl_des, rec.shape, cfg)
    ck.lap("relocation")
    use_cons = bool(cfg.register.consensus) and mode != "pixel_majority" and len(rec.anchors) >= 3
    confident = True
    if use_cons:
        order = range(len(hyps))
    else:
        idx, confident = reg.sift_choice(hyps, cfg)
        order = [idx]
    best = None
    for i in order:
        aligned, valid = reg.apply(img_s, hyps[i]["mat"], rec.shape)
        anchors = ft.select_anchors(luma_u8(aligned), rec.roi, cfg) if cfg.anchor.redetect else rec.anchors
        ll, vf = ft.extract_maps(aligned, anchors, cfg, valid)
        ok = ft.usable(ll, vf)
        marg = ft.signature(ll, keys["kp"], cfg, wm.size)
        w_s_hat, cons, n_used = _recover(rec.z, marg, ok, mode)
        if best is None or cons > best["cons"]:
            best = {"i": i, "aligned": aligned, "valid": valid, "ll": ll, "ok": ok, "w_s_hat": w_s_hat, "cons": cons}
    hyp = hyps[best["i"]]
    aligned, valid, ll, ok = best["aligned"], best["valid"], best["ll"], best["ok"]
    if not cfg.register.enabled:
        status = "off"
    elif use_cons:
        status = "failed" if best["cons"] < float(cfg.register.consensus_min) else \
            ("identity" if hyp["label"] == "identity" else "aligned")
    else:
        status = ("identity" if hyp["label"] == "identity" else "aligned") if confident else "failed"
    ck.lap("feature_extraction")

    # ---- Path 1: zero-watermark recovery
    w_hat = chaos.unscramble(best["w_s_hat"], keys["kw"]).reshape(wm.shape)
    s_w = metrics.nc(wm, w_hat)
    ber_zero = metrics.ber(wm, w_hat)
    ck.lap("path1_watermark")

    # ---- Path 2: RONI payload
    soft = emb.extract_soft(aligned, rec.slots, float(cfg.embed.delta), int(cfg.embed.block), cfg.embed.coef, valid)
    n_coded, n_per, k_rec = rec.meta["n_coded"], rec.meta["n_per"], len(rec.anchors)
    layout = _payload_layout(len(rec.slots), n_coded, keys["kf"])
    acc = ecc.soft_combine(soft, layout, n_coded)
    if cfg.embed.decoding == "soft":
        d_bits = ecc.decode_soft(acc, rec.meta["digest_bits"], cfg.embed.ecc)
    else:
        d_bits = ecc.decode((acc < 0).astype(np.uint8), rec.meta["digest_bits"], cfg.embed.ecc)
    d_hat = chaos.unscramble(d_bits, keys["kf"]).reshape(k_rec, n_per)
    d_s = ft.digest(ll, keys["kd"], cfg, n_per)
    k = min(len(d_s), k_rec)
    use = ok[:k] if ok[:k].any() else np.ones(k, bool)
    ber_roni = float((d_s[:k][use] != d_hat[:k][use]).mean())
    s_f = 1.0 - ber_roni
    recoded = ecc.encode(d_bits, cfg.embed.ecc)[layout]                  # blind estimate of the slot error rate
    known = soft != 0
    slot_err = ((soft < 0).astype(np.uint8) != recoded) & known
    quality = 1.0 - float(slot_err.sum()) / max(1, int(known.sum()))
    ck.lap("path2_payload")

    # ---- ROI integrity
    rep = integ.check(aligned, valid, rec.integrity, cfg) if (rec.integrity is not None and cfg.integrity.enabled) else None
    ck.lap("integrity_check")

    s, own, accept = decide(s_w, s_f, cfg, alpha, tau)
    sc, an, tx, ty = reg.decompose(hyp["mat"])
    out = {"nc": s_w, "ber_zero": ber_zero, "ber_roni": ber_roni, "s_w": s_w, "s_f": s_f, "s_final": s,
           "accept": bool(accept), "own": bool(own), "anchors_used": int(ok.sum()),
           "consensus": best["cons"], "payload_quality": quality,
           "ber_payload": metrics.ber(d_hat, rec.meta["digest"]),              # RONI channel only (analysis)
           "ber_digest": float((d_s[:k][use] != rec.meta["digest"][:k][use]).mean()),   # digest stability (analysis)
           "reg_status": status, "reg_label": hyp["label"], "reg_inliers": hyp["inliers"], "reg_matches": hyp["matches"],
           "reg_scale": sc, "reg_angle": an, "n_hyp": len(hyps),
           "tamper_tiles": rep["tamper_tiles"] if rep else 0, "tamper_cluster": rep["largest_cluster"] if rep else 0,
           "tamper_alarm": bool(rep["alarm"]) if rep else False, "integ_sigma": rep["noise_sigma"] if rep else 0.0}
    out["_w_hat"], out["_d_s"], out["_d_hat"], out["_aligned"], out["_valid"] = w_hat, d_s, d_hat, aligned, valid
    out["_mat"], out["_tamper_map"], out["_slot_err"] = hyp["mat"], (rep["map"] if rep else None), slot_err
    return out
