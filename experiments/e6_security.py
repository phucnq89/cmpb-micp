"""E6 - security analysis.

Per-image parts
    key_sensitivity   each key (k_w scrambling, k_p signature projection, k_f payload scrambling,
                      k_d digest projection) is perturbed in x0 or mu by 10^-e; the scores obtained
                      with the perturbed key show the smallest perturbation that invalidates it
    leakage           statistics of the registered shares: bit balance, correlation with the
                      watermark, Hamming distance between shares of the same and of different images
    overwrite         ambiguity attack with re-embedding: a second party protects the already
                      protected image with its own keys and watermark
    regeneration      non-learned surrogates of regeneration (concealed removal) attacks:
                      denoising, resampling and re-compression chains
Global parts
    wrong_keys        distribution of NC when the watermark is descrambled with random wrong keys
    chaotic_maps      comparison of chaotic sources: share of the parameter range that is chaotic,
                      Lyapunov exponent, key sensitivity, balance and correlation of the key stream

Outputs (results/e6_security/): e6_security.csv and one table per part, security_summary.json

Usage:  python -m experiments.e6_security
"""
import json
import time

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import attacks, chaos, config as C, metrics, scheme

EXPONENTS = (16, 15, 14, 12, 10, 8, 6, 4)
SCORES = ("nc", "ber_zero", "ber_roni", "s_w", "s_f", "consensus", "payload_quality", "tamper_cluster")


def _nlm(img, h=10):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21) if img.ndim == 3 else cv2.fastNlMeansDenoising(img, None, h, 7, 21)


def _resample(img, f):
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(round(w * f)), int(round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _sharpen(img, amount=0.8):
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


REGENERATION = [
    ("nlm_h10", "Non-local means denoising (h = 10)", lambda im: _nlm(im, 10)),
    ("nlm_h20", "Non-local means denoising (h = 20)", lambda im: _nlm(im, 20)),
    ("bilateral", "Bilateral filtering (d = 9)", lambda im: cv2.bilateralFilter(im, 9, 50, 50)),
    ("resample_0.75", "Down/up-sampling (0.75x)", lambda im: _resample(im, 0.75)),
    ("resample_0.5_sharpen", "Down/up-sampling (0.5x) + sharpening", lambda im: _sharpen(_resample(im, 0.5))),
    ("nlm+resample+jpeg", "NLM + 0.75x resampling + JPEG 70", lambda im: attacks.jpeg(_resample(_nlm(im, 10), 0.75), 70)),
    ("blur+sharpen+jpeg", "Gaussian blur + sharpening + JPEG 60", lambda im: attacks.jpeg(_sharpen(cv2.GaussianBlur(im, (0, 0), 1.0)), 60)),
]


def _pick(out):
    return {k: out[k] for k in SCORES}


def worker(payload):
    i, items, cfg = payload
    item = items[i]
    img, roi, wm = X.materialise(item, cfg)
    keys = X.keys_for(item, cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    base = {"name": item["name"], "modality": item["modality"]}
    rows = []
    # ---- key sensitivity
    for kname in ("kw", "kp", "kf", "kd"):
        for par in ("x0", "mu"):
            for e in EXPONENTS:
                k2 = keys[kname].perturbed(**({"dx0": 10.0 ** -e} if par == "x0" else {"dmu": -(10.0 ** -e)}))
                changed = (k2.x0 != keys[kname].x0) or (k2.mu != keys[kname].mu)
                out = scheme.verify(prot, rec, wm, dict(keys, **{kname: k2}), cfg)
                rows.append(dict(base, part="key_sensitivity", key=kname, parameter=par, exponent=e, representable=changed, **_pick(out)))
    # ---- leakage statistics of the shares
    w_s = chaos.scramble(wm.ravel(), keys["kw"])
    z = rec.z.astype(int)
    k = len(z)
    hd = [float((z[a] != z[b]).mean()) for a in range(k) for b in range(a + 1, k)]
    corr = lambda u, v: float(abs(np.corrcoef(u, v)[0, 1])) if np.std(u) > 0 and np.std(v) > 0 else 0.0
    rows.append(dict(base, part="leakage", share_balance=float(z.mean()), share_balance_dev=float(np.abs(z.mean(axis=1) - 0.5).max()),
                     corr_share_wm=float(np.mean([corr(z[a], wm.ravel()) for a in range(k)])),
                     corr_share_scrambled_wm=float(np.mean([corr(z[a], w_s) for a in range(k)])),
                     hd_between_shares=float(np.mean(hd)) if hd else np.nan,
                     wm_ones=float(wm.mean()), scrambled_balance=float(w_s.mean()),
                     share0=json.dumps(z[0][:256].tolist())))
    # ---- ambiguity attack with re-embedding (overwrite)
    ce = C.with_overrides(cfg, {"secret.kw": "second-party-W", "secret.kf": "second-party-F"})
    ke = scheme.make_keys(ce, item["name"])
    wm_e = X.materialise(items[(i + 3) % len(items)], cfg)[2]
    prot_e, rec_e = scheme.protect(prot, roi, wm_e, ke, cfg)
    for who, image, r_, w_, k_ in (("owner_record_on_overwritten_image", prot_e, rec, wm, keys),
                                   ("second_party_record_on_overwritten_image", prot_e, rec_e, wm_e, ke),
                                   ("second_party_record_on_owner_image", prot, rec_e, wm_e, ke),
                                   ("owner_record_on_owner_image", prot, rec, wm, keys)):
        rows.append(dict(base, part="overwrite", case=who, psnr=metrics.psnr(prot, image), **_pick(scheme.verify(image, r_, w_, k_, cfg))))
    # ---- regeneration surrogates
    for name, label, fn in REGENERATION:
        att = fn(prot)
        rows.append(dict(base, part="regeneration", attack=name, label=label, psnr=metrics.psnr(prot, att),
                         **_pick(scheme.verify(att, rec, wm, keys, cfg))))
    return rows


def wrong_key_distribution(cfg, n=2000):
    """NC and BER when a correctly recovered scrambled watermark is descrambled with wrong keys."""
    rows = []
    for item in X.load_items(cfg)[:5]:                        # the five watermarks
        wm = X.materialise(item, cfg)[2]
        k = scheme.make_keys(cfg, item["name"])["kw"]
        w_s = chaos.scramble(wm.ravel(), k)
        rng = np.random.default_rng([int(cfg.seed), 606])
        for r in range(n // 5):
            k2 = chaos.Key(float(rng.uniform(0.05, 0.95)), float(rng.uniform(3.99, 4.0)))
            w2 = chaos.unscramble(w_s, k2)
            rows.append({"wm": item["wm_name"], "nc": metrics.nc(wm.ravel(), w2), "ber": metrics.ber(wm.ravel(), w2)})
    return pd.DataFrame(rows)


def chaotic_maps(n_par=2000, n_bits=20000):
    """Comparison of chaotic sources on their full parameter range r in (0, 4] and on [3.6, 4]."""
    rows = []
    r_all = np.linspace(0.002, 4.0, n_par)
    for name in chaos.MAPS:
        lam = chaos.map_lyapunov(name, 0.3141592653, r_all)
        hi = r_all >= 3.6
        r0 = 3.9937
        t0 = time.perf_counter()
        a = chaos.map_orbit(name, n_bits, 0.3141592653, r0)
        dt = time.perf_counter() - t0
        b = chaos.map_orbit(name, n_bits, 0.3141592653 + 1e-15, r0)
        c = chaos.map_orbit(name, n_bits, 0.3141592653, r0 - 1e-15)
        bits = lambda o: (np.floor(o * 1e6).astype(np.int64) & 1)
        ba, bb, bc = bits(a), bits(b), bits(c)
        rows.append({"map": name, "chaotic_share_full_range": float((lam > 0).mean()),
                     "chaotic_share_r_3.6_4": float((lam[hi] > 0).mean()), "lyapunov_mean_r_3.6_4": float(lam[hi].mean()),
                     "lyapunov_min_r_3.6_4": float(lam[hi].min()), "lyapunov_at_r0": float(chaos.map_lyapunov(name, 0.3141592653, r0, n=20000)),
                     "keystream_balance": float(ba.mean()),
                     "keystream_serial_corr": float(np.corrcoef(ba[:-1], ba[1:])[0, 1]),
                     "bit_change_dx0_1e-15": float((ba != bb).mean()), "bit_change_dr_1e-15": float((ba != bc).mean()),
                     "ms_per_1e5_iterations": 1000.0 * dt * 1e5 / (n_bits + chaos.BURN_IN)})
    return pd.DataFrame(rows)


def analyse(df, cfg, d):
    summary = {}
    ks = df[df.part == "key_sensitivity"]
    t = ks.groupby(["key", "parameter", "exponent"]).agg(representable=("representable", "mean"), nc=("nc", "mean"),
                                                          ber_zero=("ber_zero", "mean"), s_f=("s_f", "mean")).reset_index()
    t.round(4).to_csv(d + "/table_key_sensitivity.csv", index=False)
    eff = {}
    for (kname, par), g in t.groupby(["key", "parameter"]):
        score = g.ber_zero if kname in ("kw", "kp") else 1.0 - g.s_f
        bad = g[score > 0.25]
        eff["%s.%s" % (kname, par)] = int(bad.exponent.max()) if len(bad) else None
    summary["smallest_effective_perturbation_exponent"] = eff
    usable = {k: v for k, v in eff.items() if v is not None}
    # x0 in (0.05, 0.95), mu in [3.99, 4): number of distinguishable values = range / 10^-e
    bits = sum(np.log2((0.90 if k.endswith("x0") else 0.01) * 10.0 ** v) for k, v in usable.items())
    summary["key_space_bits_all_keys"] = float(bits)
    summary["key_space_bits_per_key"] = {kname: float(sum(np.log2((0.90 if k.endswith("x0") else 0.01) * 10.0 ** v)
                                                          for k, v in usable.items() if k.startswith(kname)))
                                         for kname in ("kw", "kp", "kf", "kd")}
    lk = df[df.part == "leakage"]
    z0 = np.array([json.loads(s) for s in lk.share0])
    cross = [float((z0[a] != z0[b]).mean()) for a in range(len(z0)) for b in range(a + 1, len(z0))]
    lt = lk[["share_balance", "share_balance_dev", "corr_share_wm", "corr_share_scrambled_wm", "hd_between_shares",
             "wm_ones", "scrambled_balance"]].agg(["mean", "min", "max"]).T
    lt.loc["hd_between_images"] = [np.mean(cross), np.min(cross), np.max(cross)]
    lt.round(4).to_csv(d + "/table_leakage.csv")
    summary["leakage"] = lt["mean"].round(4).to_dict()
    ov = df[df.part == "overwrite"].groupby("case")[["psnr", "s_w", "s_f", "nc", "ber_zero", "ber_roni"]].agg(["mean", "min", "max"])
    ov.columns = ["%s_%s" % c for c in ov.columns]
    ov.round(4).to_csv(d + "/table_overwrite.csv")
    o2 = X.decide(df[df.part == "overwrite"], cfg)                       # both decision levels, see scheme.decide
    summary["overwrite"] = o2.groupby("case")[["s_w", "s_f", "own", "accept"]].mean().round(4).to_dict(orient="index")
    rg = X.decide(df[df.part == "regeneration"], cfg).assign(tamper_alarm=lambda x: x.tamper_cluster >= int(cfg.integrity.min_cluster))
    order = [r[0] for r in REGENERATION]
    rt = rg.groupby(["attack", "label"]).agg(psnr=("psnr", "mean"), nc=("nc", "mean"), nc_min=("nc", "min"), ber_zero=("ber_zero", "mean"),
                                             ber_roni=("ber_roni", "mean"), s_f=("s_f", "mean"), own=("own", "mean"),
                                             accept=("accept", "mean"), tamper_alarm=("tamper_alarm", "mean")).reset_index()
    rt = rt.set_index("attack").loc[order].reset_index()
    rt.round(4).to_csv(d + "/table_regeneration.csv", index=False)
    summary["regeneration"] = rt.set_index("attack")[["psnr", "nc", "ber_roni", "own", "accept"]].round(4).to_dict(orient="index")
    wk = wrong_key_distribution(cfg)
    wk.round(5).to_csv(d + "/wrong_key_trials.csv", index=False)
    summary["wrong_keys"] = {"n": int(len(wk)), "nc_mean": float(wk.nc.mean()), "nc_std": float(wk.nc.std()), "nc_max": float(wk.nc.max()),
                             "ber_mean": float(wk.ber.mean()), "ber_min": float(wk.ber.min()),
                             "accepted_at_tau_w": float((wk.nc >= float(cfg.decision.tau_w)).mean())}
    cm = chaotic_maps()
    cm.round(5).to_csv(d + "/table_chaotic_maps.csv", index=False)
    summary["chaotic_maps"] = cm.set_index("map")[["chaotic_share_full_range", "chaotic_share_r_3.6_4", "lyapunov_at_r0"]].round(4).to_dict(orient="index")
    with open(d + "/security_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    p = X.parser(__doc__)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e6_security"
    X.begin(exp, cfg, a.fresh, alarms=True)
    items = X.load_items(cfg, a.limit)
    missing, df = X.run_tasks(exp, [(it["name"], (i, items, cfg)) for i, it in enumerate(items)], worker, a.procs, a.budget)
    if df is not None:
        s = analyse(df, cfg, X.out_dir(exp))
        X.save_json(exp, "config.json", cfg)
        print(json.dumps(s, indent=1))
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
