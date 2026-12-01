"""Unit tests of the core modules (synthetic data, no dataset needed).

Run:  python -m tests.test_core        or        pytest tests
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cmpb import attacks, chaos, config as C, ecc, embed as emb, integrity as integ, metrics, scheme, tamper      # noqa: E402


def _synthetic(size=384, seed=1):
    """Textured elliptical 'organ' on a dark background, its mask and a binary watermark."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 3.0)
    tex += 0.6 * cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 9.0)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    yy, xx = np.mgrid[:size, :size]
    roi = ((xx - size / 2) / (0.36 * size)) ** 2 + ((yy - size / 2) / (0.30 * size)) ** 2 <= 1.0
    img = np.where(roi, 60 + 160 * tex, 12 + 6 * rng.random((size, size))).astype(np.uint8)
    wm = (rng.random((32, 32)) > 0.6).astype(np.uint8)
    return img, roi, wm


def _setup():
    cfg = C.load_config(None, {"image_size": 384})
    img, roi, wm = _synthetic()
    keys = scheme.make_keys(cfg, "unit-test")
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    return cfg, img, roi, wm, keys, prot, rec


def test_chaos_scrambling_is_invertible_and_key_sensitive():
    k = chaos.Key.from_passphrase("unit-test")
    bits = (np.random.default_rng(0).random(1024) > 0.7).astype(np.uint8)
    s = chaos.scramble(bits, k)
    assert np.array_equal(chaos.unscramble(s, k), bits)
    wrong = chaos.unscramble(s, k.perturbed(dx0=1e-12))
    assert 0.3 < metrics.ber(bits, wrong) < 0.7
    assert chaos.lyapunov_exponent(k) >= 0.5                  # weak keys (periodic windows) are screened out


def test_bch_corrects_two_errors_per_codeword():
    rng = np.random.default_rng(1)
    msg = (rng.random(252) > 0.5).astype(np.uint8)
    code = ecc.encode(msg)
    assert code.size == 540
    bad = code.copy()
    for blk in range(code.size // 15):
        bad[blk * 15 + rng.choice(15, 2, replace=False)] ^= 1
    assert np.array_equal(ecc.decode(bad, 252), msg)
    assert np.array_equal(ecc.decode_soft(1.0 - 2.0 * bad.astype(float), 252), msg)
    words = ((np.arange(128)[:, None] >> np.arange(6, -1, -1)) & 1).astype(np.uint8)
    cw = np.stack([ecc.encode(w) for w in words])
    dist = (cw[:, None, :] != cw[None, :, :]).sum(-1)
    assert dist[dist > 0].min() == 5                          # minimum distance of BCH(15, 7)


def test_embedding_leaves_the_roi_untouched_and_is_readable():
    cfg, img, roi, wm, keys, prot, rec = _setup()
    assert np.array_equal(prot[roi], img[roi])
    assert metrics.psnr(img, prot) > 38.0
    assert int(np.abs(prot.astype(int) - img.astype(int)).max()) <= int(np.ceil(2 * cfg.embed.delta / np.sqrt(32))) + 1
    bits = (np.random.default_rng(2).random(len(rec.slots)) > 0.5).astype(np.uint8)
    out, _ = emb.embed(img, rec.slots, bits, float(cfg.embed.delta), int(cfg.embed.block), cfg.embed.coef)
    soft = emb.extract_soft(out, rec.slots, float(cfg.embed.delta), int(cfg.embed.block), cfg.embed.coef)
    assert ((soft < 0).astype(np.uint8) != bits).mean() < 0.01
    from cmpb import features as ft                    # anchor clearance: every sampling disc keeps its distance to the ROI boundary
    far, need = ft.roi_clearance(roi), ft.footprint_margin(cfg) + float(cfg.anchor.clearance)
    assert float(cfg.anchor.clearance) > 0
    assert all(far[int(round(y)), int(round(x))] >= r + need - 1e-3 for x, y, r, _ in rec.anchors)
    zero = C.with_overrides(cfg, {"anchor.clearance": 0})
    absent = C.with_overrides(cfg, {"anchor.clearance": 0})
    del absent["anchor"]["clearance"]                  # a configuration without the key behaves as clearance 0
    assert ft.select_anchors(img, roi, absent) == ft.select_anchors(img, roi, zero)
    grid = C.with_overrides(cfg, {"anchor.mode": "grid"})          # grid anchors depend on the mask only: the clearance must move them
    assert ft.select_anchors(img, roi, grid) != ft.select_anchors(img, roi, C.with_overrides(grid, {"anchor.clearance": 0}))


def test_clean_verification_is_exact_and_deterministic():
    cfg, img, roi, wm, keys, prot, rec = _setup()
    a = scheme.verify(prot, rec, wm, keys, cfg)
    b = scheme.verify(prot, rec, wm, keys, cfg)
    assert a["ber_zero"] == 0.0 and a["ber_roni"] == 0.0 and a["accept"] and a["own"]
    assert a["s_final"] == b["s_final"] and not a["tamper_alarm"]
    prot2, rec2 = scheme.protect(img, roi, wm, keys, cfg)
    assert np.array_equal(prot, prot2) and np.array_equal(rec.z, rec2.z)


def test_wrong_keys_and_other_images_are_rejected():
    cfg, img, roi, wm, keys, prot, rec = _setup()
    wrong = scheme.make_keys(C.with_overrides(cfg, {"secret.kw": "x", "secret.kf": "y"}), "unit-test")
    out = scheme.verify(prot, rec, wm, wrong, cfg)
    assert not out["own"] and not out["accept"]
    other = _synthetic(seed=7)[0]
    out = scheme.verify(other, rec, wm, keys, cfg)
    assert not out["own"] and not out["accept"]
    plain = scheme.verify(img, rec, wm, keys, cfg)            # unprotected original: ownership only
    assert plain["own"] and not plain["accept"]


def test_geometric_and_signal_attacks_are_survived():
    cfg, img, roi, wm, keys, prot, rec = _setup()
    rng = np.random.default_rng(3)
    for att in (attacks.rotation(prot, 12), attacks.jpeg(prot, 60), attacks.cropping(prot, 0.1), attacks.median_filter(prot, 3)):
        out = scheme.verify(att, rec, wm, keys, cfg)
        assert out["ber_zero"] < 0.02 and out["own"], out
    out = scheme.verify(attacks.gaussian_noise(prot, 0.05, rng), rec, wm, keys, cfg)
    assert out["own"]                                         # Path 1 survives noise that destroys the payload


def test_integrity_code_flags_a_local_manipulation_only():
    cfg, img, roi, wm, keys, prot, rec = _setup()
    assert not scheme.verify(attacks.jpeg(prot, 70), rec, wm, keys, cfg)["tamper_alarm"]
    tam, gt = tamper.lesion_insertion(prot, roi, np.random.default_rng(4), 40, contrast=60.0)
    assert gt.sum() > 0 and not (gt & ~roi).any()
    out = scheme.verify(tam, rec, wm, keys, cfg)
    assert out["tamper_alarm"] and out["own"]                 # robust path unaffected, integrity code reacts
    marked = integ.upsample(out["_tamper_map"], int(cfg.integrity.tile), roi.shape)
    assert (marked & gt).sum() > 0.3 * gt.sum()


def test_region_level_forgeries_are_rejected():
    cfg, img, roi, wm, keys, prot, rec = _setup()
    donor = _synthetic(seed=9)[0]
    assert not scheme.verify(tamper.roi_substitute(prot, roi, donor), rec, wm, keys, cfg)["own"]
    wiped = scheme.verify(tamper.roni_wipe(prot, roi), rec, wm, keys, cfg)
    assert wiped["own"] and not wiped["accept"]


def test_decision_levels_are_nested_and_follow_the_configuration():
    import pandas as pd
    from experiments import common as X
    cfg = C.load_config()
    a, tau, tau_w = float(cfg.decision.alpha), float(cfg.decision.tau), float(cfg.decision.tau_w)
    low = tau_w - 0.02                                         # Path 1 just below the ownership threshold, perfect payload
    s, own, acc = scheme.decide(low, 1.0, cfg)
    assert abs(s - (a * low + 1 - a)) < 1e-12 and not own and not acc
    assert scheme.decide(low, 1.0, cfg, tau_w=low)[2] == (s >= tau)          # without the ownership condition S_final decides
    assert scheme.decide(1.0, 1.0, cfg)[1:] == (True, True) and scheme.decide(1.0, 0.0, cfg)[1:] == (True, False)
    sw, sf = np.array([1.0, low, 1.0, 0.2]), np.array([1.0, 1.0, 0.0, 1.0])
    s, own, acc = scheme.decide(sw, sf, cfg)
    assert own.tolist() == [True, False, True, False] and acc.tolist() == [True, False, False, False] and not (acc & ~own).any()
    df = pd.DataFrame({"s_w": [1.0, low, np.nan], "s_f": [1.0, 1.0, np.nan], "own": [False, True, np.nan], "accept": [False, True, np.nan],
                       "tamper_cluster": [0, 5, np.nan], "tamper_alarm": [True, False, np.nan], "tamper_tiles": [0, 7, np.nan]})
    d = X.decide(df.iloc[:2], cfg)
    assert d.own.tolist() == [True, False] and d.accept.tolist() == [True, False] and abs(d.s_final[1] - s[1]) < 1e-12
    r = X.refresh(df, cfg)                                     # stored flags are replaced, rows without scores stay empty
    assert r.own.tolist()[:2] == [True, False] and r.accept.tolist()[:2] == [True, False] and r.own.isna().tolist() == [False, False, True]
    assert r.tamper_alarm.tolist()[:2] == [False, True] and list(r.columns) == list(df.columns)
    r = X.refresh(df, cfg, alarms=False)                       # experiments that do not analyse the integrity code
    assert not {"tamper_tiles", "tamper_cluster", "tamper_alarm"} & set(r.columns) and r.accept.tolist()[:2] == [True, False]


def test_stored_alarm_columns_are_tied_to_the_integrity_parameters():
    import tempfile
    from experiments import common as X
    cfg = C.load_config()
    other = C.with_overrides(cfg, {"integrity.k_sigma": float(cfg.integrity.k_sigma) + 2})
    assert C.core_hash(cfg) == C.core_hash(other) and X.integrity_params(cfg) != X.integrity_params(other)
    keep, X._FP = (X.RESULTS, X.DATA, X._FP), {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            X.RESULTS, X.DATA = os.path.join(tmp, "results"), os.path.join(tmp, "data")
            os.makedirs(os.path.join(X.DATA, "host"))
            os.makedirs(os.path.join(X.DATA, "watermarks"))
            cv2.imwrite(os.path.join(X.DATA, "watermarks", "w.png"), np.zeros((32, 32), np.uint8))
            d = X.begin("a", cfg, alarms=True)                 # new folder: the parameters are recorded
            open(os.path.join(d, "parts", "x.csv"), "w").write("v\n1\n")
            X.begin("a", cfg, alarms=True)                     # same parameters: the parts are reused
            X.begin("a", C.with_overrides(cfg, {"decision.tau_w": 0.5, "integrity.min_cluster": 3}), alarms=True)
            for exp, c in (("a", other), ("b", cfg)):          # other parameters, or parts that do not record them
                if exp == "b":
                    d = X.begin("b", cfg)
                    open(os.path.join(d, "parts", "x.csv"), "w").write("v\n1\n")
                try:
                    X.begin(exp, c, alarms=True)
                    raise AssertionError("stale alarm columns were accepted")
                except SystemExit as e:
                    assert "integrity code" in str(e)
            X.begin("a", other)                                # experiments without alarm columns are not affected
            X.fresh("a", parts_only=True)
            assert os.path.isdir(os.path.join(X.RESULTS, "a")) and not os.path.exists(os.path.join(X.RESULTS, "a", "parts", "x.csv"))
            X.begin("a", other, alarms=True)                   # after the parts are discarded the new parameters are recorded
    finally:
        X.RESULTS, X.DATA, X._FP = keep


def test_dataset_tools_and_impostor_selection():
    from cmpb import dataset as D
    from experiments import common as X
    roi = np.zeros((64, 64), bool)
    roi[8:56, 8:56] = True
    ref = np.zeros((64, 64), bool)
    ref[20:40, 20:60] = True                                   # four columns of the reference lie outside the ROI
    a = D.mask_agreement(roi, ref)
    assert abs(a["coverage"] - 0.9) < 1e-9 and a["ref_pixels_outside_roi"] == 80
    img = _synthetic(seed=5)[0]
    jpg = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 0)
    assert D.hamming(D.dhash(img), D.dhash(jpg)) <= 24 < D.hamming(D.dhash(img), D.dhash(_synthetic(seed=6)[0]))
    from experiments import e0_duplicates as E         # content check: a cropped, re-encoded copy is found, another image is not
    crop = cv2.resize(img[38:346, 38:346], (384, 384), interpolation=cv2.INTER_CUBIC)
    crop = cv2.imdecode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 0)
    fa = E.features(img)
    assert E.share(fa, E.features(crop))[0] > 3 * E.SAME and E.share(fa, E.features(_synthetic(seed=6)[0]))[0] < E.REVIEW / 2
    assert D.hamming(D.dhash(img), D.dhash(crop)) > 40          # the hash alone does not find this copy
    cfg = C.with_overrides(C.load_config(), {"dataset.max_impostors": 6})
    items = [{"name": "%s_%d" % (m, i), "modality": m} for m in ("A", "B", "C") for i in range(10)]
    sel = X.impostor_indices(0, items, cfg)
    assert len(sel) == 6 and 0 not in sel and sel == X.impostor_indices(0, items, cfg)
    assert sum(items[j]["modality"] == "A" for j in sel) == 3   # half from the same modality
    assert len(X.impostor_indices(0, items[:5], cfg)) == 4      # small datasets: all other images
    assert X.default_procs() >= 1
    from cmpb import roi as R              # CT rule: fat and a gas pocket under a thin wall are inside, the couch is not
    yy, xx = np.mgrid[:384, :384]
    ell = lambda a, b, cy: ((xx - 192) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1.0
    body, organs, gas = ell(150, 110, 180), ell(118, 78, 184), ell(50, 14, 90)
    ct = np.where(organs, 120.0, np.where(body, 28.0, 0.0))
    ct[gas] = 0
    ct[291:294, 20:364] = 200                                   # the couch touches the back of the body
    ct = np.clip(ct + np.where(ct > 0, np.random.default_rng(3).normal(0, 3, ct.shape), 0), 0, 255).astype(np.uint8)
    m = R.segment_roi(ct, "body")
    assert (body & ~m).sum() < 0.01 * body.sum() and (m & ~body).sum() < 0.03 * body.sum() and not m[291:294, 20:60].any()
    assert (body & ~R.segment_roi(ct, "foreground")).sum() > 0.2 * body.sum()     # the adaptive threshold drops the fat
    from experiments import e0_xray_roi as XR     # radiograph: an effusion hides the left lung base from the network
    names = ["Left Lung", "Right Lung", "Heart", "Mediastinum", "Left Hilus Pulmonis", "Right Hilus Pulmonis", "Aorta"]
    prob = np.zeros((len(names), 256, 256), np.float32)
    prob[1, 40:200, 30:110] = 1.0                               # right lung, down to its base
    prob[0, 40:120, 150:225] = 1.0                              # left lung, upper part only
    prob[2, 110:170, 100:160] = 1.0                             # heart
    roi = XR.anatomical_roi(prob, names, 16)[0]
    assert roi[196, 222] and roi[40:200, 30:110].all() and not roi[230:].any()   # left base inside, abdomen outside


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok  ", n)
    print("%d tests passed" % len(tests))
