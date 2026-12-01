"""E9 - generalisation and deployment cost.

Parts
    resolution   host images at 256, 512 and 1024 pixels (all other parameters unchanged)
    wm_size      watermarks of 16 x 16, 32 x 32 and 64 x 64 bits; extracted watermarks are stored
    roi_mask     segmentation errors: the mask used for protection is dilated, eroded or shifted
                 with respect to the reference mask; the number of reference-ROI pixels that the
                 embedding would alter is reported together with the verification scores
    roi_size     ROI replaced by a central ellipse covering 7 % to 64 % of the image
    mask_sync    the slot layout is re-derived at verification from a displaced mask (motivates
                 storing the layout in the record)
    timing       running time per stage, peak memory and record size (run with --procs 1)

Every setting is evaluated with the 27-setting core suite.

Outputs (results/e9_scale/): e9_scale.csv, table_<part>.csv, extracted_watermarks.csv

Usage:  python -m experiments.e9_scale [--part NAME ...]
"""
import copy
import time
import tracemalloc

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import attacks, config as C, embed as emb, imageio, metrics, roi as R, scheme

SIZES = (256, 512, 1024)
WM_SIZES = (16, 32, 64)
MASK_OPS = (("none", 0), ("dilate", 4), ("dilate", 8), ("dilate", 16), ("erode", 4), ("erode", 8), ("erode", 16),
            ("shift_x", 4), ("shift_x", 8), ("shift_x", 16))
ELLIPSES = (0.3, 0.5, 0.7, 0.9)
SYNC_OPS = (("shift_x", 1), ("shift_x", 2), ("shift_x", 4), ("dilate", 1), ("dilate", 2), ("erode", 2))
SHOW = ("none", "gauss_0.05", "sp_0.05", "jpeg_50", "median_5", "rot_-30", "crop_0.20", "scale0.25+crop0.10")
KEEP = ("nc", "ber_zero", "ber_roni", "s_w", "s_f", "consensus", "reg_status", "tamper_alarm")


def _bits(a):
    """Bit array as text.  The leading letter keeps CSV readers from parsing it as a number."""
    return "b" + "".join(str(int(b)) for b in np.asarray(a).ravel())


def _suite_rows(base, prot, rec, wm, keys, cfg, item, store_wm=False):
    rows = []
    cases = [{"name": "none", "group": "none", "fn": lambda im, rng: im}] + X.core_suite()
    done = {c["name"] for c in cases}
    extra = [a for a in attacks.build_suite() if a["name"] in SHOW and a["name"] not in done] if store_wm else []
    for a in cases + extra:
        att = a["fn"](prot, attacks.attack_rng(cfg.seed, item["name"], a["name"]))
        out = scheme.verify(att, rec, wm, keys, cfg)
        row = dict(base, attack=a["name"], group=a["group"], core=a["name"] in attacks.CORE or a["name"] == "none",
                   **{k: out[k] for k in KEEP})
        if store_wm and a["name"] in SHOW:
            row["w_hat"] = _bits(out["_w_hat"])
        rows.append(row)
    return rows


def _protect(item, cfg, roi=None, wm=None):
    img, roi0, wm0 = X.materialise(item, cfg)
    roi = roi0 if roi is None else roi
    wm = wm0 if wm is None else wm
    keys = X.keys_for(item, cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    return img, roi0, roi, wm, keys, prot, rec


def worker(payload):
    part, setting, i, items, cfg0 = payload
    item = items[i]
    base = {"part": part, "setting": str(setting), "name": item["name"], "modality": item["modality"]}
    try:
        if part == "resolution":
            cfg = C.with_overrides(cfg0, {"image_size": int(setting)})
            img, _, roi, wm, keys, prot, rec = _protect(item, cfg)
            base.update(psnr=metrics.psnr(img, prot), repetition=rec.meta["repetition"], k_eff=rec.meta["k_eff"])
            return _suite_rows(base, prot, rec, wm, keys, cfg, item)
        if part == "wm_size":
            cfg = C.with_overrides(cfg0, {"wm_size": int(setting)})
            wm = None
            if int(setting) == 64:                                   # native 64 x 64 watermarks
                import os
                files = sorted(f for f in os.listdir(os.path.join(X.DATA, "watermarks")) if f.startswith("wm64_") and f.endswith(".png"))
                if files:
                    wm = imageio.read_watermark(os.path.join(X.DATA, "watermarks", files[i % len(files)]), 64)
            img, _, roi, wm, keys, prot, rec = _protect(item, cfg, wm=wm)
            base.update(psnr=metrics.psnr(img, prot), repetition=rec.meta["repetition"], k_eff=rec.meta["k_eff"],
                        w_ref=_bits(wm))
            return _suite_rows(base, prot, rec, wm, keys, cfg, item, store_wm=True)
        if part in ("roi_mask", "roi_size"):
            cfg = cfg0
            img, roi0, _ = X.materialise(item, cfg)
            if part == "roi_mask":
                kind, px = setting.split(":")
                roi = roi0 if kind == "none" else R.perturb_mask(roi0, kind, int(px))
            else:
                roi = R.segment_central(img, float(setting))
            img, roi0, roi, wm, keys, prot, rec = _protect(item, cfg, roi=roi)
            changed = np.abs(prot.astype(int) - img.astype(int)).reshape(img.shape[0], img.shape[1], -1).max(axis=2) > 0
            base.update(psnr=metrics.psnr(img, prot), repetition=rec.meta["repetition"], k_eff=rec.meta["k_eff"],
                        roi_fraction=float(roi.mean()), ref_roi_changed_pixels=int((changed & roi0).sum()),
                        ref_roi_changed_fraction=float((changed & roi0).sum()) / max(1, int(roi0.sum())),
                        psnr_ref_roi=metrics.psnr(img, prot, roi0))
            return _suite_rows(base, prot, rec, wm, keys, cfg, item)
        if part == "mask_sync":
            cfg = cfg0
            img, roi0, roi, wm, keys, prot, rec = _protect(item, cfg)
            kind, px = setting.split(":")
            rec2 = copy.copy(rec)
            rec2.slots = emb.roni_slots(R.perturb_mask(roi0, kind, int(px)), int(cfg.roi.guard), int(cfg.embed.block), cfg.embed.coef)
            out = scheme.verify(prot, rec2, wm, keys, cfg)
            return [dict(base, attack="none", group="none", core=True, slots_ref=len(rec.slots), slots_used=len(rec2.slots),
                         **{k: out[k] for k in KEEP})]
        if part == "timing":
            cfg = C.with_overrides(cfg0, {"image_size": int(setting)})
            img, roi, wm = X.materialise(item, cfg)
            keys = X.keys_for(item, cfg)
            rows, reps = [], 3
            tp, tv = {}, {}
            t_prot, t_ver = [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                prot, rec = scheme.protect(img, roi, wm, keys, cfg, timer=tp)
                t_prot.append(time.perf_counter() - t0)
            cases = [a for a in attacks.build_suite() if a["name"] in ("jpeg_50", "gauss_0.05", "rot_+5")]
            atts = [prot] + [a["fn"](prot, attacks.attack_rng(cfg.seed, item["name"], a["name"])) for a in cases]
            for _ in range(reps):
                for x in atts:
                    t0 = time.perf_counter()
                    scheme.verify(x, rec, wm, keys, cfg, timer=tv)
                    t_ver.append(time.perf_counter() - t0)
            tracemalloc.start()
            scheme.protect(img, roi, wm, keys, cfg)
            mem_p = tracemalloc.get_traced_memory()[1]
            tracemalloc.reset_peak()
            scheme.verify(atts[-1], rec, wm, keys, cfg)
            mem_v = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            for stage, v in tp.items():
                rows.append(dict(base, phase="protect", stage=stage, ms=1000.0 * v / reps))
            for stage, v in tv.items():
                rows.append(dict(base, phase="verify", stage=stage, ms=1000.0 * v / (reps * len(atts))))
            rows.append(dict(base, phase="protect", stage="total", ms=1000.0 * float(np.mean(t_prot)), peak_mb=mem_p / 2.0 ** 20))
            rows.append(dict(base, phase="verify", stage="total", ms=1000.0 * float(np.mean(t_ver)), peak_mb=mem_v / 2.0 ** 20))
            st = rec.storage()
            rows.append(dict(base, phase="record", stage="storage_bytes", ms=np.nan, **{"bytes_" + k: v for k, v in st.items()},
                             bytes_total=sum(st.values())))
            return rows
    except scheme.CapacityError:
        return [dict(base, attack="capacity_error", group="-", core=False)]
    raise ValueError(part)


def _table(df, cfg, extra=()):
    g = X.decide(df[(df.attack != "capacity_error")], cfg)
    att = g[(g.attack != "none") & (g.core.astype(str) == "True")]
    t = att.groupby("setting", sort=False).agg(nc=("nc", "mean"), nc_min=("nc", "min"), ber_zero=("ber_zero", "mean"),
                                               ber_roni=("ber_roni", "mean"), own=("own", "mean"), accept=("accept", "mean"))
    first = g[g.attack == "none"].groupby("setting", sort=False)
    cols = [c for c in ("psnr", "repetition", "k_eff") + tuple(extra) if c in g.columns]
    t = first[cols].mean().join(t)
    t["n_images"] = first.name.nunique()
    cap = df[df.attack == "capacity_error"].groupby("setting").name.nunique()
    t["capacity_errors"] = cap.reindex(t.index).fillna(0).astype(int)
    return t


def analyse(df, cfg, d):
    out = {}
    for part, extra in (("resolution", ()), ("wm_size", ()), ("roi_size", ("roi_fraction",)),
                        ("roi_mask", ("roi_fraction", "ref_roi_changed_pixels", "ref_roi_changed_fraction", "psnr_ref_roi"))):
        p = df[df.part == part]
        if len(p):
            t = _table(p, cfg, extra)
            t.round(4).to_csv(d + "/table_%s.csv" % part)
            out[part] = t
    p = df[df.part == "mask_sync"]
    if len(p):
        t = p.groupby("setting", sort=False).agg(nc=("nc", "mean"), ber_roni=("ber_roni", "mean"), s_f=("s_f", "mean"),
                                                 slots_ref=("slots_ref", "mean"), slots_used=("slots_used", "mean"))
        t.round(4).to_csv(d + "/table_mask_sync.csv")
        out["mask_sync"] = t
    p = df[df.part == "timing"]
    if len(p):
        t = p[p.phase != "record"].pivot_table(index=["phase", "stage"], columns="setting", values="ms", aggfunc="mean", sort=False)
        t.round(2).to_csv(d + "/table_timing_ms.csv")
        m = p[p.stage == "total"].pivot_table(index="phase", columns="setting", values="peak_mb", aggfunc="mean")
        m.round(1).to_csv(d + "/table_memory_mb.csv")
        b = [c for c in p.columns if c.startswith("bytes_")]
        s = p[p.phase == "record"].groupby("setting", sort=False)[b].mean()
        s.round(0).to_csv(d + "/table_storage_bytes.csv")
        out["timing"], out["memory"], out["storage"] = t, m, s
    w = df[(df.part == "wm_size") & df.get("w_hat", pd.Series(dtype=object)).notna()] if "w_hat" in df.columns else df.iloc[0:0]
    if len(w):
        w[["setting", "name", "modality", "attack", "nc", "ber_zero", "w_ref", "w_hat"]].to_csv(d + "/extracted_watermarks.csv", index=False)
    return out


def main():
    p = X.parser(__doc__)
    p.add_argument("--part", nargs="*", default=[])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e9_scale"
    X.begin(exp, cfg, a.fresh)
    items = X.load_items(cfg, a.limit)
    first = [i for i, it in enumerate(items) if i == 0 or items[i - 1]["modality"] != it["modality"]]
    q = (lambda seq, n: seq[:n]) if X.SMOKE else (lambda seq, n: seq)      # quick check: fewer settings
    plan = [("resolution", s, range(len(items))) for s in SIZES]
    plan += [("wm_size", s, range(len(items))) for s in WM_SIZES]
    plan += [("roi_mask", "%s:%d" % op, range(len(items))) for op in q(MASK_OPS, 3)]
    plan += [("roi_size", f, range(len(items))) for f in q(ELLIPSES, 2)]
    plan += [("mask_sync", "%s:%d" % op, range(len(items))) for op in q(SYNC_OPS, 2)]
    plan += [("timing", s, q(first, 2)) for s in SIZES]
    tasks = [("%s=%s__%s" % (part, str(s).replace(":", "-"), items[i]["name"]), (part, s, i, items, cfg))
             for part, s, idx in plan if not a.part or part in a.part for i in idx]
    missing, df = X.run_tasks(exp, tasks, worker, a.procs, a.budget, finalise=lambda t: X.refresh(t, cfg, alarms=False))
    if df is not None and not a.part:
        out = analyse(df, cfg, X.out_dir(exp))
        X.save_json(exp, "config.json", cfg)
        for k, t in out.items():
            print("----", k)
            print(t.round(3).to_string())
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
