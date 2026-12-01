"""E1 - imperceptibility, diagnostic fidelity and embedding capacity.

For every host image: global / RONI PSNR and SSIM of the protected image, proof that no ROI
pixel is altered (number of changed ROI pixels, ROI PSNR), largest pixel change, payload
capacity and repetition factor, size of the registration record, and for colour images the
deviation of the chrominance components and the CIELAB colour difference.

Outputs (results/e1_fidelity/):
    e1_fidelity.csv, table_fidelity_by_modality.csv, table_colour.csv, table_record_storage.csv

Usage:  python -m experiments.e1_fidelity
"""
import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import config as C, metrics, scheme


def _ycbcr(img):
    x = img.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 128 + 0.564 * (b - y), 128 + 0.713 * (r - y)


def worker(payload):
    item, cfg = payload
    img, roi, wm = X.materialise(item, cfg)
    keys = X.keys_for(item, cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    out = scheme.verify(prot, rec, wm, keys, cfg)
    diff = np.abs(prot.astype(int) - img.astype(int))
    dmax = diff.reshape(diff.shape[0], diff.shape[1], -1).max(axis=2)
    row = {"name": item["name"], "modality": item["modality"], "colour": img.ndim == 3,
           "roi_fraction": float(roi.mean()), "psnr_global": metrics.psnr(img, prot),
           "psnr_roni": metrics.psnr(img, prot, ~roi), "psnr_roi": metrics.psnr(img, prot, roi),
           "ssim": metrics.ssim(img, prot), "roi_changed_pixels": int((dmax[roi] > 0).sum()),
           "roni_changed_fraction": float((dmax[~roi] > 0).mean()), "max_abs_diff": int(dmax.max()),
           "payload_bits": rec.meta["digest_bits"], "coded_bits": rec.meta["n_coded"], "slots": rec.meta["n_slots"],
           "repetition": rec.meta["repetition"], "unrealised_slots": rec.meta["embed_failed_slots"],
           "anchors": rec.meta["k_eff"], "nc_clean": out["nc"], "ber_zero_clean": out["ber_zero"],
           "ber_roni_clean": out["ber_roni"], "consensus_clean": out["consensus"],
           "tamper_cluster_clean": out["tamper_cluster"]}
    row.update({"bytes_" + k: v for k, v in rec.storage().items()})
    row["bytes_total"] = sum(rec.storage().values())
    if img.ndim == 3:
        y0, cb0, cr0 = _ycbcr(img)
        y1, cb1, cr1 = _ycbcr(prot)
        lab0 = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        lab1 = cv2.cvtColor(prot.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        de = np.sqrt(((lab0 - lab1) ** 2).sum(axis=2))
        row.update(max_abs_dcb=float(np.abs(cb1 - cb0).max()), max_abs_dcr=float(np.abs(cr1 - cr0).max()),
                   mean_abs_dy_roni=float(np.abs(y1 - y0)[~roi].mean()), delta_e_mean_roni=float(de[~roi].mean()),
                   delta_e_max=float(de.max()), psnr_r=metrics.psnr(img[..., 0], prot[..., 0]),
                   psnr_g=metrics.psnr(img[..., 1], prot[..., 1]), psnr_b=metrics.psnr(img[..., 2], prot[..., 2]))
    return [row]


def main():
    p = X.parser(__doc__)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e1_fidelity"
    X.begin(exp, cfg, a.fresh, alarms=True)
    items = X.load_items(cfg, a.limit)
    missing, df = X.run_tasks(exp, [(it["name"], (it, cfg)) for it in items], worker, a.procs, a.budget)
    if df is not None:
        d = X.out_dir(exp)
        cols = ["roi_fraction", "psnr_global", "psnr_roni", "ssim", "roi_changed_pixels", "max_abs_diff", "repetition", "slots"]
        t = df.groupby("modality")[cols].mean()
        t.loc["Average"] = df[cols].mean()
        t.round(4).to_csv(d + "/table_fidelity_by_modality.csv")
        col = df[df.colour]
        if len(col):
            cc = ["psnr_global", "psnr_r", "psnr_g", "psnr_b", "max_abs_dcb", "max_abs_dcr", "delta_e_mean_roni", "delta_e_max"]
            tc = col.groupby("modality")[cc].agg(["mean", "max"])
            tc.columns = ["%s_%s" % c for c in tc.columns]
            tc.round(4).to_csv(d + "/table_colour.csv")
        b = [c for c in df.columns if c.startswith("bytes_")]
        df.groupby("modality")[b].mean().round(0).to_csv(d + "/table_record_storage.csv")
        X.save_json(exp, "config.json", cfg)
        print(t.round(3).to_string())
        assert int(df.roi_changed_pixels.sum()) == 0, "ROI was modified"
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
