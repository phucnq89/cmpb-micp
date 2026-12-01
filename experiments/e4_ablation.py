"""E4 - module-level ablation.

Every variant removes or replaces exactly one module of the framework and is evaluated with
the same images, the same full attack suite and the same metrics as the complete framework
(E2).  A fixed number of impostor images is presented to every record, so that the effect
of a module on discriminability is measured together with its effect on robustness.

Variants
    full                    complete framework (default configuration)
    grid_anchors            anchors on a regular grid instead of SIFT keypoints
    no_clearance            anchors may reach the ROI boundary (anchor.clearance = 0)
    no_relocation           no SIFT-based relocation of the ROI after the attack
    no_consensus            relocation selected by SIFT inliers only (no vote-consensus validation)
    redetect_anchors        anchors re-detected on the suspicious image, no relocation (VER-1 procedure)
    cartesian               Cartesian patch instead of the log-polar mapping
    cartesian_no_reloc      Cartesian patch and no relocation
    median_bits             median binarisation of the LL2 map instead of keyed spectral projections
    vote_hard               unweighted majority voting of the per-anchor watermark copies
    pixel_majority          pixel-wise majority voting of the binary maps, single share (VER-1 fusion)
    pixel_majority_median   VER-1 fusion with VER-1 binarisation
    single_anchor           K = 1 (no fusion)
    no_ecc                  payload without BCH coding (repetition only)
    hard_decoding           bounded-distance instead of maximum-likelihood BCH decoding
    dc_qim                  QIM on the block sum instead of the difference of two block sums
    pixel_qim               spatial QIM on single pixels (step chosen for a comparable PSNR)

Outputs (results/e4_ablation/): e4_ablation.csv, table_ablation.csv, table_ablation_groups.csv

Usage:  python -m experiments.e4_ablation [--only NAME ...]
"""
import numpy as np
import pandas as pd

from experiments import common as X, e2_robustness as E2
from cmpb import config as C, metrics, scheme

VARIANTS = [
    ("full", {}),
    ("grid_anchors", {"anchor.mode": "grid"}),
    ("no_clearance", {"anchor.clearance": 0}),
    ("no_relocation", {"register.enabled": False}),
    ("no_consensus", {"register.consensus": False}),
    ("redetect_anchors", {"anchor.redetect": True, "register.enabled": False}),
    ("cartesian", {"feature.transform": "cartesian"}),
    ("cartesian_no_reloc", {"feature.transform": "cartesian", "register.enabled": False}),
    ("median_bits", {"feature.binarize": "median"}),
    ("vote_hard", {"feature.fusion": "vote"}),
    ("pixel_majority", {"feature.fusion": "pixel_majority"}),
    ("pixel_majority_median", {"feature.fusion": "pixel_majority", "feature.binarize": "median"}),
    ("single_anchor", {"anchor.K": 1}),
    ("no_ecc", {"embed.ecc": "none"}),
    ("hard_decoding", {"embed.decoding": "hard"}),
    ("dc_qim", {"embed.coef": "dc"}),
    ("pixel_qim", {"embed.coef": "dc", "embed.block": 1, "embed.delta": 6}),
]
MODULE = {"full": "-", "grid_anchors": "SIFT anchors", "no_clearance": "anchor clearance", "no_relocation": "SIFT relocation", "no_consensus": "consensus validation",
          "redetect_anchors": "stored anchors + relocation", "cartesian": "log-polar", "cartesian_no_reloc": "log-polar + relocation",
          "median_bits": "keyed projection", "vote_hard": "vote weighting", "pixel_majority": "decision-level voting",
          "pixel_majority_median": "voting + projection", "single_anchor": "multi-anchor fusion", "no_ecc": "ECC",
          "hard_decoding": "soft decoding", "dc_qim": "differential QIM", "pixel_qim": "block-domain QIM"}
N_IMPOSTORS = 8


def worker(payload):
    variant, over, i, items, cfg0 = payload
    cfg = C.with_overrides(cfg0, over)
    item = items[i]
    try:
        rows = E2.run_image(item, cfg, extra={"variant": variant, "cls": "genuine"})
    except scheme.CapacityError:
        return [{"variant": variant, "cls": "capacity_error", "name": item["name"], "modality": item["modality"]}]
    img, roi, wm = X.materialise(item, cfg)
    keys = X.keys_for(item, cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    for r in rows:
        r["ssim_embed"] = np.nan
    rows[0]["ssim_embed"] = metrics.ssim(img, prot)
    same = X.same_content(cfg)
    rng = np.random.default_rng([int(cfg.seed), 404, i])
    others = [j for j in range(len(items)) if j != i and frozenset((item["name"], items[j]["name"])) not in same]
    for j in rng.choice(others, min(N_IMPOSTORS, len(others)), replace=False):
        other = X.materialise(items[int(j)], cfg)[0]
        row = {"variant": variant, "cls": "impostor", "name": item["name"], "modality": item["modality"],
               "attack": items[int(j)]["name"], "group": "impostor"}
        row.update(X.public(scheme.verify(other, rec, wm, keys, cfg)))
        rows.append(row)
    return rows


def summarise(df, cfg):
    df = X.decide(df[df.cls.isin(["genuine", "impostor"])], cfg)
    df["reloc_fail"] = df.reg_err > E2.RELOC_FAIL_PX
    rows, grows = [], []
    for v, _ in VARIANTS:
        g = df[df.variant == v]
        if g.empty:
            continue
        gen, imp = g[(g.cls == "genuine") & (g.attack != "none")], g[g.cls == "impostor"]
        clean = g[(g.cls == "genuine") & (g.attack == "none")]
        rows.append({"variant": v, "removed_module": MODULE[v], "n_images": int(gen.name.nunique()),
                     "psnr": clean.psnr_embed.mean(), "ssim": clean.ssim_embed.mean(),
                     "nc": gen.nc.mean(), "nc_min": gen.nc.min(), "ber_zero": gen.ber_zero.mean(), "ber_roni": gen.ber_roni.mean(),
                     "s_final": gen.s_final.mean(), "own": gen.own.mean(), "accept": gen.accept.mean(),
                     "reloc_fail": gen.reloc_fail.mean(), "imp_nc_mean": imp.nc.mean(), "imp_nc_std": imp.nc.std(),
                     "imp_ber_std": imp.ber_zero.std(), "imp_nc_max": imp.nc.max(),
                     "imp_own": imp.own.mean(), "dprime": metrics.dprime(gen.nc.values, imp.nc.values),
                     "margin_nc": gen.nc.quantile(0.01) - imp.nc.max()})
        for grp, gg in gen.groupby("group", sort=False):
            grows.append({"variant": v, "group": grp, "nc": gg.nc.mean(), "ber_zero": gg.ber_zero.mean(),
                          "ber_roni": gg.ber_roni.mean(), "s_final": gg.s_final.mean(), "own": gg.own.mean(),
                          "accept": gg.accept.mean(), "reloc_fail": gg.reloc_fail.mean()})
    return pd.DataFrame(rows), pd.DataFrame(grows)


def main():
    p = X.parser(__doc__)
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e4_ablation"
    X.begin(exp, cfg, a.fresh)
    items = X.load_items(cfg, a.limit)
    tasks = [("%s__%s" % (v, it["name"]), (v, over, i, items, cfg)) for v, over in VARIANTS if not a.only or v in a.only
             for i, it in enumerate(items)]
    missing, df = X.run_tasks(exp, tasks, worker, a.procs, a.budget, finalise=lambda t: X.refresh(t, cfg, alarms=False))
    if df is not None and not a.only:
        t, g = summarise(df, cfg)
        d = X.out_dir(exp)
        t.round(4).to_csv(d + "/table_ablation.csv", index=False)
        g.round(4).to_csv(d + "/table_ablation_groups.csv", index=False)
        X.save_json(exp, "config.json", cfg)
        print(t.round(3).to_string(index=False))
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
