"""E8 - comparison with re-implemented baselines on the same images, watermarks, attack
parameters and metrics.

Baselines (one per category named by the reviewers)
    dwt_dct     classical zero-watermarking: DWT-DCT perceptual hash (32 sign bits)
    vgg_fc_dct, vgg_conv_dct
                deep-feature zero-watermarking: ImageNet pre-trained VGG19 (class scores, or
                averaged activations of the last convolutional block) + DCT (32 sign bits)
    roni_qim    ROI/RONI embedding: watermark embedded in the RONI, ROI intact
The proposed framework is taken from E2 (Path 1: NC and BER of the recovered watermark).

Besides robustness, the uniqueness of every zero-watermarking method is measured by presenting
each image to the zero-watermark of every other image (impostor trials): a method is only
useful when the watermark is recovered from the registered image and not from other images.

Outputs (results/e8_baselines/):
    e8_baselines.csv               one row per (method, image, attack)
    table_baselines_groups.csv     NC / BER per method and attack group, impostor statistics, PSNR
    table_baselines_per_attack.csv NC and BER per method and attack
    table_baselines_impostor.csv   impostor NC distribution and separation per method

Usage:  python -m experiments.e8_baselines --vgg /path/to/vgg19_imagenet.pth
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from experiments import common as X      # noqa: E402
from cmpb import attacks, chaos, config as C, metrics      # noqa: E402
from cmpb.baselines import roni_embed, vgg19, zero_wm      # noqa: E402

NET = None                  # VGG19 weights, loaded once in the parent process and shared by the workers
METHODS = {"dwt_dct": "DWT-DCT hash (classical zero-watermarking)",
           "vgg_fc_dct": "VGG19 class scores + DCT hash (deep-feature zero-watermarking)",
           "vgg_conv_dct": "VGG19 convolutional features + DCT hash (deep-feature zero-watermarking)",
           "roni_qim": "RONI-QIM (region-based embedding)", "proposed": "Proposed (Path 1)"}
HASH_METHODS = ("dwt_dct", "vgg_fc_dct", "vgg_conv_dct")


def _bits(v):
    """Bit vector as text.  The leading letter keeps CSV readers from parsing it as a number."""
    return "b" + "".join(str(int(b)) for b in v)


def worker(payload):
    method, item, cfg = payload
    img, roi, wm = X.materialise(item, cfg)
    key = X.keys_for(item, cfg)["kw"]
    suite = X.eval_suite()
    base = {"method": method, "name": item["name"], "modality": item["modality"]}
    rows = []
    if method == "roni_qim":
        try:
            prot, slots = roni_embed.embed(img, roi, wm, key, cfg)
        except ValueError:
            return [dict(base, attack="capacity_error")]
        psnr = metrics.psnr(img, prot)
        cases = [("none", "none", prot)] + [(a["name"], a["group"], a["fn"](prot, attacks.attack_rng(cfg.seed, item["name"], a["name"]))) for a in suite]
        for name, group, x in cases:
            w = roni_embed.extract(x, slots, img.shape[:2], wm.shape, key, cfg)
            rows.append(dict(base, attack=name, group=group, nc=metrics.nc(wm, w), ber=metrics.ber(wm, w), psnr_embed=psnr, fv=""))
        return rows
    w_s = chaos.scramble(wm, key)
    if method == "dwt_dct":
        hashers = {"dwt_dct": zero_wm.DwtDctHash().features}
        feats = lambda x: {"dwt_dct": hashers["dwt_dct"](x)}
    else:                                                    # one forward pass serves both deep variants
        global NET
        if NET is None:                                      # worker started without fork: load the weights here
            NET = vgg19.VGG19(os.environ["CMPB_VGG"])

        def feats(x):
            scores, gap = NET.forward(x, both=True)
            return {"vgg_fc_dct": zero_wm.DeepDctHash.hash_fc(scores), "vgg_conv_dct": zero_wm.DeepDctHash.hash_conv(gap)}
    f0 = feats(img)
    zw = {m: w_s ^ np.resize(fv, wm.shape[1])[None, :] for m, fv in f0.items()}
    for m, fv in f0.items():
        rows.append(dict(base, method=m, attack="none", group="none", nc=1.0, ber=0.0, psnr_embed=float("inf"), fv=_bits(fv)))
    for a in suite:
        x = a["fn"](img, attacks.attack_rng(cfg.seed, item["name"], a["name"]))
        for m, fv in feats(x).items():
            w = zero_wm._HashZW.recover_from_fv(fv, zw[m], key)
            rows.append(dict(base, method=m, attack=a["name"], group=a["group"], nc=metrics.nc(wm, w), ber=metrics.ber(wm, w),
                             psnr_embed=float("inf"), fv=_bits(fv)))
    return rows


def impostor_trials(df, cfg):
    """Present the clean image j to the zero-watermark of image i (hash baselines)."""
    items = {it["name"]: it for it in X.load_items(cfg)}
    same = X.same_content(cfg)
    rows = []
    for method in HASH_METHODS:
        clean = df[(df.method == method) & (df.attack == "none")]
        if clean.empty:
            continue
        fv = {r["name"]: np.array([int(c) for c in str(r["fv"])[1:]], np.uint8) for _, r in clean.iterrows()}
        for i in fv:
            wm = X.materialise(items[i], cfg)[2]
            key = X.keys_for(items[i], cfg)["kw"]
            zw = chaos.scramble(wm, key) ^ np.resize(fv[i], wm.shape[1])[None, :]
            for j in fv:
                if i == j or frozenset((i, j)) in same:
                    continue
                w = zero_wm._HashZW.recover_from_fv(fv[j], zw, key)
                rows.append({"method": method, "name": i, "other": j, "nc": metrics.nc(wm, w), "ber": metrics.ber(wm, w),
                             "fv_distance": int((fv[i] != fv[j]).sum())})
    return pd.DataFrame(rows)


def analyse(df, cfg, d):
    df = df[df.attack != "capacity_error"].copy()
    imp = impostor_trials(df, cfg)
    e2 = os.path.join(X.RESULTS, "e2_robustness", "e2_robustness.csv")
    e3 = os.path.join(X.RESULTS, "e3_decision", "e3_decision.csv")
    if os.path.exists(e2):
        p = pd.read_csv(e2)
        df = pd.concat([df, pd.DataFrame({"method": "proposed", "name": p.name, "modality": p.modality, "attack": p.attack,
                                           "group": p.group, "nc": p.nc, "ber": p.ber_zero, "psnr_embed": p.psnr_embed})], ignore_index=True)
    if os.path.exists(e3):
        n = pd.read_csv(e3)
        n = n[n.cls == "impostor"]
        imp = pd.concat([imp, pd.DataFrame({"method": "proposed", "name": n.name, "other": n.other, "nc": n.nc, "ber": n.ber_zero})], ignore_index=True)
    imp.round(5).to_csv(d + "/impostor_trials.csv", index=False)
    att = df[df.attack != "none"]
    order = [a["name"] for a in attacks.build_suite() if a["name"] in set(att.attack)]
    per = att.pivot_table(index="attack", columns="method", values=["nc", "ber"], aggfunc="mean").reindex(order)
    per.columns = ["%s_%s" % c for c in per.columns]
    per.round(4).to_csv(d + "/table_baselines_per_attack.csv")
    rows = []
    for m in [k for k in METHODS if k in set(df.method)]:
        a = att[att.method == m]
        row = {"method": m, "description": METHODS[m], "n_images": a.name.nunique(),
               "psnr": float(df[(df.method == m) & (df.attack == "none")].psnr_embed.replace(np.inf, np.nan).mean())}
        for grp in ("conventional", "geometric", "compound"):
            g = a[a.group == grp]
            row.update({"nc_" + grp: g.nc.mean(), "ber_" + grp: g.ber.mean()})
        row.update(nc_all=a.nc.mean(), ber_all=a.ber.mean(), nc_min=a.nc.min())
        i = imp[imp.method == m]
        if len(i):
            row.update(imp_nc_mean=i.nc.mean(), imp_nc_max=i.nc.max(), imp_ber_min=i.ber.min(),
                       imp_share_nc_above_0_9=float((i.nc >= 0.9).mean()),
                       eer=metrics.eer(a.nc.values, i.nc.values)[0], dprime=metrics.dprime(a.nc.values, i.nc.values),
                       auc=metrics.roc_curve(a.nc.values, i.nc.values)[3])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(d + "/table_baselines_groups.csv", index=False)
    if len(imp):
        imp.groupby("method").nc.describe().round(4).to_csv(d + "/table_baselines_impostor.csv")
    return t


def main():
    global NET
    p = X.parser(__doc__)
    p.add_argument("--vgg", default=os.path.join(X.ROOT, "weights", "vgg19_imagenet.pth"), help="PyTorch state dict of VGG19")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e8_baselines"
    X.begin(exp, cfg, a.fresh)
    items = X.load_items(cfg, a.limit)
    methods = ["dwt_dct", "roni_qim"]
    if os.path.exists(a.vgg):
        os.environ["CMPB_VGG"] = a.vgg
        NET = vgg19.VGG19(a.vgg)
        methods.append("vgg")
    else:
        print("VGG19 weights not found (%s): the deep-feature baseline is skipped" % a.vgg)
    tasks = [("%s__%s" % (m, it["name"]), (m, it, cfg)) for m in methods for it in items]
    missing, df = X.run_tasks(exp, tasks, worker, a.procs, a.budget)
    if df is not None:
        t = analyse(df, cfg, X.out_dir(exp))
        X.save_json(exp, "config.json", cfg)
        print(t.round(3).T.to_string())
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
