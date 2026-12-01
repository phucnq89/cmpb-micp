"""E5 - parameter sensitivity.

One-at-a-time sweeps around the default configuration.  For every setting, each host image
is protected, attacked with the 27-setting core suite and verified; in addition a fixed
number of other images is presented as impostors, so that every setting is characterised by
its fidelity (PSNR, SSIM), its robustness (NC, BER of both paths, acceptance) and its
discriminability (impostor scores).  The summary is also given per imaging modality.

Sweeps:  K (anchors), anchor clearance, Delta (QIM step), sigma (pre-smoothing), n_low and
gamma (signature spectrum), digest budget, template size.  The default setting is evaluated once and shared
by all sweeps.

Outputs (results/e5_sensitivity/):
    e5_sensitivity.csv           one row per (setting, image, trial)
    table_sweeps.csv             one row per setting
    table_sweeps_modality.csv    one row per (setting, modality)

Usage:  python -m experiments.e5_sensitivity [--only K delta ...]
"""
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import attacks, config as C, metrics, scheme

SWEEPS = [
    ("K", "anchor.K", [1, 3, 5, 7, 9, 11, 13]),
    ("clearance", "anchor.clearance", [0, 12, 24, 36, 48]),
    ("delta", "embed.delta", [16, 24, 32, 40, 48, 64]),
    ("sigma", "feature.presmooth_sigma", [0.5, 1.5, 2.5, 3.5]),
    ("n_low", "feature.n_low", [8, 16, 24]),
    ("gamma", "feature.gamma", [0.0, 1.0, 2.0]),
    ("digest_bits", "digest.max_bits", [126, 256, 504]),
    ("template", "register.n_template", [100, 200, 400]),
]
N_IMPOSTORS = 8


def _get(cfg, key):
    node = cfg
    for part in key.split("."):
        node = node[part]
    return node


def worker(payload):
    sweep, key, val, i, items, cfg0 = payload
    cfg = cfg0 if sweep == "default" else C.with_overrides(cfg0, {key: val})
    item = items[i]
    img, roi, wm = X.materialise(item, cfg)
    keys = X.keys_for(item, cfg)
    base = {"sweep": sweep, "value": val, "name": item["name"], "modality": item["modality"]}
    try:
        prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    except scheme.CapacityError:
        return [dict(base, cls="capacity_error", attack="-", group="-")]
    base.update(psnr=metrics.psnr(img, prot), ssim=metrics.ssim(img, prot), k_eff=rec.meta["k_eff"],
                repetition=rec.meta["repetition"], n_per=rec.meta["n_per"])
    rows = []
    for a in X.core_suite():
        att = a["fn"](prot, attacks.attack_rng(cfg.seed, item["name"], a["name"]))
        rows.append(dict(base, cls="genuine", attack=a["name"], group=a["group"], **X.public(scheme.verify(att, rec, wm, keys, cfg))))
    same = X.same_content(cfg)
    rng = np.random.default_rng([int(cfg.seed), 505, i])
    others = [j for j in range(len(items)) if j != i and frozenset((item["name"], items[j]["name"])) not in same]
    for j in rng.choice(others, min(N_IMPOSTORS, len(others)), replace=False):
        other = X.materialise(items[int(j)], cfg)[0]
        rows.append(dict(base, cls="impostor", attack=items[int(j)]["name"], group="impostor",
                         **X.public(scheme.verify(other, rec, wm, keys, cfg))))
    return rows


def summarise(df, cfg):
    df = X.decide(df[df.cls.isin(["genuine", "impostor"])], cfg)

    def agg(g):
        gen, imp = g[g.cls == "genuine"], g[g.cls == "impostor"]
        return pd.Series({
            "n_images": gen.name.nunique(), "psnr": gen.groupby("name").psnr.first().mean(),
            "ssim": gen.groupby("name").ssim.first().mean(), "repetition": gen.groupby("name").repetition.first().mean(),
            "nc": gen.nc.mean(), "nc_min": gen.nc.min(), "ber_zero": gen.ber_zero.mean(), "ber_zero_max": gen.ber_zero.max(),
            "ber_roni": gen.ber_roni.mean(), "s_final": gen.s_final.mean(), "own": gen.own.mean(), "accept": gen.accept.mean(),
            "imp_nc_mean": imp.nc.mean(), "imp_nc_max": imp.nc.max(), "imp_ber_std": imp.ber_zero.std(),
            "imp_own": imp.own.mean(), "imp_accept": imp.accept.mean(),
            "margin_nc": gen.nc.quantile(0.01) - imp.nc.max(), "dprime": metrics.dprime(gen.nc.values, imp.nc.values)})

    shared = df[df.sweep == "default"]                       # the default setting belongs to every sweep
    parts = [df[df.sweep != "default"]]
    for sweep, key, vals in SWEEPS:
        parts.append(shared.assign(sweep=sweep, value=_get(cfg, key)))
    df = pd.concat(parts, ignore_index=True)
    df["value"] = df["value"].astype(float)
    order = {s[0]: k for k, s in enumerate(SWEEPS)}
    t = df.groupby(["sweep", "value"]).apply(agg).reset_index()
    t = t.sort_values(["sweep", "value"], key=lambda c: c.map(order) if c.name == "sweep" else c).reset_index(drop=True)
    m = df.groupby(["sweep", "value", "modality"]).apply(agg).reset_index()
    return t, m


def main():
    p = X.parser(__doc__)
    p.add_argument("--only", nargs="*", default=[], help="run only these sweeps")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e5_sensitivity"
    X.begin(exp, cfg, a.fresh)
    items = X.load_items(cfg, a.limit)
    tasks = [("default__%s" % it["name"], ("default", "", 0, i, items, cfg)) for i, it in enumerate(items)]
    for sweep, key, vals in SWEEPS:
        if a.only and sweep not in a.only:
            continue
        for v in ((vals[0], vals[-1]) if X.SMOKE else vals):          # quick check: extreme values only
            if v == _get(cfg, key):
                continue
            for i, it in enumerate(items):
                tasks.append(("%s=%s__%s" % (sweep, v, it["name"]), (sweep, key, v, i, items, cfg)))
    missing, df = X.run_tasks(exp, tasks, worker, a.procs, a.budget, finalise=lambda t: X.refresh(t, cfg, alarms=False))
    if df is not None and not a.only:
        t, m = summarise(df, cfg)
        d = X.out_dir(exp)
        t.round(4).to_csv(d + "/table_sweeps.csv", index=False)
        m.round(4).to_csv(d + "/table_sweeps_modality.csv", index=False)
        X.save_json(exp, "config.json", cfg)
        print(t.round(3).to_string(index=False))
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
