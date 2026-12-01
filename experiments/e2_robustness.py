"""E2 - robustness of both verification paths and reliability of the post-attack relocation.

For every host image the protected image is attacked with the full suite (69 settings:
27 conventional, 32 geometric, 10 compound) and verified.  One row per (image, attack) with
the scores of both paths, the alignment that was selected and the relocation error measured
against the known geometry of the attack.

Outputs (results/e2_robustness/):
    e2_robustness.csv          one row per (image, attack)
    table_per_attack.csv       mean NC, BER_zero, BER_roni, S_final, acceptance and relocation failure per attack
    table_per_group.csv        the same, aggregated per attack group
    table_per_modality.csv     the same, aggregated per imaging modality
    table_relocation.csv       relocation statistics per attack family

Usage:  python -m experiments.e2_robustness [--tag NAME --set key=value ...]
"""
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import attacks, config as C, metrics, register as reg, scheme

RELOC_FAIL_PX = 2.0          # a relocation error above this value is counted as a localisation failure


def verify_row(att, rec, wm, keys, cfg, gt, pts):
    out = scheme.verify(att, rec, wm, keys, cfg)
    row = X.public(out)
    row["reg_err"] = reg.registration_error(out["_mat"], gt, pts)
    return row


def run_image(item, cfg, suite=None, extra=None):
    img, roi, wm = X.materialise(item, cfg)
    keys = X.keys_for(item, cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    pts = X.roi_points(roi)
    h, w = rec.shape
    base = {"name": item["name"], "modality": item["modality"], "wm": item["wm_name"],
            "psnr_embed": metrics.psnr(img, prot), "k_eff": rec.meta["k_eff"], "repetition": rec.meta["repetition"]}
    base.update(extra or {})
    rows = []
    row = dict(base, attack="none", group="none", family="none", label="No attack", param="-", psnr_attack=float("inf"))
    row.update(verify_row(prot, rec, wm, keys, cfg, np.eye(3), pts))
    rows.append(row)
    for a in (suite if suite is not None else X.eval_suite()):
        att = a["fn"](prot, attacks.attack_rng(cfg.seed, item["name"], a["name"]))
        row = dict(base, attack=a["name"], group=a["group"], family=a["family"], label=a["label"], param=a["param"],
                   psnr_attack=metrics.psnr(prot, att))
        row.update(verify_row(att, rec, wm, keys, cfg, a["gt"](h, w), pts))
        rows.append(row)
    return rows


def worker(payload):
    item, cfg, core = payload
    return run_image(item, cfg, X.core_suite() if core else None)


def decide(df, cfg):
    """Re-evaluate both decision levels from the stored scores with the thresholds of cfg."""
    df = X.decide(df, cfg)
    df["reloc_fail"] = df.reg_err > RELOC_FAIL_PX
    df["unconfirmed"] = df.consensus < float(cfg.register.consensus_min)
    df["tamper_alarm"] = df.tamper_cluster >= int(cfg.integrity.min_cluster)
    return df


COLS = ["nc", "ber_zero", "ber_roni", "s_w", "s_f", "s_final", "own", "accept", "reloc_fail", "reg_err", "unconfirmed",
        "tamper_alarm"]


def summarise(df, cfg):
    df = decide(df[df.attack != "none"], cfg)
    order = [a["name"] for a in attacks.build_suite() if a["name"] in set(df.attack)]
    per = df.groupby(["group", "family", "label", "param", "attack"], sort=False)[COLS].mean().reset_index()
    per = per.set_index("attack").loc[order].reset_index()
    grp = df.groupby("group", sort=False)[COLS].mean()
    grp.loc["all"] = df[COLS].mean()
    mod = df.groupby("modality")[COLS].mean()
    return per, grp, mod


def relocation_table(df, cfg):
    d = df[df.attack != "none"].copy()
    d["reloc_fail"] = d.reg_err > RELOC_FAIL_PX
    d["self_reported_fail"] = d.consensus < float(cfg.register.consensus_min)
    d["aligned"] = d.reg_label != "identity"
    g = d.groupby(["group", "label"], sort=False)
    t = g.agg(n=("reg_err", "size"), aligned_rate=("aligned", "mean"), err_mean=("reg_err", "mean"),
              err_max=("reg_err", "max"), fail_rate=("reloc_fail", "mean"),
              unconfirmed_rate=("self_reported_fail", "mean"), consensus_min=("consensus", "min"),
              consensus_mean=("consensus", "mean"), hypotheses=("n_hyp", "mean"))
    t = t.reset_index()
    tot = pd.DataFrame([{"group": "all", "label": "All attacks", "n": len(d), "aligned_rate": d.aligned.mean(),
                         "err_mean": d.reg_err.mean(), "err_max": d.reg_err.max(), "fail_rate": d.reloc_fail.mean(),
                         "unconfirmed_rate": d.self_reported_fail.mean(), "consensus_min": d.consensus.min(),
                         "consensus_mean": d.consensus.mean(), "hypotheses": d.n_hyp.mean()}])
    return pd.concat([t, tot], ignore_index=True)


def main():
    p = X.parser(__doc__)
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    p.add_argument("--core", action="store_true", help="use the 27-setting core suite instead of the full suite")
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e2_robustness" + ("_" + a.tag if a.tag else "")
    items = X.load_items(cfg, a.limit)
    X.begin(exp, cfg, a.fresh, alarms=True)
    missing, df = X.run_tasks(exp, [(it["name"], (it, cfg, a.core)) for it in items], worker, a.procs, a.budget,
                              finalise=lambda t: X.refresh(t, cfg))
    if df is not None:
        per, grp, mod = summarise(df, cfg)
        d = X.out_dir(exp)
        per.round(4).to_csv(d + "/table_per_attack.csv", index=False)
        grp.round(4).to_csv(d + "/table_per_group.csv")
        mod.round(4).to_csv(d + "/table_per_modality.csv")
        relocation_table(df, cfg).round(4).to_csv(d + "/table_relocation.csv", index=False)
        X.save_json(exp, "config.json", cfg)
        print(grp.round(3).to_string())
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
