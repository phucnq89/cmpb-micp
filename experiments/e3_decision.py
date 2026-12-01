"""E3 - decision analysis: genuine versus non-genuine trials, ROC curves and the selection of
the fusion weight alpha and of the thresholds.

Positive trials   the protected images under the full attack suite (taken from E2).
Negative trials   generated here, one group per record:
    impostor          another protected image of the same owner is presented (all other images, or
                      dataset.max_impostors of them when the dataset is large)
    wrong_key         the protected image is verified with keys derived from another secret
    wrong_kw          only the watermark scrambling key is wrong
    false_claim       a second party registers its own watermark for the protected image
                      (zero-watermark ambiguity attack; the image itself is not modified)
    roi_substitution  the ROI content is replaced by that of another image, the RONI is kept
    roni_replacement  the RONI is replaced by the RONI of another protected image
                      (donor images of these two region-level forgeries: three drawn from all other
                      images and three drawn from the same modality, the closest candidates)
    roni_wipe         the payload is removed by smoothing the RONI
    unprotected       the original image (no payload) is presented

Outputs (results/e3_decision/):
    e3_decision.csv            one row per negative trial
    table_scores_by_class.csv  distribution of S_w, S_f per class
    table_top_impostor_pairs.csv   the 25 impostor pairs with the largest S_w (screening for images
                               that show the same content and should be declared in dataset.same_content)
    roc_*.csv                  ROC curves (ownership level and dual-path level)
    grid_alpha_tau.csv         acceptance of every class on the (alpha, tau) grid
    table_alpha.csv            for every alpha: admissible tau range and genuine acceptance
    table_ownership_operating_points.csv   ownership level at several values of tau_w: genuine acceptance
                               (all trials, attacked trials, per modality) and false acceptance (per class,
                               per modality of the record, impostors of the same modality)
    decision_summary.json      selected operating point and its justification

grid_alpha_tau.csv and table_alpha.csv analyse the fused score S_final alone.  The section
"configured" of decision_summary.json applies the two nested decision levels of scheme.decide:
ownership S_w >= tau_w, dual-path S_w >= tau_w and S_final >= tau.

Usage:  python -m experiments.e3_decision            (run after E2)
"""
import json
import os

import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import config as C, metrics, scheme, tamper

N_KEYS, N_CLAIMS, N_DONORS, N_DONORS_SAME = 5, 3, 3, 3
OWNERSHIP_NEG = ("impostor", "wrong_key", "wrong_kw", "roi_substitution")
OWN_POINTS = (0.78, 0.85, 0.90, 0.95)          # values of tau_w reported next to the configured one
MARGIN = 0.02


def _row(cls, item, other, out):
    r = {"cls": cls, "name": item["name"], "modality": item["modality"], "other": other}
    r.update({k: out[k] for k in ("nc", "ber_zero", "ber_roni", "s_w", "s_f", "consensus", "payload_quality", "reg_status")})
    return r


def worker(payload):
    i, items, cfg = payload
    item = items[i]
    img, roi, wm, keys, prot, rec = X.protect_cached(item, cfg)
    same = X.same_content(cfg)
    rng = np.random.default_rng([int(cfg.seed), 303, i])
    rows = []
    others = [j for j in range(len(items)) if j != i]
    for j in X.impostor_indices(i, items, cfg):                              # impostors
        pj = X.protect_cached(items[j], cfg)[4]
        cls = "same_content" if frozenset((item["name"], items[j]["name"])) in same else "impostor"
        rows.append(_row(cls, item, items[j]["name"], scheme.verify(pj, rec, wm, keys, cfg)))
    for r in range(N_KEYS):                                                  # wrong keys
        cw = C.with_overrides(cfg, {"secret.kw": "wrong-%d-W" % r, "secret.kf": "wrong-%d-F" % r})
        kwrong = scheme.make_keys(cw, item["name"])
        rows.append(_row("wrong_key", item, "key%d" % r, scheme.verify(prot, rec, wm, kwrong, cfg)))
        rows.append(_row("wrong_kw", item, "key%d" % r, scheme.verify(prot, rec, wm, dict(keys, kw=kwrong["kw"]), cfg)))
    for r in range(N_CLAIMS):                                                # false ownership claims
        ce = C.with_overrides(cfg, {"secret.kw": "claimant-%d-W" % r, "secret.kf": "claimant-%d-F" % r})
        ke = scheme.make_keys(ce, item["name"])
        wm_e = X.materialise(items[others[(i + r) % len(others)]], cfg)[2]
        rec_e = scheme.protect(prot, roi, wm_e, ke, cfg)[1]
        rows.append(_row("false_claim", item, "claimant%d" % r, scheme.verify(prot, rec_e, wm_e, ke, cfg)))
    donors = [int(j) for j in rng.choice(others, N_DONORS, replace=False)]
    same_mod = [j for j in others if items[j]["modality"] == item["modality"] and j not in donors]
    if same_mod:                                                             # donors of the same modality: the closest forgeries
        donors += [int(j) for j in rng.choice(same_mod, min(N_DONORS_SAME, len(same_mod)), replace=False)]
    for j in donors:                                                         # region-level forgeries
        pj = X.protect_cached(items[j], cfg)[4]
        rows.append(_row("roi_substitution", item, items[j]["name"],
                         scheme.verify(tamper.roi_substitute(prot, roi, pj), rec, wm, keys, cfg)))
        rows.append(_row("roni_replacement", item, items[j]["name"],
                         scheme.verify(tamper.roni_replace(prot, roi, pj), rec, wm, keys, cfg)))
    rows.append(_row("roni_wipe", item, "-", scheme.verify(tamper.roni_wipe(prot, roi), rec, wm, keys, cfg)))
    rows.append(_row("unprotected", item, "-", scheme.verify(img, rec, wm, keys, cfg)))
    return rows


def _roc(pos, neg, name, d):
    thr, tpr, fpr, auc = metrics.roc_curve(pos, neg)
    if name:
        pd.DataFrame({"threshold": thr, "fpr": fpr, "tpr": tpr}).iloc[1:-1].to_csv(os.path.join(d, "roc_%s.csv" % name), index=False)
    return {"auc": float(auc), "eer": float(metrics.eer(pos, neg)[0]), "dprime": float(metrics.dprime(pos, neg)),
            "neg_max": float(np.max(neg)), "pos_min": float(np.min(pos)),
            "tpr_at_zero_fpr": float(np.mean(pos > np.max(neg)))}


def ownership_points(gen, neg, cfg):
    """Operating points of the ownership level (S_w >= tau_w), one row per threshold and set of
    trials: number of trials, number accepted and rate.  Genuine trials: all, attacked only and
    attacked per modality.  Non-genuine trials: the four classes of the ownership level together,
    per class and per modality of the record; impostor trials by the modality of the presented
    image (same modality as the record, per modality, or another modality)."""
    own_neg = neg[neg.cls.isin(OWNERSHIP_NEG)]
    imp = neg[neg.cls == "impostor"]
    same = imp.modality == imp.other.str.rsplit("_", n=1).str[0]
    att = gen[gen.attack != "none"]
    sets = [("genuine", "clean and attacked", gen), ("genuine", "attacked", att)]
    sets += [("genuine, attacked", m, g) for m, g in att.groupby("modality")]
    sets += [("non-genuine", "four ownership classes", own_neg)]
    sets += [("non-genuine", c, own_neg[own_neg.cls == c]) for c in OWNERSHIP_NEG]
    sets += [("non-genuine, record of modality", m, g) for m, g in own_neg.groupby("modality")]
    sets += [("impostor, same modality", m, g) for m, g in imp[same].groupby("modality")]
    sets += [("impostor", "another modality", imp[~same])]
    cur = round(float(cfg.decision.tau_w), 4)
    rows = []
    for t in sorted(set(OWN_POINTS) | {cur}):
        for kind, subset, g in sets:
            if len(g):
                hit = int((g.s_w >= t).sum())
                rows.append({"tau_w": t, "configured": t == cur, "kind": kind, "subset": subset, "trials": int(len(g)),
                             "accepted": hit, "rate": round(hit / float(len(g)), 6)})
    return pd.DataFrame(rows)


def analyse(neg, pos, cfg, d):
    """ROC analysis and selection of (alpha, tau, tau_w)."""
    neg = neg[neg.cls != "same_content"]
    gen = pos.copy()
    classes = [c for c in neg.cls.unique()]
    summary = {"n_positive": int(len(gen)), "n_negative": {c: int((neg.cls == c).sum()) for c in classes}}

    t = neg.groupby("cls")[["s_w", "s_f", "ber_zero", "consensus"]].agg(["mean", "std", "min", "max"])
    t.columns = ["%s_%s" % c for c in t.columns]
    g = gen.groupby("group")[["s_w", "s_f", "ber_zero", "consensus"]].agg(["mean", "std", "min", "max"])
    g.columns = ["%s_%s" % c for c in g.columns]
    g.index = ["genuine/" + i for i in g.index]
    pd.concat([g, t]).round(4).to_csv(os.path.join(d, "table_scores_by_class.csv"))
    # impostor pairs with the largest watermark score: candidates for images that show the same content
    top = neg[neg.cls == "impostor"].sort_values("s_w", ascending=False).head(25)
    top[["name", "other", "modality", "s_w", "ber_zero", "consensus"]].round(4).to_csv(
        os.path.join(d, "table_top_impostor_pairs.csv"), index=False)

    # ---- ownership level: S_w alone, negatives that do not show the registered ROI under the right keys
    own_neg = neg[neg.cls.isin(OWNERSHIP_NEG)]
    summary["ownership_roc"] = _roc(gen.s_w.values, own_neg.s_w.values, "ownership_Sw", d)
    lo, hi = float(own_neg.s_w.max()), float(gen.s_w.min())
    # separable case: midpoint between the largest negative and the smallest genuine score
    tau_w = round(0.5 * (lo + hi), 2) if hi > lo else round(float(metrics.eer(gen.s_w.values, own_neg.s_w.values)[1]), 2)
    summary["tau_w"] = {"largest_negative": lo, "smallest_genuine": hi, "genuine_p01": float(np.quantile(gen.s_w, 0.01)),
                        "selected": tau_w, "genuine_acceptance": float((gen.s_w >= tau_w).mean()),
                        "false_acceptance": float((own_neg.s_w >= tau_w).mean())}
    ownership_points(gen, neg, cfg).to_csv(os.path.join(d, "table_ownership_operating_points.csv"), index=False)

    # ---- dual-path level: S_final over the (alpha, tau) grid, all negative classes
    alphas = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    taus = np.round(np.arange(0.50, 1.0001, 0.01), 2)
    grid, per_alpha = [], []
    for a in alphas:
        sp = a * gen.s_w.values + (1 - a) * gen.s_f.values
        sn = a * neg.s_w.values + (1 - a) * neg.s_f.values
        r = _roc(sp, sn, "dual_alpha%.2f" % a if int(round(a * 100)) % 20 == 0 else "", d)
        nmax = float(sn.max())
        tau0 = float(np.ceil((nmax + MARGIN) * 100) / 100.0)                # smallest tau with zero false acceptance + margin
        row = {"alpha": a, "neg_max": nmax, "tau_zero_fa": tau0, "tpr_all": float((sp >= tau0).mean())}
        for grp in gen.group.unique():
            m = (gen.group == grp).values
            row["tpr_" + grp] = float((sp[m] >= tau0).mean())
        row.update(auc=r["auc"], eer=r["eer"], tpr_at_zero_fpr=r["tpr_at_zero_fpr"])
        per_alpha.append(row)
        for tau in taus:
            e = {"alpha": a, "tau": tau, "tpr_all": float((sp >= tau).mean())}
            for grp in gen.group.unique():
                e["tpr_" + grp] = float((sp[(gen.group == grp).values] >= tau).mean())
            for c in classes:
                e["fpr_" + c] = float((sn[(neg.cls == c).values] >= tau).mean())
            e["fpr_all"] = float((sn >= tau).mean())
            grid.append(e)
    pa = pd.DataFrame(per_alpha)
    pa.round(4).to_csv(os.path.join(d, "table_alpha.csv"), index=False)
    pd.DataFrame(grid).round(4).to_csv(os.path.join(d, "grid_alpha_tau.csv"), index=False)
    cand = pa[(pa.alpha > 0) & (pa.alpha < 1)]
    best = cand.sort_values(["tpr_all", "alpha"], ascending=[False, True]).iloc[0]
    summary["dual_path"] = {"criterion": "largest genuine acceptance at zero false acceptance over all negative classes "
                                          "(threshold = largest negative score + %.2f, rounded up)" % MARGIN,
                            "alpha": float(best.alpha), "tau": float(best.tau_zero_fa), "genuine_acceptance": float(best.tpr_all),
                            "per_alpha": pa.round(4).to_dict(orient="records")}
    # ---- configured operating point: two nested levels (scheme.decide)
    a0, t0 = float(cfg.decision.alpha), float(cfg.decision.tau)
    sp, own_p, acc_p = scheme.decide(gen.s_w.values, gen.s_f.values, cfg)
    sn, own_n, acc_n = scheme.decide(neg.s_w.values, neg.s_f.values, cfg)
    att, on = (gen.attack != "none").values, neg.cls.isin(OWNERSHIP_NEG).values
    summary["configured"] = {"alpha": a0, "tau": t0, "tau_w": float(cfg.decision.tau_w),
                             "levels": "ownership: S_w >= tau_w; dual-path: S_w >= tau_w and S_final >= tau",
                             "genuine_acceptance": float(acc_p.mean()), "genuine_acceptance_attacked": float(acc_p[att].mean()),
                             "false_acceptance": float(acc_n.mean()), "largest_negative": float(sn.max()),
                             "false_acceptance_by_class": {c: float(acc_n[(neg.cls == c).values].mean()) for c in classes},
                             "ownership_acceptance": float(own_p.mean()),
                             "ownership_acceptance_attacked": float(own_p[att].mean()),
                             "ownership_false_acceptance": float(own_n[on].mean()),
                             "ownership_false_accepted": int(own_n[on].sum()), "ownership_negatives": int(on.sum()),
                             # the fused score without the ownership condition, and the trials that the condition excludes
                             "fused_score_alone": {"genuine_acceptance": float((sp >= t0).mean()),
                                                   "false_acceptance": float((sn >= t0).mean()),
                                                   "genuine_below_tau_w": int(((sp >= t0) & ~own_p).sum()),
                                                   "non_genuine_below_tau_w": int(((sn >= t0) & ~own_n).sum())}}
    for sc in ("s_w", "s_f"):
        summary["single_path_%s" % sc] = _roc(gen[sc].values, neg[sc].values, "single_%s" % sc, d)
    with open(os.path.join(d, "decision_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    p = X.parser(__doc__)
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--positives", default="e2_robustness", help="experiment folder that holds the genuine trials")
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e3_decision" + ("_" + a.tag if a.tag else "")
    items = X.load_items(cfg, a.limit)
    X.begin(exp, cfg, a.fresh)
    missing, neg = X.run_tasks(exp, [(it["name"], (i, items, cfg)) for i, it in enumerate(items)], worker, a.procs, a.budget)
    if neg is None:
        return missing
    pos_file = os.path.join(X.RESULTS, a.positives, a.positives + ".csv")
    if not os.path.exists(pos_file):
        print("genuine trials not found (%s): run E2 first" % pos_file)
        return 1
    pos = pd.read_csv(pos_file)
    s = analyse(neg, pos, cfg, X.out_dir(exp))
    X.save_json(exp, "config.json", cfg)
    print(json.dumps({k: s[k] for k in ("n_negative", "ownership_roc", "tau_w", "configured")}, indent=1))
    print(pd.DataFrame(s["dual_path"]["per_alpha"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
