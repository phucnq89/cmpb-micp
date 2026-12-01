"""E7 - sensitivity to malicious ROI modifications.

Step A  benign set: every protected image under the full attack suite.  The tamper score
        (largest cluster of marked tiles) is recorded on a grid of test parameters; the grid
        point is selected from the benign data only, as the most sensitive setting (smallest
        cluster size, then smallest absolute threshold) whose image-level false-alarm rate
        on content-preserving attacks does not exceed 2 %.  The rate is also cross-validated
        (thresholds chosen on one half of the images, evaluated on the other half).
Step B  tampered set: five manipulations of the ROI (lesion removal, lesion insertion,
        copy-move, local resize, splice) at four sizes, without further processing and
        followed by JPEG compression or rotation.  Reported: detection rate, localisation
        accuracy (tile precision / recall / F1) and the scores of both robust paths on the
        same samples (the robust paths are expected not to react).
Step C  content-removing attacks (clipping) are reported separately: they destroy part of the
        ROI and are expected to raise the alarm.

Outputs (results/e7_integrity/):
    e7_integrity.csv, table_calibration.csv, table_false_alarms.csv, table_detection.csv,
    table_robust_paths_on_tampered.csv, roc_tamper_score.csv, integrity_summary.json

Usage:  python -m experiments.e7_integrity
"""
import itertools
import json

import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import attacks, config as C, integrity as integ, scheme, tamper

SIZES = (16, 24, 32, 48)
POST = ("none", "jpeg_70", "rot_+5")
K_GRID, T_GRID = (4.0, 6.0, 8.0, 10.0), (6.0, 8.0, 10.0, 12.0, 16.0)
GRID = list(itertools.product(K_GRID, T_GRID))
MC_GRID = (2, 3, 4, 6)
FA_TARGET = 0.02


def _scores(out, rec, gt, cfg):
    """Tamper score on the parameter grid, and tile-level localisation counts when gt is given."""
    res = integ.residuals(out["_aligned"], out["_valid"], rec.integrity)
    t = int(rec.integrity["tile"])
    shape = rec.integrity["inside"].shape
    row = {}
    g = None
    if gt is not None:
        ny, nx = shape
        g = gt[:ny * t, :nx * t].reshape(ny, t, nx, t).mean(axis=(1, 3)) >= 0.25
        row["gt_tiles"] = int(g.sum())
    for q, (k, ta) in enumerate(GRID):
        if res is None:
            row["L%d" % q] = 0
            continue
        keep, largest, _ = integ.decide(res, shape, k, ta, float(cfg.integrity.sigma_floor), 1)
        row["L%d" % q] = largest
        if g is not None:
            row["TP%d" % q] = int((keep & g).sum())
            row["FP%d" % q] = int((keep & ~g).sum())
    if res is not None:
        row.update(s0=res["s0"], c=res["c"], b=res["b"], gain=res["gain"])
    return row


def worker(payload):
    i, items, cfg = payload
    item = items[i]
    img, roi, wm = X.materialise(item, cfg)
    keys = X.keys_for(item, cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    suite = {a["name"]: a for a in attacks.build_suite()}
    base = {"name": item["name"], "modality": item["modality"], "fold": i % 2}
    rows = []

    def add(x, kind, op, size, post, gt=None):
        out = scheme.verify(x, rec, wm, keys, cfg)
        row = dict(base, kind=kind, op=op, size=size, post=post, s_w=out["s_w"], s_f=out["s_f"], ber_zero=out["ber_zero"],
                   ber_roni=out["ber_roni"], consensus=out["consensus"])
        row.update(_scores(out, rec, gt, cfg))
        rows.append(row)

    add(prot, "benign", "none", 0, "none")
    for a in X.eval_suite():
        kind = "content_removing" if a["name"].startswith("clip") else "benign"
        add(a["fn"](prot, attacks.attack_rng(cfg.seed, item["name"], a["name"])), kind, a["name"], 0, "none")
    donor = X.materialise(items[(i + 7) % len(items)], cfg)[0]
    for op, fn in tamper.ROI_TAMPERS.items():
        for size in SIZES:
            rng = np.random.default_rng([int(cfg.seed), 707, i, size, len(op)])
            tam, gt = fn(prot, roi, rng, size, donor) if op == "splice" else fn(prot, roi, rng, size)
            changed = np.abs(tam.astype(int) - prot.astype(int)).reshape(tam.shape[0], tam.shape[1], -1).max(axis=2) > 0
            for post in POST:
                x = tam if post == "none" else suite[post]["fn"](tam, attacks.attack_rng(cfg.seed, item["name"], post + op))
                add(x, "tamper", op, size, post, gt & changed)
    return rows


def _select(ben):
    """Most sensitive grid point with a false-alarm rate <= FA_TARGET on the given benign rows."""
    best = None
    for q, (k, ta) in enumerate(GRID):
        for mc in MC_GRID:
            fa = float((ben["L%d" % q] >= mc).mean())
            if fa <= FA_TARGET:
                key = (mc, ta, k)                            # most sensitive first: small clusters, low thresholds
                if best is None or key < best[0]:
                    best = (key, q, mc, fa)
    return best


def analyse(df, cfg, d):
    ben, tam, rem = df[df.kind == "benign"], df[df.kind == "tamper"], df[df.kind == "content_removing"]
    cal = []
    for q, (k, ta) in enumerate(GRID):
        for mc in MC_GRID:
            det = tam["L%d" % q] >= mc
            cal.append({"k_sigma": k, "t_abs": ta, "min_cluster": mc, "false_alarm": float((ben["L%d" % q] >= mc).mean()),
                        "detection": float(det.mean()), "detection_unprocessed": float(det[tam.post == "none"].mean())})
    pd.DataFrame(cal).round(4).to_csv(d + "/table_calibration.csv", index=False)
    sel = _select(ben)
    (mc, ta, k), q, mc, fa = sel
    roc = pd.DataFrame([{"min_cluster": m, "false_alarm": float((ben["L%d" % q] >= m).mean()),
                         "detection": float((tam["L%d" % q] >= m).mean()),
                         "detection_unprocessed": float((tam[tam.post == "none"]["L%d" % q] >= m).mean())}
                        for m in list(range(1, 21)) + [25, 30, 40, 60, 100]])
    roc.round(5).to_csv(d + "/roc_tamper_score.csv", index=False)
    fx, dy = np.r_[1.0, roc.false_alarm.values, 0.0], np.r_[1.0, roc.detection.values, 0.0]
    auc = float(np.sum((fx[:-1] - fx[1:]) * (dy[:-1] + dy[1:]) / 2.0))                 # area under the ROC curve
    cv = []
    for fold in (0, 1):                                      # two-fold cross-validation of the false-alarm rate
        s2 = _select(ben[ben.fold == fold])
        other = ben[ben.fold != fold]
        cv.append(float((other["L%d" % s2[1]] >= s2[2]).mean()))
    alarm = lambda x: x["L%d" % q] >= mc
    fa_t = ben.assign(alarm=alarm(ben)).groupby("op").alarm.mean()
    lab = {a["name"]: (a["group"], a["label"]) for a in attacks.build_suite()}
    lab["none"] = ("none", "No attack")
    fam = ben.assign(alarm=alarm(ben), group=ben.op.map(lambda n: lab[n][0]), label=ben.op.map(lambda n: lab[n][1]))
    fam.groupby(["group", "label"], sort=False).alarm.agg(["mean", "size"]).rename(
        columns={"mean": "false_alarm", "size": "n"}).round(4).to_csv(d + "/table_false_alarms.csv")
    t = tam.assign(alarm=alarm(tam), tp=tam["TP%d" % q], fp=tam["FP%d" % q])
    t["recall"] = t.tp / t.gt_tiles.clip(lower=1)
    t["precision"] = (t.tp / (t.tp + t.fp).clip(lower=1)).where((t.tp + t.fp) > 0, np.nan)
    t["f1"] = 2 * t.tp / (2 * t.tp + t.fp + (t.gt_tiles - t.tp)).clip(lower=1)
    det = t.groupby(["post", "op", "size"]).agg(detection=("alarm", "mean"), recall=("recall", "mean"),
                                                 precision=("precision", "mean"), f1=("f1", "mean"), n=("alarm", "size")).reset_index()
    det.round(4).to_csv(d + "/table_detection.csv", index=False)
    rp = tam[tam.post == "none"].groupby(["op", "size"]).agg(s_w_min=("s_w", "min"), s_w_mean=("s_w", "mean"),
                                                              s_f_min=("s_f", "min"), s_f_mean=("s_f", "mean"),
                                                              ber_zero_max=("ber_zero", "max")).reset_index()
    _, own, acc = scheme.decide(tam.s_w, tam.s_f, cfg)                     # both decision levels on the tampered images
    rp.round(4).to_csv(d + "/table_robust_paths_on_tampered.csv", index=False)
    summary = {"selected": {"k_sigma": k, "t_abs": ta, "min_cluster": mc, "tile": int(cfg.integrity.tile)},
               "false_alarm_target": FA_TARGET, "auc_tamper_score": auc,
               "configured": {"k_sigma": float(cfg.integrity.k_sigma), "t_abs": float(cfg.integrity.t_abs),
                              "min_cluster": int(cfg.integrity.min_cluster)},
               "false_alarm_content_preserving": fa, "false_alarm_cross_validated": float(np.mean(cv)),
               "alarm_rate_content_removing": float(alarm(rem).mean()) if len(rem) else None,
               "detection_overall": float(t.alarm.mean()),
               "detection_by_post": t.groupby("post").alarm.mean().round(4).to_dict(),
               "detection_by_size": t.groupby("size").alarm.mean().round(4).to_dict(),
               "detection_by_op": t.groupby("op").alarm.mean().round(4).to_dict(),
               "localisation_f1_detected": float(t[t.alarm].f1.mean()),
               "robust_paths_on_unprocessed_tampered": {"s_w_min": float(tam[tam.post == "none"].s_w.min()),
                                                        "ber_zero_max": float(tam[tam.post == "none"].ber_zero.max()),
                                                        "s_f_min": float(tam[tam.post == "none"].s_f.min()),
                                                        "ownership_acceptance": float(own[tam.post == "none"].mean()),
                                                        "dual_path_acceptance": float(acc[tam.post == "none"].mean())},
               "false_alarm_by_attack": fa_t[fa_t > 0].round(4).to_dict()}
    with open(d + "/integrity_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary, det


def main():
    p = X.parser(__doc__)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--tag", default="")
    a = p.parse_args()
    cfg = C.load_config(a.config, X.overrides(a.set))
    exp = "e7_integrity" + ("_" + a.tag if a.tag else "")
    X.begin(exp, cfg, a.fresh)
    items = X.load_items(cfg, a.limit)
    missing, df = X.run_tasks(exp, [(it["name"], (i, items, cfg)) for i, it in enumerate(items)], worker, a.procs, a.budget)
    if df is not None:
        s, det = analyse(df, cfg, X.out_dir(exp))
        X.save_json(exp, "config.json", cfg)
        print(json.dumps(s, indent=1))
        print(det[det.post == "none"].pivot(index="op", columns="size", values="detection").round(2).to_string())
    return missing


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
