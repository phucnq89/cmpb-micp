"""E3c - control of the anchor-clearance rule (no new experiment: two stored runs are compared).

anchor.clearance keeps the sampling disc of every anchor at a distance from the ROI boundary,
so that the anchors do not settle on the acquisition frame (sector outline of ultrasound,
overlay text of endoscopy, film border).  The rule was adopted after a trial on the frozen
dataset: a complete run without the rule and a run of E0 to E3 with anchor.clearance = 24 were
compared against three criteria that had been fixed before the trial.  This script rebuilds
that comparison from the two stored result folders, so that every number of the comparison
has a source file in results/.

    python -m experiments.e3_clearance_control --baseline results_run-20261123 --trial results_clear24_trial \\
        --baseline-package ~/results_run-20261123.tar.gz --trial-package ~/results_clear24_stage1.tar.gz

Both folders must hold e0_prepare/dataset_table.csv, e1_fidelity/e1_fidelity.csv,
e2_robustness/e2_robustness.csv and e3_decision/e3_decision.csv with the configuration stored
by E2.  The script stops when the two configurations differ in anything but anchor.clearance,
or when the two runs do not hold the same images and trials.

The comparison uses the decision levels as they were defined when the criteria were fixed:
ownership level S_w >= tau_w, reported at the values of --tau-w (the first one is the value
of criterion 3), and dual-path level S_final = alpha S_w + (1 - alpha) S_f >= tau with the
alpha and tau stored in the configuration of the runs.  The number of genuine trials for which
the nested definition (S_w >= tau_w in addition) gives another dual-path decision is reported.

Outputs (results/e3_clearance_control/):
    table_clearance_control.csv    one row per quantity: number of trials, value without and with the rule
    table_clearance_criteria.csv   the three criteria fixed before the trial, with their outcome
    sources.json                   both result folders: commit, anchor.clearance, SHA-256 of the files read,
                                   name and SHA-256 of the result packages when they are given
"""
import argparse
import hashlib
import json
import os

import pandas as pd

from experiments import common as X

EXP = "e3_clearance_control"
FILES = (("e0_prepare", "dataset_table.csv"), ("e1_fidelity", "e1_fidelity.csv"), ("e2_robustness", "e2_robustness.csv"),
         ("e3_decision", "e3_decision.csv"))
OWNERSHIP_NEG = ("impostor", "wrong_key", "wrong_kw", "roi_substitution")
# Criteria fixed before the trial
MIN_REDUCTION = 10.0         # criterion 2: the ownership false acceptance at REF_TAU_W falls at least this many times
MAX_GENUINE_LOSS = 0.01      # criterion 3: largest admissible loss of genuine acceptance at either level
REF_TAU_W = 0.90             # threshold of criterion 2


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def load(folder, package):
    """Tables, configuration and provenance of one result folder."""
    run = {"folder": folder, "files": {}}
    folder = os.path.abspath(os.path.expanduser(folder))
    for sub, name in FILES:
        path = os.path.join(folder, sub, name)
        if not os.path.exists(path):
            raise SystemExit("[%s] %s not found" % (EXP, path))
        run[sub] = pd.read_csv(path)
        run["files"]["%s/%s" % (sub, name)] = _sha(path)
    with open(os.path.join(folder, "e2_robustness", "config.json"), encoding="utf-8") as f:
        run["cfg"] = _flat(json.load(f))
    g = os.path.join(folder, "git_commit.txt")
    lines = open(g).read().split() if os.path.exists(g) else []
    run["commit"], run["describe"] = (lines + ["", ""])[:2]
    run["clearance"] = float(run["cfg"].get("anchor.clearance", 0) or 0)
    if package:
        package = os.path.abspath(os.path.expanduser(package))
        if not os.path.exists(package):
            raise SystemExit("[%s] result package %s not found (leave the option out to compare without it)" % (EXP, package))
        run["package"] = {"name": os.path.basename(package), "sha256": _sha(package)}
    return run


def measure(run, tau_ws):
    """All compared quantities of one run: list of (section, quantity, kind, trials, value).
    kind: count (integer), rate (share of the trials), score or value (floating point)."""
    e0, e1, e2, e3 = run["e0_prepare"], run["e1_fidelity"], run["e2_robustness"], run["e3_decision"]
    alpha, tau = float(run["cfg"]["decision.alpha"]), float(run["cfg"]["decision.tau"])
    att = e2[e2.attack != "none"]
    sf = alpha * att.s_w + (1 - alpha) * att.s_f
    sn = alpha * e3.s_w + (1 - alpha) * e3.s_f
    own = e3[e3.cls.isin(OWNERSHIP_NEG)]
    imp = e3[e3.cls == "impostor"]
    same = imp.modality == imp.other.str.rsplit("_", n=1).str[0]
    rows = [("dataset", "images", "count", len(e0), len(e0)),
            ("dataset", "eligible images", "count", len(e0), int(e0.eligible.sum())),
            ("dataset", "anchors per image, minimum", "count", len(e0), int(e0.anchors.min())),
            ("dataset", "anchor radius (px), mean", "value", len(e0), float(e0.anchor_radius_mean.mean())),
            ("fidelity", "changed ROI pixels, all images", "count", len(e1), int(e1.roi_changed_pixels.sum())),
            ("fidelity", "largest change of a pixel (grey levels)", "count", len(e1), int(e1.max_abs_diff.max())),
            ("fidelity", "PSNR (dB), mean", "value", len(e1), float(e1.psnr_global.mean())),
            ("fidelity", "SSIM, mean", "score", len(e1), float(e1.ssim.mean())),
            ("genuine, attacked", "S_w, mean", "score", len(att), float(att.s_w.mean())),
            ("genuine, attacked", "S_w, first percentile", "score", len(att), float(att.s_w.quantile(0.01))),
            ("genuine, attacked", "S_w, minimum", "score", len(att), float(att.s_w.min())),
            ("genuine, attacked", "S_f, mean", "score", len(att), float(att.s_f.mean()))]
    for t in tau_ws:
        rows.append(("genuine, attacked", "ownership acceptance, tau_w = %.2f" % t, "rate", len(att), float((att.s_w >= t).mean())))
    rows.append(("genuine, attacked", "dual-path acceptance (alpha = %.1f, tau = %.2f)" % (alpha, tau), "rate", len(att),
                 float((sf >= tau).mean())))
    rows.append(("genuine, attacked", "dual-path decisions changed by the nested definition at tau_w = %.2f" % REF_TAU_W, "count",
                 len(att), int(((sf >= tau) & (att.s_w < REF_TAU_W)).sum())))
    rows.append(("ownership level, non-genuine", "largest S_w", "score", len(own), float(own.s_w.max())))
    for t in tau_ws:
        rows.append(("ownership level, non-genuine", "accepted, tau_w = %.2f" % t, "count", len(own), int((own.s_w >= t).sum())))
        rows.append(("ownership level, non-genuine", "false acceptance rate, tau_w = %.2f" % t, "rate", len(own),
                     float((own.s_w >= t).mean())))
    sec = "impostor of the same modality, tau_w = %.2f" % REF_TAU_W
    for m, g in imp[same].groupby("modality"):
        rows.append((sec, "%s, accepted" % m, "count", len(g), int((g.s_w >= REF_TAU_W).sum())))
        rows.append((sec, "%s, rate" % m, "rate", len(g), float((g.s_w >= REF_TAU_W).mean())))
    g = imp[~same]
    rows.append(("impostor of another modality, tau_w = %.2f" % REF_TAU_W, "accepted", "count", len(g), int((g.s_w >= REF_TAU_W).sum())))
    rows.append(("dual-path level, non-genuine", "accepted, all classes", "count", len(e3), int((sn >= tau).sum())))
    rows.append(("dual-path level, non-genuine", "largest S_final, all classes", "score", len(e3), float(sn.max())))
    for c in ("roi_substitution", "roni_replacement"):
        m = (e3.cls == c).values
        rows.append(("dual-path level, non-genuine", "largest S_final, %s" % c, "score", int(m.sum()), float(sn[m].max())))
    return rows


def _num(kind, v):
    return int(v) if kind == "count" else round(float(v), 6)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True, help="result folder of the run without the rule")
    p.add_argument("--trial", required=True, help="result folder of the run with the rule (E0 to E3)")
    p.add_argument("--baseline-package", default="", help="result package of the baseline run (recorded with its SHA-256)")
    p.add_argument("--trial-package", default="", help="result package of the trial (recorded with its SHA-256)")
    p.add_argument("--tau-w", type=float, nargs="*", default=[0.78, 0.90, 0.95],
                   help="ownership thresholds of the comparison; the first one is the value of criterion 3")
    a = p.parse_args()
    base, trial = load(a.baseline, a.baseline_package), load(a.trial, a.trial_package)
    diff = sorted(k for k in set(base["cfg"]) | set(trial["cfg"])
                  if k != "anchor.clearance" and base["cfg"].get(k) != trial["cfg"].get(k))
    if diff:
        raise SystemExit("[%s] the two runs differ in more than anchor.clearance: %s" % (EXP, ", ".join(diff)))
    if base["clearance"] == trial["clearance"]:
        raise SystemExit("[%s] both runs use anchor.clearance = %g" % (EXP, base["clearance"]))
    for sub, key in (("e1_fidelity", ["name"]), ("e2_robustness", ["name", "attack"]), ("e3_decision", ["cls", "name", "other"])):
        if not base[sub][key].reset_index(drop=True).equals(trial[sub][key].reset_index(drop=True)):
            raise SystemExit("[%s] %s: the two runs do not hold the same trials in the same order" % (EXP, sub))
    rb, rt = measure(base, a.tau_w), measure(trial, a.tau_w)
    assert [r[:4] for r in rb] == [r[:4] for r in rt], "the two runs do not have the same numbers of trials"
    v = {(b[0], b[1]): (b[4], c[4]) for b, c in zip(rb, rt)}
    d = os.path.join(X.RESULTS, EXP)
    os.makedirs(d, exist_ok=True)
    t = pd.DataFrame([{"section": b[0], "quantity": b[1], "kind": b[2], "trials": b[3],
                       "without_rule": str(_num(b[2], b[4])), "with_rule": str(_num(b[2], c[4]))} for b, c in zip(rb, rt)])
    t.to_csv(os.path.join(d, "table_clearance_control.csv"), index=False)

    alpha, tau = float(base["cfg"]["decision.alpha"]), float(base["cfg"]["decision.tau"])
    own0 = ("genuine, attacked", "ownership acceptance, tau_w = %.2f" % a.tau_w[0])
    dual = ("genuine, attacked", "dual-path acceptance (alpha = %.1f, tau = %.2f)" % (alpha, tau))
    img, elig, roi_px = v[("dataset", "images")], v[("dataset", "eligible images")], v[("fidelity", "changed ROI pixels, all images")]
    fa = v[("ownership level, non-genuine", "false acceptance rate, tau_w = %.2f" % REF_TAU_W)]
    ratio = fa[0] / fa[1] if fa[1] > 0 else float("inf")
    loss_own, loss_dual = v[own0][0] - v[own0][1], v[dual][0] - v[dual][1]
    fa_dual = v[("dual-path level, non-genuine", "accepted, all classes")]
    crit = pd.DataFrame([
        {"criterion": 1, "statement": "All images remain eligible and no ROI pixel is changed",
         "without_rule": "%d of %d eligible; %d ROI pixels changed" % (elig[0], img[0], roi_px[0]),
         "with_rule": "%d of %d eligible; %d ROI pixels changed" % (elig[1], img[1], roi_px[1]),
         "measured": "%d of %d; %d" % (elig[1], img[1], roi_px[1]), "required": "all eligible; 0 pixels",
         "met": bool(elig[1] == img[1] and roi_px[1] == 0)},
        {"criterion": 2, "statement": "False acceptance at the ownership level (threshold %.2f) falls at least %g-fold" % (REF_TAU_W, MIN_REDUCTION),
         "without_rule": "%.3f%%" % (100 * fa[0]), "with_rule": "%.3f%%" % (100 * fa[1]),
         "measured": "%.1f-fold" % ratio, "required": "at least %g-fold" % MIN_REDUCTION, "met": bool(ratio >= MIN_REDUCTION)},
        {"criterion": 3, "statement": "Genuine acceptance at the ownership level (threshold %.2f) and at the dual-path level is not lower "
                                      "by more than %.2f, and the dual-path level accepts no non-genuine trial" % (a.tau_w[0], MAX_GENUINE_LOSS),
         "without_rule": "%.4f; %.4f; %d accepted" % (v[own0][0], v[dual][0], fa_dual[0]),
         "with_rule": "%.4f; %.4f; %d accepted" % (v[own0][1], v[dual][1], fa_dual[1]),
         "measured": "loss %.4f; %.4f; %d accepted" % (loss_own, loss_dual, fa_dual[1]),
         "required": "loss at most %.2f; 0 accepted" % MAX_GENUINE_LOSS,
         "met": bool(loss_own <= MAX_GENUINE_LOSS and loss_dual <= MAX_GENUINE_LOSS and fa_dual[1] == 0)}])
    crit.to_csv(os.path.join(d, "table_clearance_criteria.csv"), index=False)
    n = {(r[0], r[1]): r[3] for r in rb}
    src = {"compared": "anchor.clearance = %g (without the rule) against anchor.clearance = %g" % (base["clearance"], trial["clearance"]),
           "decision": {"alpha": alpha, "tau": tau, "tau_w": list(a.tau_w), "criterion_2_tau_w": REF_TAU_W,
                        "levels": "ownership: S_w >= tau_w; dual-path: S_final >= tau (definition in force when the criteria were fixed)"},
           "trials": {"images": int(img[1]), "genuine_attacked": int(n[("genuine, attacked", "S_w, mean")]),
                      "ownership_non_genuine": int(n[("ownership level, non-genuine", "largest S_w")]),
                      "non_genuine_all_classes": int(n[("dual-path level, non-genuine", "accepted, all classes")])}}
    for key, run in (("without_rule", base), ("with_rule", trial)):
        src[key] = {k: run[k] for k in ("folder", "commit", "describe", "clearance", "files")}
        if "package" in run:
            src[key]["package"] = run["package"]
    with open(os.path.join(d, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(src, f, indent=2)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)
    print(t.to_string(index=False))
    print(crit[["criterion", "without_rule", "with_rule", "measured", "required", "met"]].to_string(index=False))
    print("[%s] tables in %s" % (EXP, d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
