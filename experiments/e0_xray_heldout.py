"""E0c - held-out check of the anatomical ROI rule for chest radiographs (no new experiment).

The ROI of a chest radiograph is derived from an anatomical segmentation
(experiments/e0_xray_roi.py).  The rule was audited on chest radiographs of the source dataset
that are not part of the dataset of the study: tools/trial_import.sh imports them into a copy
of the project (the trial folder), applies the rule and runs E0 there, which compares every ROI
with the manual annotation of the lung fields shipped with the source.  The trial folder lies
outside results/ and is replaced by the next trial.  This script copies the outcome of the
audit into results/, so that its numbers have a source file there.

    python -m experiments.e0_xray_heldout --table <trial>/results/e0_prepare/dataset_table.csv \\
        --manifest <trial>/data/manifest.csv --expect 89

The trial folder starts as a copy of data/, so its table holds the images of the study next to
the imported films, under the same source dataset name.  A film is held out when its checksum
(column sha1 of the manifest of the trial) is not in data/manifest.csv of the study.  The
script stops when such a film has the original file name of an image of the study, when it is
listed in data/replaced/log.csv (films taken out while the dataset was built), or when the
number of held-out films differs from --expect.

Outputs (results/e0_xray_heldout/):
    table_xray_heldout.csv            one row per held-out film: ROI rule, ROI share, coverage of the manual
                                      annotation, annotated pixels outside the ROI, eligibility, capacity
    table_xray_heldout_summary.csv    number of films, coverage (mean, minimum), films covered completely
    sources.json                      files read, with their SHA-256
"""
import argparse
import hashlib
import json
import os

import pandas as pd

from experiments import common as X
from cmpb import dataset as D

EXP = "e0_xray_heldout"
KEEP = ("dataset", "roi_method", "reference", "roi_fraction", "coverage", "ref_pixels_outside_roi", "dice", "eligible", "slots",
        "repetition", "anchors")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path, what):
    full = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(full):
        raise SystemExit("[%s] %s not found: %s" % (EXP, what, path))
    return full


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, help="dataset_table.csv written by E0 in the trial folder")
    p.add_argument("--manifest", required=True, help="data/manifest.csv of the trial folder (checksums, original file names)")
    p.add_argument("--modality", default="Xray")
    p.add_argument("--expect", type=int, default=0, help="number of films of the audit; stop when the table holds another number")
    a = p.parse_args()
    table, man_file = _read(a.table, "table of the trial"), _read(a.manifest, "manifest of the trial")
    t = pd.read_csv(table)
    man = pd.read_csv(man_file, dtype=str).fillna("").set_index("name")
    x = t[t.modality == a.modality].copy()
    x["sha1"] = [man.sha1.get(n, "") for n in x.name]
    x["original_file"] = [man.original_file.get(n, "") for n in x.name]
    if (x.sha1 == "").any():
        raise SystemExit("[%s] no checksum in the manifest of the trial for: %s" % (EXP, ", ".join(x.name[x.sha1 == ""][:10])))
    study = pd.read_csv(D.manifest_path(X.DATA), dtype=str).fillna("")
    study = study[study.modality == a.modality]
    known = x.sha1.isin(set(study.sha1) - {""})
    held = x[~known].copy()
    if held.empty:
        raise SystemExit("[%s] %s holds no %s image outside the dataset of the study (%d image(s) of the study found): "
                         "the trial folder was probably replaced by another trial" % (EXP, a.table, a.modality, int(known.sum())))
    both = held[held.original_file.isin(set(study.original_file) - {""})]
    if len(both):
        raise SystemExit("[%s] not held out, same original file as an image of the study: %s" % (EXP, ", ".join(both.original_file)))
    log = os.path.join(X.DATA, "replaced", "log.csv")
    out_before = pd.read_csv(log, dtype=str).fillna("") if os.path.exists(log) else pd.DataFrame({"sha1": [], "original_file": []})
    gone = held[held.sha1.isin(set(out_before.sha1) - {""}) | held.original_file.isin(set(out_before.original_file) - {""})]
    if len(gone):
        raise SystemExit("[%s] not held out, taken out of the dataset earlier (data/replaced/log.csv): %s" % (EXP, ", ".join(gone.original_file)))
    if a.expect and len(held) != a.expect:
        raise SystemExit("[%s] %d held-out film(s) found, %d expected: nothing written" % (EXP, len(held), a.expect))
    out = pd.DataFrame({"trial_name": held.name.values, "original_file": held.original_file.values})
    for c in KEEP:
        if c in held.columns:
            out[c] = held[c].values
    out = out.sort_values("coverage", kind="stable").reset_index(drop=True)
    ref = out[out.coverage.notna()]
    if ref.empty:
        raise SystemExit("[%s] the held-out films have no reference annotation (column coverage is empty)" % EXP)
    summary = pd.DataFrame([{
        "modality": a.modality, "roi_method": ", ".join(sorted(set(out.roi_method.astype(str)))), "films": int(len(out)),
        "with_reference": int(len(ref)), "coverage_mean": round(float(ref.coverage.mean()), 4),
        "coverage_min": round(float(ref.coverage.min()), 4), "fully_covered": int((ref.ref_pixels_outside_roi == 0).sum()),
        "coverage_at_least_0.999": int((ref.coverage >= 0.999).sum()),
        "largest_number_of_reference_pixels_outside": int(ref.ref_pixels_outside_roi.max()),
        "eligible": int(out.eligible.astype(bool).sum()), "roi_fraction_mean": round(float(out.roi_fraction.mean()), 4),
        "roi_fraction_min": round(float(out.roi_fraction.min()), 4), "roi_fraction_max": round(float(out.roi_fraction.max()), 4),
        "slots_min": int(out.slots.min()), "repetition_min": round(float(out.repetition.min()), 2), "anchors_min": int(out.anchors.min())}])
    d = os.path.join(X.RESULTS, EXP)
    os.makedirs(d, exist_ok=True)
    out.to_csv(os.path.join(d, "table_xray_heldout.csv"), index=False)
    summary.to_csv(os.path.join(d, "table_xray_heldout_summary.csv"), index=False)
    src = {"table": {"file": a.table, "sha256": _sha(table)}, "manifest": {"file": a.manifest, "sha256": _sha(man_file)},
           "modality": a.modality, "held_out": "checksum (sha1) not in data/manifest.csv of the study",
           "images_of_the_study_in_the_trial_table": int(known.sum()), "images_of_the_study": int(len(study)),
           "source_datasets_of_the_held_out_films": sorted(set(held.dataset.astype(str))) if "dataset" in held.columns else []}
    with open(os.path.join(d, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(src, f, indent=2)
    pd.set_option("display.width", 220)
    print(summary.T.to_string(header=False))
    print(out.drop(columns=["dataset"], errors="ignore").head(6).to_string(index=False))
    print("[%s] %d held-out film(s), %d image(s) of the study in the trial table; tables in %s" % (EXP, len(out), int(known.sum()), d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
