"""E0c - material for the clinical review of the ROI masks, and application of the decisions.

The ROI masks are generated automatically (rules per modality, optional anatomical model for
chest radiographs).  Before the experiments are run, every mask is shown to a clinical
reviewer, who confirms that all diagnostically relevant content lies inside the contour or
asks for a correction.  The decisions are applied to the masks and logged, so that the
manuscript can report how many masks were accepted, enlarged, redrawn or excluded.

    python -m experiments.e0_review
        writes results/e0_prepare/review/: one overlay per image, contact sheets per modality,
        review_form.csv and HOW_TO_REVIEW.txt

    python -m experiments.e0_review --apply results/e0_prepare/review/review_form.csv --reviewer "R1"
        applies the filled form.  decision column:
            accept              mask confirmed
            enlarge             mask dilated by the number of pixels given in enlarge_px
            redraw              mask replaced by results/e0_prepare/review/redrawn/<name>.png
                                (white = ROI, any size; drawn by the reviewer)
            exclude             image removed from the dataset (moved to data/excluded/)
        Rows with an empty decision are left pending.

    python -m experiments.e0_review --summary
        table_roi_review.csv: decisions per modality (for the Dataset section)

Masks set by the review are never overwritten by e0_prepare --force-masks or by e0_xray_roi.
After applying a form run  python -m experiments.e0_prepare  again.
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from experiments.e0_prepare import quarantine
from cmpb import config as C, dataset as D, imageio, roi as R

HOWTO = """ROI MASK REVIEW / DUYET MAT NA ROI

Each file <Modality>/<name>.jpg shows the original image (left) and the same image with the
automatic ROI contour in yellow (right).  The region outside the contour (RONI, tinted blue)
is the only region that the protection method modifies, by a few grey levels.

Question for the reviewer:
  Does the yellow contour enclose ALL content that is relevant for diagnosis?

Fill in review_form.csv (one row per image):
  decision   accept    all diagnostically relevant content is inside the contour
             enlarge   the contour is too tight; give the enlargement in pixels in enlarge_px
                       (image size 512 x 512; 10 px is about 2 % of the image width)
             redraw    the contour is wrong; save a corrected mask (white = ROI) as
                       redrawn/<name>.png
             exclude   the image is not suitable (for example no region outside the diagnostic content)
  comment    free text (optional)

Moi tep <Modality>/<name>.jpg gom anh goc (trai) va anh co duong bien ROI mau vang (phai).
Vung ngoai duong bien (RONI, phu mau xanh nhat) la vung duy nhat bi phuong phap bao ve thay
doi, o muc vai muc xam.  Cau hoi: duong bien vang da bao tron TOAN BO noi dung co y nghia
chan doan chua?  Dien cot decision: accept / enlarge (kem enlarge_px) / redraw / exclude.
"""


def overlay(img, roi):
    rgb = (img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)).copy()
    out = rgb.copy()
    out[~roi] = (0.72 * out[~roi] + 0.28 * np.array([60, 120, 255])).astype(np.uint8)
    cnt, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnt, -1, (255, 255, 0), 2)
    return rgb, out


def make(cfg):
    d = os.path.join(X.out_dir("e0_prepare"), "review")
    os.makedirs(os.path.join(d, "redrawn"), exist_ok=True)
    origins = D.mask_origins(X.DATA)
    table = os.path.join(X.out_dir("e0_prepare"), "dataset_table.csv")
    audit = pd.read_csv(table).set_index("name") if os.path.exists(table) else pd.DataFrame()
    rows, sheets = [], {}
    for name, mod, path in imageio.list_dataset(os.path.join(X.DATA, "host")):
        mpath = os.path.join(X.DATA, "masks", name + ".png")
        if not os.path.exists(mpath):
            raise SystemExit("mask of %s is missing: run  python -m experiments.e0_prepare  first" % name)
        img = imageio.read_image(path, int(cfg.image_size))
        roi = R.load_mask(mpath)
        rgb, ov = overlay(img, roi)
        gap = np.full((rgb.shape[0], 12, 3), 255, np.uint8)
        os.makedirs(os.path.join(d, mod), exist_ok=True)
        imageio.write_image(os.path.join(d, mod, name + ".jpg"), np.hstack([rgb, gap, ov]))
        tile = cv2.resize(ov, (256, 256), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (255, 22), (0, 0, 0), -1)
        cv2.putText(tile, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        sheets.setdefault(mod, []).append(tile)
        o = origins.get(name, {})
        rows.append({"name": name, "modality": mod, "roi_method": o.get("method", ""), "roi_fraction": round(float(roi.mean()), 3),
                     "reference_coverage": audit.coverage.get(name, "") if "coverage" in audit else "",
                     "previous_decision": o.get("decision", ""), "decision": "", "enlarge_px": "", "comment": ""})
    for mod, tiles in sheets.items():
        for k in range(0, len(tiles), 24):
            part = tiles[k:k + 24]
            part += [np.zeros_like(part[0])] * ((-len(part)) % 6)
            grid = np.vstack([np.hstack(part[r:r + 6]) for r in range(0, len(part), 6)])
            imageio.write_image(os.path.join(d, "contact_%s_%02d.jpg" % (mod, k // 24 + 1)), grid)
    form = os.path.join(d, "review_form.csv")
    if os.path.exists(form):
        os.replace(form, os.path.join(d, "review_form_previous.csv"))
    pd.DataFrame(rows).to_csv(form, index=False)
    with open(os.path.join(d, "HOW_TO_REVIEW.txt"), "w", encoding="utf-8") as f:
        f.write(HOWTO)
    print("[e0_review] %d image(s): overlays, contact sheets and review_form.csv written to %s" % (len(rows), d))


def apply(cfg, form, reviewer):
    df = pd.read_csv(form, dtype=str).fillna("")
    d = os.path.dirname(os.path.abspath(form))
    paths = {n: (m, f) for n, m, f in imageio.list_dataset(os.path.join(X.DATA, "host"))}
    origins = D.mask_origins(X.DATA)
    done, problems = {}, []
    for _, r in df.iterrows():
        name, dec = r["name"], r["decision"].strip().lower()
        if not dec:
            continue
        if name not in paths:
            problems.append("%s: not in the dataset" % name)
            continue
        mpath = os.path.join(X.DATA, "masks", name + ".png")
        base = origins.get(name, {}).get("method", "") or "rule"
        base = base.split("(")[-1].rstrip(")") if base.startswith("expert:") else base
        if dec == "accept":
            D.set_mask_origin(X.DATA, name, origins.get(name, {}).get("method", base), origins.get(name, {}).get("detail", ""),
                              reviewer, "accepted")
        elif dec == "enlarge":
            try:
                px = int(float(r["enlarge_px"]))
                assert 1 <= px <= 128
            except Exception:
                problems.append("%s: enlarge needs enlarge_px between 1 and 128" % name)
                continue
            R.save_mask(mpath, R.perturb_mask(R.load_mask(mpath), "dilate", px))
            D.set_mask_origin(X.DATA, name, "expert:enlarged(%s)" % base, "enlarged by %d px" % px, reviewer, "enlarged")
        elif dec == "redraw":
            src = os.path.join(d, "redrawn", name + ".png")
            g = cv2.imread(src, cv2.IMREAD_GRAYSCALE) if os.path.exists(src) else None
            if g is None:
                problems.append("%s: redrawn/%s.png not found" % (name, name))
                continue
            size = int(cfg.image_size)
            R.save_mask(mpath, cv2.resize((g > 127).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0)
            D.set_mask_origin(X.DATA, name, "expert:redrawn(%s)" % base, "", reviewer, "redrawn")
        elif dec == "exclude":
            quarantine(name, paths[name][0], paths[name][1], "excluded in the clinical review: %s" % r.get("comment", ""))
            D.set_mask_origin(X.DATA, name, origins.get(name, {}).get("method", base), "", reviewer, "excluded")
        else:
            problems.append("%s: unknown decision '%s'" % (name, dec))
            continue
        done[dec] = done.get(dec, 0) + 1
    print("[e0_review] applied: %s; pending: %d" % (done or "nothing", int((df.decision.str.strip() == "").sum())))
    for q in problems:
        print("[e0_review] problem  " + q)
    print("[e0_review] next:  python -m experiments.e0_prepare")
    return 1 if problems else 0


def summary():
    o = pd.DataFrame(D.read_rows(D.origin_path(X.DATA)))
    names = {n: m for n, m, _ in imageio.list_dataset(os.path.join(X.DATA, "host"))}
    ex = pd.DataFrame(D.read_rows(os.path.join(X.DATA, "excluded", "log.csv")))
    if o.empty:
        print("no mask origin log yet: run  python -m experiments.e0_prepare")
        return 1
    # An image that left the dataset without a review decision (moved to data/excluded/ by
    # e0_prepare --quarantine) is not part of the review; images excluded by a reviewer stay.
    o = o[o.name.isin(set(names)) | (o.decision == "excluded")].copy()
    o["modality"] = o.name.map(names)
    if not ex.empty:
        o.loc[o.modality.isna(), "modality"] = o.name.map(dict(zip(ex.name, ex.modality)))
    o["decision"] = o.decision.replace("", "pending")
    t = o.groupby(["modality", "decision"]).size().unstack(fill_value=0)
    for c in ("accepted", "enlarged", "redrawn", "excluded", "pending"):
        if c not in t:
            t[c] = 0
    t = t[["accepted", "enlarged", "redrawn", "excluded", "pending"]]
    t.loc["All"] = t.sum()
    t["reviewers"] = ""
    for mod in t.index:
        sel = o if mod == "All" else o[o.modality == mod]
        t.loc[mod, "reviewers"] = ", ".join(sorted(set(x for x in sel.reviewer if x)))
    t.to_csv(os.path.join(X.out_dir("e0_prepare"), "table_roi_review.csv"))
    print(t.to_string())
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--apply", default="", help="filled review_form.csv")
    p.add_argument("--reviewer", default="", help="identifier of the reviewer (initials or code)")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    cfg = C.load_config(a.config)
    if a.summary:
        return summary()
    if a.apply:
        if not a.reviewer:
            p.error("--reviewer is required with --apply")
        return apply(cfg, a.apply, a.reviewer)
    return make(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
