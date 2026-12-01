"""E0 - data preparation and dataset audit.

1. (optional) import the 30 images of the first submission (--import-from) and the watermarks.
2. Generate the ROI mask of every host image that has none (data/masks/<name>.png) with the
   rule of its modality (roi.presets), enlarged by the safety margin roi.margin.  For the
   modalities listed in roi.annotation the mask of an image that came with an annotation of the
   source dataset is that annotation, enlarged by the margin given there.  Masks that already
   exist are kept; --force-masks regenerates only these automatic ones, so masks that were set
   by a model or by the expert review are never overwritten by accident.
3. Audit every image: ROI / RONI share, embedding slots, repetition factor of the payload,
   SIFT keypoints and anchors, eligibility (the RONI must carry the coded payload and the
   ROI must provide K anchors), agreement with a reference annotation when one is available
   (data/masks_ref/<name>.png), near-duplicate screening inside every modality.

Outputs (results/e0_prepare/):
    dataset_table.csv            one row per image
    table_dataset_summary.csv    one row per modality (for the Dataset section)
    table_roi_validation.csv     agreement with reference annotations, per modality
    table_near_duplicates.csv    image pairs with close difference hashes (their content is compared by e0_duplicates)
    roi_overview.jpg             ROI contours and anchors of the first images of every modality

Usage:  python -m experiments.e0_prepare                    masks + audit
        python -m experiments.e0_prepare --force-masks      regenerate the rule-based masks
        python -m experiments.e0_prepare --quarantine       move ineligible images to data/excluded/
"""
import os
import shutil

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import config as C, dataset as D, embed, features as ft, imageio, roi as R, ecc

MODS = ["CT", "MRI", "Xray", "Ultrasound", "Colonoscopy", "Skin"]
DUP_BITS = 30         # distance of the 256-bit difference hashes up to which two images are reported.  The hash is a
                      # first screen of the layout only (trial import of 22/11/2026): re-encoded and noisy copies stay
                      # below 20, different images that share their geometry (ultrasound sectors, padded radiographs)
                      # come as close as 21, and resized or cropped copies can exceed 40.  The content of the pairs
                      # is compared by experiments/e0_duplicates.py.  Reported pairs are not removed automatically.


def import_data(src, wm_src, size):
    for mod in MODS:
        d = os.path.join(src, mod)
        if not os.path.isdir(d):
            continue
        os.makedirs(os.path.join(X.DATA, "host", mod), exist_ok=True)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(imageio.IMG_EXT):
                img = imageio.read_image(os.path.join(d, f), size)
                imageio.write_image(os.path.join(X.DATA, "host", mod, os.path.splitext(f)[0] + ".png"), img)
    if wm_src:
        os.makedirs(os.path.join(X.DATA, "watermarks"), exist_ok=True)
        for f in sorted(os.listdir(wm_src)):
            g = cv2.imread(os.path.join(wm_src, f), cv2.IMREAD_GRAYSCALE)
            if f.endswith(".png") and g is not None and g.shape in ((32, 32), (64, 64)) and len(np.unique(g)) == 2:
                name = f if g.shape == (32, 32) else "wm64_" + f
                shutil.copyfile(os.path.join(wm_src, f), os.path.join(X.DATA, "watermarks", name))


def _margin(cfg, mod):
    m = (cfg.roi.get("margin", 0) or 0)
    return int(m.get(mod, 0) if isinstance(m, dict) else m)


def _annotation_margin(cfg, mod):
    """Margin (px) when the ROI of this modality is the annotation of the source dataset; None: the rule is used."""
    a = cfg.roi.get("annotation", None) or {}
    return int(a[mod]) if isinstance(a, dict) and mod in a else None


def mask_source(mod, cfg, annotated):
    """Origin and margin of the automatic mask of an image: (origin, px)."""
    px = _annotation_margin(cfg, mod)
    if annotated and px is not None:
        return "annotation:dataset", px
    return "rule:" + cfg.roi.presets.get(mod, "foreground"), _margin(cfg, mod)


def make_mask(img, mod, cfg, annotation=None):
    """Automatic ROI mask of one image: the annotation of the source dataset where roi.annotation asks for it,
    otherwise the rule of the modality; both enlarged by their safety margin.  Returns (mask, origin, px)."""
    origin, px = mask_source(mod, cfg, annotation is not None)
    if origin.startswith("annotation:"):
        m = annotation
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    else:
        m = R.segment_roi(img, origin.split(":", 1)[1], float(cfg.roi.central_fraction))
    if px > 0:
        m = R.perturb_mask(m, "dilate", px)
    return m, origin, px


def quarantine(name, mod, path, reason):
    """Move an ineligible image (and its mask) out of the dataset and log the reason."""
    dst = os.path.join(X.DATA, "excluded", mod)
    os.makedirs(dst, exist_ok=True)
    shutil.move(path, os.path.join(dst, os.path.basename(path)))
    for sub in ("masks", "masks_ref"):
        f = os.path.join(X.DATA, sub, name + ".png")
        if os.path.exists(f):
            shutil.move(f, os.path.join(dst, "%s_%s.png" % (name, sub)))
    D.upsert(os.path.join(X.DATA, "excluded", "log.csv"), {"name": name, "modality": mod, "reason": reason},
             ["name", "modality", "reason"])


def main():
    p = X.parser(__doc__)
    p.add_argument("--import-from", default=None)
    p.add_argument("--wm-from", default=None)
    p.add_argument("--force-masks", action="store_true", help="regenerate the rule-based masks")
    p.add_argument("--quarantine", action="store_true", help="move ineligible images to data/excluded/")
    p.add_argument("--overview", type=int, default=5, help="images per modality shown in roi_overview.jpg")
    a = p.parse_args()
    cfg = C.load_config(a.config)
    if a.import_from:
        import_data(a.import_from, a.wm_from, int(cfg.image_size))
    os.makedirs(os.path.join(X.DATA, "masks"), exist_ok=True)
    d = X.out_dir("e0_prepare")
    origins = D.mask_origins(X.DATA)
    manifest = {r["name"]: r for r in D.read_rows(D.manifest_path(X.DATA))}
    K = int(cfg.anchor.K)
    rows, tiles, hashes, stale = [], {}, {}, []
    listing = imageio.list_dataset(os.path.join(X.DATA, "host"))
    if X.SMOKE:                                    # one image per modality, as in every other experiment
        seen, keep = set(), []
        for it in listing:
            if it[1] not in seen:
                seen.add(it[1])
                keep.append(it)
        listing = keep
    for name, mod, path in listing:
        img = imageio.read_image(path, int(cfg.image_size))
        mpath = os.path.join(X.DATA, "masks", name + ".png")
        origin = origins.get(name, {}).get("method", "")
        apath = os.path.join(X.DATA, "masks_ref", name + ".png")           # annotation of the source dataset, if any
        kind = manifest.get(name, {}).get("reference_mask", "")
        ann = R.load_mask(apath) if kind not in ("", "model") and os.path.exists(apath) else None
        if ann is not None and not ann.any():
            ann = None
        automatic = origin == "" or origin.startswith("rule:") or origin.startswith("annotation:")
        if not os.path.exists(mpath) or (a.force_masks and automatic):
            m, origin, px = make_mask(img, mod, cfg, ann)
            R.save_mask(mpath, m)
            D.set_mask_origin(X.DATA, name, origin, "margin=%d" % px)
        elif origin == "":                                 # mask from before the origin log existed: is it the automatic mask?
            m, expected, px = make_mask(img, mod, cfg, ann)
            old = R.load_mask(mpath)
            same = old.shape == m.shape and np.array_equal(old, m)
            origin = expected if same else "rule:unknown"
            D.set_mask_origin(X.DATA, name, origin, "margin=%d" % px if same else "differs from the mask of the current rule")
        elif automatic:                                    # other rule, source or margin than the configuration asks for?
            expected, px = mask_source(mod, cfg, ann is not None)
            detail = origins.get(name, {}).get("detail", "")
            if origin != expected or (detail.startswith("margin=") and detail != "margin=%d" % px):
                stale.append(name)
        roi = R.load_mask(mpath)
        if roi.shape != img.shape[:2]:
            roi = cv2.resize(roi.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        slots = embed.roni_slots(roi, int(cfg.roi.guard), int(cfg.embed.block), cfg.embed.coef)
        gray = imageio.luma_u8(img)
        anchors = ft.select_anchors(gray, roi, cfg)
        payload = len(anchors) * ft.digest_bits_per_anchor(max(1, len(anchors)), cfg)
        n_coded = ecc.coded_length(max(7, payload), cfg.embed.ecc)
        pts = ft.detect_keypoints(gray, cfg, roi)[0]
        problems = []
        if len(anchors) < K:
            problems.append("only %d of %d anchors" % (len(anchors), K))
        if len(slots) < n_coded:
            problems.append("RONI holds %d slots, %d needed" % (len(slots), n_coded))
        row = {"name": name, "modality": mod, "channels": 1 if img.ndim == 2 else 3, "roi_method": origin,
               "roi_fraction": round(float(roi.mean()), 4), "roni_fraction": round(float(1 - roi.mean()), 4),
               "slots": len(slots), "payload_bits": payload, "coded_bits": n_coded,
               "repetition": round(len(slots) / n_coded, 2), "sift_keypoints_roi": len(pts), "anchors": len(anchors),
               "anchor_radius_mean": round(float(np.mean([x[2] for x in anchors])), 1) if len(anchors) else 0.0,
               "eligible": not problems, "problem": "; ".join(problems),
               "dataset": manifest.get(name, {}).get("dataset", "")}
        rpath = os.path.join(X.DATA, "masks_ref", name + ".png")
        if os.path.exists(rpath):
            ref = R.load_mask(rpath)
            if ref.shape != roi.shape:
                ref = cv2.resize(ref.astype(np.uint8), roi.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in D.mask_agreement(roi, ref).items()})
            row["reference"] = manifest.get(name, {}).get("reference_mask", "") or "yes"
        rows.append(row)
        hashes[name] = (mod, D.dhash(gray, 16))
        if len(tiles.get(mod, [])) < a.overview:
            vis = (img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)).copy()
            cnt, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, (255, 255, 0), 2)
            for x, y, r, th in anchors:
                cv2.circle(vis, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 1)
            tiles.setdefault(mod, []).append(cv2.resize(vis, (256, 256), interpolation=cv2.INTER_AREA))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, "dataset_table.csv"), index=False)
    stale += [r["name"] for r in rows if r["roi_method"] == "rule:unknown" and r["name"] not in stale]
    if stale:
        print("[e0_prepare] warning: %d mask(s) were not made with the rule of the configuration (%s%s): "
              "run again with --force-masks" % (len(stale), ", ".join(stale[:8]), ", ..." if len(stale) > 8 else ""))

    summ = df.groupby("modality").agg(images=("name", "count"), colour=("channels", lambda c: int((c == 3).sum())),
                                      roi_fraction=("roi_fraction", "mean"), roi_fraction_min=("roi_fraction", "min"),
                                      roi_fraction_max=("roi_fraction", "max"), slots=("slots", "mean"),
                                      repetition=("repetition", "mean"), repetition_min=("repetition", "min"),
                                      sift_keypoints_roi=("sift_keypoints_roi", "mean"), eligible=("eligible", "sum"))
    summ["roi_rule"] = df.groupby("modality")["roi_method"].agg(lambda s: ", ".join(sorted(set(s))))
    summ["sources"] = df.groupby("modality")["dataset"].agg(lambda s: "; ".join(sorted(set(x for x in s if x))))
    summ.loc["All"] = [len(df), int((df.channels == 3).sum()), df.roi_fraction.mean(), df.roi_fraction.min(), df.roi_fraction.max(),
                       df.slots.mean(), df.repetition.mean(), df.repetition.min(), df.sift_keypoints_roi.mean(),
                       int(df.eligible.sum()), "", ""]
    summ.round(3).to_csv(os.path.join(d, "table_dataset_summary.csv"))

    val = os.path.join(d, "table_roi_validation.csv")
    if "coverage" in df.columns and df.coverage.notna().any():
        v = df[df.coverage.notna()]
        t = v.groupby(["modality", "roi_method", "reference"]).agg(
            images=("name", "count"), coverage_mean=("coverage", "mean"), coverage_min=("coverage", "min"),
            fully_covered=("ref_pixels_outside_roi", lambda s: int((s == 0).sum())), dice=("dice", "mean"),
            ref_fraction=("ref_fraction", "mean"), roi_fraction=("roi_fraction", "mean")).reset_index()
        t.round(4).to_csv(val, index=False)
    elif os.path.exists(val):
        os.remove(val)

    names = list(hashes)
    dup = [{"modality": hashes[a_][0], "image_a": a_, "image_b": b_, "hash_distance": D.hamming(hashes[a_][1], hashes[b_][1])}
           for i, a_ in enumerate(names) for b_ in names[i + 1:]
           if hashes[a_][0] == hashes[b_][0] and D.hamming(hashes[a_][1], hashes[b_][1]) <= DUP_BITS]
    pd.DataFrame(dup, columns=["modality", "image_a", "image_b", "hash_distance"]).to_csv(
        os.path.join(d, "table_near_duplicates.csv"), index=False)

    if tiles:
        width = max(len(v) for v in tiles.values())
        sheet = np.vstack([np.hstack(v + [np.zeros_like(v[0])] * (width - len(v))) for v in tiles.values()])
        imageio.write_image(os.path.join(d, "roi_overview.jpg"), sheet)
    pd.set_option("display.width", 220)
    print(summ.drop(columns=["sources"]).round(2).to_string())
    if dup:
        print("\n[e0_prepare] %d image pair(s) have close difference hashes (table_near_duplicates.csv); "
              "compare their content with:  python -m experiments.e0_duplicates" % len(dup))
    bad = df[~df.eligible]
    if len(bad):
        print("\n[e0_prepare] %d image(s) cannot be protected with the current configuration:" % len(bad))
        print(bad[["name", "modality", "roi_fraction", "slots", "anchors", "problem"]].to_string(index=False))
        if a.quarantine:
            paths = {n: (m, f) for n, m, f in listing}
            for n in bad.name:
                quarantine(n, paths[n][0], paths[n][1], bad.set_index("name").problem[n])
            print("[e0_prepare] moved to data/excluded/ (see data/excluded/log.csv); run e0_prepare again")
        else:
            print("[e0_prepare] replace these images, or move them out with:  python -m experiments.e0_prepare --quarantine")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
