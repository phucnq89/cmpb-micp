"""E0c - content check of image pairs: is one image a copy of another?  (NumPy and OpenCV only)

E0 screens every modality with a difference hash (table_near_duplicates.csv).  The hash
describes the layout of an image.  Images that share their geometry, such as ultrasound
sectors or chest radiographs padded to a square, come close to each other although they show
different patients, and a copy that was cropped, resized or padded in another way is missed.
This step compares the content.  SIFT keypoints of the two images are detected after a local
contrast equalisation (smooth images such as skin lesions then give keypoints too), matched
one to one, and an affine map is fitted to the matches with RANSAC.  A pair is described by
the share of the keypoints, of the image that has fewer, that agree with the map.

    python -m experiments.e0_duplicates                      every pair inside every modality
    python -m experiments.e0_duplicates --modality Skin      one modality

Calibration on the trial import of 22/11/2026 (25 images of each of five modalities, 40 CT
slices): different images of one modality share at most 3.2 % of the keypoints (burnt-in text
of endoscopy frames, markers of radiographs).  Copies made by JPEG compression (quality 60),
noise (sigma 5), resizing, a crop of 20 %, anisotropic stretching, padding to another aspect
ratio or halving the resolution share at least 13 %.  --review (5 %) and --same (10 %) lie
between the two groups.  Limits: mirrored copies are not detected, and two different images of
one patient are not copies.  The check is about the image, not about the patient.

Outputs (results/e0_prepare/):
    table_pair_check.csv            pairs reported by the hash, pairs at or above --review and the --top
                                    strongest pairs of every modality, with the files they come from
    table_pair_check_summary.csv    one row per modality
    pair_check/<Modality>.jpg       these pairs side by side, matched keypoints joined by lines
                                    (the hash pairs: only the --closest ones of every modality)
Exit status 1 when a pair that is not listed in dataset.same_content reaches --same.
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from experiments.e0_prepare import DUP_BITS
from cmpb import config as C, dataset as D, imageio

REVIEW, SAME = 0.05, 0.10      # share of matched keypoints: look at the pair / the pair shows the same image
KEYPOINTS = 1500               # strongest SIFT keypoints kept per image
FEW = 50                       # below this number of keypoints the share is not meaningful
TILE, BAND, ROWS = 384, 44, 10


def features(gray):
    """(keypoint coordinates N x 2, SIFT descriptors N x 128) of a greyscale image."""
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.asarray(gray, np.uint8))
    kp, des = cv2.SIFT_create(nfeatures=KEYPOINTS, contrastThreshold=0.02).detectAndCompute(g, None)
    if des is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([k.pt for k in kp]), des


def match(fa, fb):
    """Coordinates (in a, in b) of the keypoint matches that agree with one affine map."""
    none = np.zeros((0, 2), np.float32)
    (pa, da), (pb, db) = fa, fb
    if len(da) < 8 or len(db) < 8:
        return none, none
    best = {}
    for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:           # ratio test
            m = pair[0]
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:    # one match per keypoint of b
                best[m.trainIdx] = m
    if len(best) < 6:
        return none, none
    src = pa[[m.queryIdx for m in best.values()]]
    dst = pb[[m.trainIdx for m in best.values()]]
    cv2.setRNGSeed(0)                                                               # RANSAC: same result in every run
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=2000, confidence=0.995)
    if A is None:
        return none, none
    s = np.linalg.svd(A[:, :2], compute_uv=False)
    if s.min() < 0.5 or s.max() > 2.0:                                              # a map that collapses the image
        return none, none
    keep = inl.ravel() > 0
    return src[keep], dst[keep]


def share(fa, fb):
    """(share of matched keypoints, matched points in a, matched points in b)."""
    a, b = match(fa, fb)
    return len(a) / max(min(len(fa[0]), len(fb[0])), 1), a, b


def verdict(sh, ka, kb, review=REVIEW, same=SAME):
    if sh >= same:
        return "same content"
    if sh >= review:
        return "review"
    return "few keypoints" if min(ka, kb) < FEW else "different"


def _rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img


def _ascii(text, n):
    text = "".join(c if 32 <= ord(c) < 127 else "?" for c in str(text))
    return text if len(text) <= n else text[:n // 2 - 1] + ".." + text[-(n // 2 - 1):]


def row_image(r, imgs, lines=80):
    """One sheet row: both images, the matched keypoints joined, two lines of text."""
    a, b = (cv2.resize(_rgb(imgs[r[k]]), (TILE, TILE), interpolation=cv2.INTER_AREA) for k in ("image_a", "image_b"))
    row = np.zeros((BAND + TILE, 2 * TILE, 3), np.uint8)
    row[BAND:, :TILE], row[BAND:, TILE:] = a, b
    f = TILE / float(imgs[r["image_a"]].shape[0])
    step = max(1, len(r["_pa"]) // lines)
    for (x1, y1), (x2, y2) in zip(r["_pa"][::step], r["_pb"][::step]):
        cv2.line(row, (int(x1 * f), BAND + int(y1 * f)), (TILE + int(x2 * f), BAND + int(y2 * f)), (255, 255, 0), 1, cv2.LINE_AA)
    head = "%s ~ %s   matched %d of %d keypoints = %.3f   hash %d   %s" % (
        r["image_a"], r["image_b"], r["matched"], min(r["keypoints_a"], r["keypoints_b"]), r["share"], r["hash_distance"],
        r["verdict"].upper() if r["verdict"] != "different" else "different")
    colour = {"same content": (255, 90, 90), "review": (255, 200, 0), "few keypoints": (255, 200, 0)}.get(r["verdict"], (255, 255, 255))
    cv2.putText(row, head, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    src = "%s  |  %s" % (_ascii(r["original_a"] or r["dataset_a"], 48), _ascii(r["original_b"] or r["dataset_b"], 48))
    cv2.putText(row, src, (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--modality", default="", help="one modality (default: all)")
    p.add_argument("--review", type=float, default=REVIEW, help="share of matched keypoints from which a pair must be looked at")
    p.add_argument("--same", type=float, default=SAME, help="share from which a pair counts as the same image")
    p.add_argument("--top", type=int, default=5, help="strongest pairs of every modality that are always reported")
    p.add_argument("--closest", type=int, default=3, help="pairs with the closest hashes shown on the sheet of every modality")
    a = p.parse_args()
    cfg = C.load_config(a.config)
    out = X.out_dir("e0_prepare")
    sheets = os.path.join(out, "pair_check")
    os.makedirs(sheets, exist_ok=True)
    manifest = {r["name"]: r for r in D.read_rows(D.manifest_path(X.DATA))}
    known = X.same_content(cfg)
    listing = [it for it in imageio.list_dataset(os.path.join(X.DATA, "host")) if not a.modality or it[1] == a.modality]
    if not listing:
        print("[e0_duplicates] no image%s" % (" of modality %s" % a.modality if a.modality else ""))
        return 1

    rows, summary = [], []
    for mod in sorted({it[1] for it in listing}):
        t0 = time.time()
        names = [n for n, m, _ in listing if m == mod]
        imgs = {n: imageio.read_image(f, int(cfg.image_size)) for n, m, f in listing if m == mod}
        gray = {n: imageio.luma_u8(imgs[n]) for n in names}
        feat = {n: features(gray[n]) for n in names}
        hashes = {n: D.dhash(gray[n], 16) for n in names}
        pairs = []
        for i, na in enumerate(names):
            for nb in names[i + 1:]:
                sh, pa, pb = share(feat[na], feat[nb])
                ka, kb = len(feat[na][0]), len(feat[nb][0])
                pairs.append({"modality": mod, "image_a": na, "image_b": nb, "hash_distance": D.hamming(hashes[na], hashes[nb]),
                              "keypoints_a": ka, "keypoints_b": kb, "matched": len(pa), "share": round(sh, 4),
                              "verdict": verdict(sh, ka, kb, a.review, a.same),
                              "listed_same_content": frozenset((na, nb)) in known, "_pa": pa, "_pb": pb})
        for r in pairs:
            for side in ("a", "b"):
                m = manifest.get(r["image_" + side], {})
                r["dataset_" + side], r["original_" + side] = m.get("dataset", ""), m.get("original_file", "")
        by_share = sorted(pairs, key=lambda r: (-r["share"], r["hash_distance"]))
        hashed = sorted((r for r in pairs if r["hash_distance"] <= DUP_BITS), key=lambda r: (r["hash_distance"], -r["share"]))
        flagged = [r for r in by_share if r["verdict"] != "different"]
        chosen, seen = [], set()
        for r in flagged + by_share[:a.top] + hashed:                      # table: every reported pair, strongest first
            if id(r) not in seen:
                seen.add(id(r))
                chosen.append(r)
        rows += chosen
        shown, seen = [], set()
        for r in flagged + by_share[:a.top] + hashed[:a.closest]:          # sheet: the hash pairs are limited to the closest
            if id(r) not in seen:
                seen.add(id(r))
                shown.append(r)
        for f in os.listdir(sheets):                                       # sheets of an earlier run of this modality
            if f == mod + ".jpg" or (f.startswith(mod + "_") and f.endswith(".jpg")):
                os.remove(os.path.join(sheets, f))
        for k in range(0, len(shown), ROWS):
            name = mod + (".jpg" if k == 0 else "_%d.jpg" % (k // ROWS + 1))
            imageio.write_image(os.path.join(sheets, name), np.vstack([row_image(r, imgs) for r in shown[k:k + ROWS]]))
        sh = np.array([r["share"] for r in pairs]) if pairs else np.zeros(1)
        summary.append({"modality": mod, "images": len(names), "pairs": len(pairs),
                        "keypoints_min": min(len(feat[n][0]) for n in names),
                        "share_max": float(sh.max()), "share_p99": float(np.percentile(sh, 99)),
                        "hash_pairs": len(hashed), "hash_pairs_share_max": max([r["share"] for r in hashed], default=0.0),
                        "review": sum(r["verdict"] == "review" for r in pairs),
                        "same_content": sum(r["verdict"] == "same content" for r in pairs),
                        "few_keypoints": sum(r["verdict"] == "few keypoints" for r in pairs)})
        print("[e0_duplicates] %-11s %3d images, %5d pairs, %.0f s" % (mod, len(names), len(pairs), time.time() - t0), flush=True)

    cols = ["modality", "image_a", "image_b", "hash_distance", "keypoints_a", "keypoints_b", "matched", "share", "verdict",
            "listed_same_content", "dataset_a", "original_a", "dataset_b", "original_b"]
    df = pd.DataFrame([{c: r[c] for c in cols} for r in rows], columns=cols)
    summ = pd.DataFrame(summary)
    if not a.modality:                                                     # a run on one modality keeps the full tables
        df.to_csv(os.path.join(out, "table_pair_check.csv"), index=False)
        summ.round(4).to_csv(os.path.join(out, "table_pair_check_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n" + summ.round(3).to_string(index=False))
    hp = df[df.hash_distance <= DUP_BITS]
    if len(hp):
        print("\n[e0_duplicates] %d pair(s) reported by the hash: the largest share of matched keypoints among them is %.3f"
              % (len(hp), hp.share.max()))
    look = df[df.verdict != "different"]
    if len(look):
        print("\n[e0_duplicates] %d pair(s) to look at (share of matched keypoints at or above %.2f, or too few keypoints):"
              % (len(look), a.review))
        print(look[["modality", "image_a", "image_b", "hash_distance", "matched", "share", "verdict", "original_a", "original_b"]]
              .to_string(index=False))
    else:
        print("\n[e0_duplicates] no pair reaches a share of %.2f: no copy found" % a.review)
    print("[e0_duplicates] sheets in %s" % sheets)
    new = df[(df.verdict == "same content") & ~df.listed_same_content]
    if len(new):
        print("[e0_duplicates] %d pair(s) show the same image: replace one image of every pair (e0_import --replace), "
              "or list the pair in dataset.same_content" % len(new))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
