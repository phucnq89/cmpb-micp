"""E0a - import additional host images into the dataset and keep track of their provenance.

Every imported image is converted to a square PNG of image_size x image_size (centred square
crop, then resampling), stored as data/host/<Modality>/<Modality>_<index>.png and registered
in data/manifest.csv with its source dataset, original file name, licence and checksum.  With
--crop pad the frame is not cropped: it is padded to a square with background pixels (zeros), which
keeps the whole field of view of images that are not square (ultrasound sectors, radiographs).  When
the source dataset ships an annotation of the diagnostic region (lesion, polyp, organ), the
annotation is converted with the same geometry and stored as data/masks_ref/<name>.png; E0
then reports how well the ROI mask covers it.

    python -m experiments.e0_import --init
        register the images that are already in data/host (first submission)

    python -m experiments.e0_import --modality Skin --source /data/cmpb/isic/images --n 45 \\
        --dataset "ISIC 2018 Task 1" --url https://challenge.isic-archive.com/data/ --licence "CC0" \\
        --citation-key codella2019skin --masks /data/cmpb/isic/masks --mask-pattern "{stem}_segmentation.png" \\
        --reference "expert annotation"

    python -m experiments.e0_import --modality Skin --source /data/cmpb/isic/images --replace Skin_3 \\
        --dataset "ISIC 2018 Task 1" --url ... --licence ... --reason "same lesion as Skin_2"
        replace one image (the old files are moved to data/replaced/, the manifest row of the old
        image and the reason go to data/replaced/log.csv)

    python -m experiments.e0_import --list
        composition of the dataset

Selection: files are listed in natural order; --select random (default) draws --n of them with
--seed, --select first takes the first --n.  --group-regex keeps at most one image per group
(for example per patient or per examination), so that near-identical views do not enter the
dataset.  Files that are already in the manifest (same checksum) are skipped, and so are files
that were replaced earlier (data/replaced/log.csv): an image that was taken out never comes back.
"""
import argparse
import fnmatch
import hashlib
import os
import re
import shutil
import time

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import config as C, dataset as D, imageio

# Sources named in Section 4.1.1 of the first submission.  For ultrasound that section named the catalogue
# https://ultrasound-open-access.nidusai.ca; the five images were matched on 26/11/2026 to files of the dataset
# listed below (tools/set_ultrasound_source.py holds the file of every image, the licence and the citation key).
FIRST_SUBMISSION = {
    "CT": ("LITFL medical library", "https://litfl.com/library/"),
    "Xray": ("LITFL medical library", "https://litfl.com/library/"),
    "MRI": ("Mendeley Data mk56jw9rns (version 1)", "https://data.mendeley.com/datasets/mk56jw9rns/1"),
    "Ultrasound": ("Annotated heterogeneous ultrasound database",
                   "https://springernature.figshare.com/articles/dataset/An_annotated_heterogeneous_ultrasound_database/26889334"),
    "Colonoscopy": ("Kvasir", "https://datasets.simula.no/kvasir/"),
    "Skin": ("ISIC Archive", "https://www.isic-archive.com/"),
}


REPLACED_FIELDS = ["name", "modality", "dataset", "original_file", "sha1", "replaced_on", "reason"]


def _replaced_log():
    return os.path.join(X.DATA, "replaced", "log.csv")


def _sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def _files(src, pattern, recursive):
    out = []
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        for f in files:
            if not f.startswith(".") and f.lower().endswith(imageio.IMG_EXT) and fnmatch.fnmatch(f, pattern):
                out.append(os.path.join(root, f))
        if not recursive:
            break
    return sorted(out, key=lambda p: imageio._natural(os.path.relpath(p, src)))


def _next_index(mod):
    """Next free index of a modality.  An index is never used twice: an image that was moved to
    data/excluded/ keeps its name in the manifest and in data/excluded/log.csv, so a new image
    must not take the name of an excluded one."""
    names = []
    for sub in ("host", "excluded"):
        d = os.path.join(X.DATA, sub, mod)
        names += os.listdir(d) if os.path.isdir(d) else []
    names += [r.get("name", "") for r in D.read_rows(D.manifest_path(X.DATA))]
    names += [r.get("name", "") for r in D.read_rows(os.path.join(X.DATA, "excluded", "log.csv"))]
    idx = [int(m.group(1)) for f in names
           for m in [re.match(r"^%s_(\d+)(?:\.[A-Za-z]+)?$" % re.escape(mod), f)] if m]
    return max(idx, default=0) + 1


def _pad_square(img):
    """Smallest centred square that contains the image; the added pixels are background (zeros)."""
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s) + img.shape[2:], img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def _convert(img, size, crop, nearest=False):
    if crop == "center":
        img = imageio.center_square(img)
    elif crop == "pad":
        img = _pad_square(img)
    return imageio.resize_square(img, size, nearest)


TRANSFORM = {"center": "center crop", "none": "none crop", "pad": "square padding"}


def _retire(path, tag):
    """Take a file out of the dataset: it is moved to data/replaced/ (kept for the record)."""
    if os.path.exists(path):
        dst = os.path.join(X.DATA, "replaced")
        os.makedirs(dst, exist_ok=True)
        shutil.move(path, os.path.join(dst, "%s_%s_%s" % (time.strftime("%Y%m%d-%H%M%S"), tag, os.path.basename(path))))


def init_manifest(cfg):
    """Register the images that are already in data/host and not yet in the manifest."""
    known = {r["name"] for r in D.read_rows(D.manifest_path(X.DATA))}
    n = 0
    for name, mod, path in imageio.list_dataset(os.path.join(X.DATA, "host")):
        if name in known:
            continue
        ds, url = FIRST_SUBMISSION.get(mod, ("", ""))
        D.upsert(D.manifest_path(X.DATA), {"name": name, "modality": mod, "dataset": ds, "original_file": "", "url": url,
                                           "licence": "", "citation_key": "", "reference_mask": "",
                                           "transform": "first submission (512 x 512)", "sha1": _sha1(path),
                                           "added": "first submission"}, D.MANIFEST_FIELDS)
        n += 1
    print("[e0_import] %d image(s) registered; fill in the columns licence and citation_key of data/manifest.csv" % n)


def show():
    rows = D.read_rows(D.manifest_path(X.DATA))
    on_disk = imageio.list_dataset(os.path.join(X.DATA, "host"))
    if not rows:
        print("data/manifest.csv is empty; run  python -m experiments.e0_import --init")
    else:
        df = pd.DataFrame(rows)
        t = df.groupby(["modality", "dataset"]).agg(images=("name", "count"),
                                                    with_reference=("reference_mask", lambda s: int((s != "").sum()))).reset_index()
        print(t.to_string(index=False))
    missing = sorted({n for n, _, _ in on_disk} - {r["name"] for r in rows})
    gone = sorted({r["name"] for r in rows} - {n for n, _, _ in on_disk})
    print("\nimages on disk: %d; in the manifest: %d" % (len(on_disk), len(rows)))
    if missing:
        print("not in the manifest: %s" % ", ".join(missing[:20]))
    if gone:
        print("in the manifest but not on disk: %s" % ", ".join(gone[:20]))
    out = D.read_rows(_replaced_log())
    if out:
        print("replaced (data/replaced/log.csv): %s" % ", ".join("%s [%s]" % (r["name"], r["original_file"] or r["dataset"]) for r in out[:20]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--init", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--modality")
    p.add_argument("--source", help="folder with the images of the source dataset")
    p.add_argument("--pattern", default="*", help="file name pattern, e.g. '*.jpg'")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--n", type=int, default=0, help="number of images to import (0 = all candidates)")
    p.add_argument("--select", choices=("random", "first"), default="random")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--group-regex", default="", help="regular expression with one group; at most one image per group value")
    p.add_argument("--min-size", type=int, default=256, help="skip images whose shorter side is smaller than this")
    p.add_argument("--crop", choices=("center", "none", "pad"), default="center",
                   help="center: centred square crop before resampling; pad: pad the frame to a square with background "
                        "pixels (nothing is cut, nothing is stretched); none: resample the full frame (stretches it)")
    p.add_argument("--masks", default="", help="folder with reference annotations of the diagnostic region")
    p.add_argument("--mask-pattern", default="{stem}.png", help="annotation file of an image, e.g. '{stem}_segmentation.png'")
    p.add_argument("--reference", default="expert annotation", help="kind of reference: 'expert annotation', 'model', ...")
    p.add_argument("--dataset", default="", help="name of the source dataset")
    p.add_argument("--url", default="")
    p.add_argument("--licence", default="")
    p.add_argument("--citation-key", default="", help="BibTeX key of the dataset paper")
    p.add_argument("--replace", default="", help="name of an existing image to be replaced, e.g. Skin_3")
    p.add_argument("--reason", default="", help="with --replace: why the image is taken out (kept in data/replaced/log.csv)")
    p.add_argument("--dry-run", action="store_true", help="show what would be imported")
    a = p.parse_args()
    cfg = C.load_config(a.config)
    size = int(cfg.image_size)
    if a.init:
        return init_manifest(cfg)
    if a.list:
        return show()
    if not (a.modality and a.source and a.dataset):
        p.error("--modality, --source and --dataset are required")
    if not os.path.isdir(a.source):
        p.error("source folder not found: %s" % a.source)
    manifest = D.read_rows(D.manifest_path(X.DATA))
    known = {r["sha1"] for r in manifest} | {r["sha1"] for r in D.read_rows(_replaced_log())}     # replaced files stay out
    cand, groups, skipped = [], set(), {"known": 0, "small": 0, "group": 0, "unreadable": 0}
    files = _files(a.source, a.pattern, a.recursive)
    if a.select == "random":
        files = [files[i] for i in np.random.default_rng(a.seed).permutation(len(files))]
    want = 1 if a.replace else (a.n or len(files))
    for f in files:
        if len(cand) >= want:
            break
        if a.group_regex:
            m = re.search(a.group_regex, os.path.basename(f))
            g = m.group(1) if m else os.path.basename(f)
            if g in groups:
                skipped["group"] += 1
                continue
        sha = _sha1(f)
        if sha in known:
            skipped["known"] += 1
            continue
        raw = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if raw is None:
            skipped["unreadable"] += 1
            continue
        if min(raw.shape[:2]) < a.min_size:
            skipped["small"] += 1
            continue
        if a.group_regex:
            groups.add(g)
        known.add(sha)
        cand.append((f, sha))
    print("[e0_import] %d candidate file(s) in %s; selected %d (skipped: %s)" % (len(files), a.source, len(cand), skipped))
    if len(cand) < want and (a.n or a.replace):
        print("[e0_import] warning: only %d of %d requested images are available" % (len(cand), want))
    if a.dry_run or not cand:
        for f, _ in cand[:20]:
            print("   ", os.path.relpath(f, a.source))
        return 0
    idx = _next_index(a.modality)
    os.makedirs(os.path.join(X.DATA, "host", a.modality), exist_ok=True)
    n_ref, cut = 0, []
    for f, sha in cand:
        if a.replace:
            name = a.replace
            old = [q for n, m, q in imageio.list_dataset(os.path.join(X.DATA, "host")) if n == name]
            if not old:
                raise SystemExit("image %s not found in data/host" % name)
            was = next((r for r in manifest if r["name"] == name), {})
            D.write_rows(_replaced_log(), D.read_rows(_replaced_log()) + [{
                "name": name, "modality": a.modality, "dataset": was.get("dataset", ""), "original_file": was.get("original_file", ""),
                "sha1": was.get("sha1", ""), "replaced_on": time.strftime("%Y-%m-%d"), "reason": a.reason}], REPLACED_FIELDS)
            _retire(old[0], "image")
            _retire(os.path.join(X.DATA, "masks", name + ".png"), "mask")
            _retire(os.path.join(X.DATA, "masks_ref", name + ".png"), "ref")
            D.write_rows(D.origin_path(X.DATA), [r for r in D.read_rows(D.origin_path(X.DATA)) if r["name"] != name], D.ORIGIN_FIELDS)
        else:
            name, idx = "%s_%d" % (a.modality, idx), idx + 1
        img = _convert(imageio.load_raw(f), size, a.crop)
        imageio.write_image(os.path.join(X.DATA, "host", a.modality, name + ".png"), img)
        ref = ""
        if a.masks:
            stem = os.path.splitext(os.path.basename(f))[0]
            mf = os.path.join(a.masks, a.mask_pattern.format(stem=stem))
            g = cv2.imread(mf, cv2.IMREAD_GRAYSCALE) if os.path.exists(mf) else None
            if g is not None:
                if a.crop == "center" and (g > 127).any():       # share of the annotation that the crop removes
                    cut.append((1.0 - float((imageio.center_square(g) > 127).sum()) / float((g > 127).sum()), name))
                g = _convert((g > 127).astype(np.uint8) * 255, size, a.crop, nearest=True)
                os.makedirs(os.path.join(X.DATA, "masks_ref"), exist_ok=True)
                cv2.imwrite(os.path.join(X.DATA, "masks_ref", name + ".png"), g)
                ref, n_ref = a.reference, n_ref + 1
        D.upsert(D.manifest_path(X.DATA), {"name": name, "modality": a.modality, "dataset": a.dataset,
                                           "original_file": os.path.relpath(f, a.source), "url": a.url, "licence": a.licence,
                                           "citation_key": a.citation_key, "reference_mask": ref,
                                           "transform": "%s, %d x %d" % (TRANSFORM[a.crop], size, size), "sha1": sha,
                                           "added": time.strftime("%Y-%m-%d")}, D.MANIFEST_FIELDS)
    print("[e0_import] imported %d image(s) into data/host/%s (%d with a reference annotation)" % (len(cand), a.modality, n_ref))
    lost = [c for c in cut if c[0] > 0.005]
    if lost:
        print("[e0_import] warning: the centred crop removes part of the reference annotation in %d of %d image(s), "
              "up to %.1f %% (%s); --crop pad keeps the whole frame" % (len(lost), len(cut), 100 * max(lost)[0], max(lost)[1]))
    if a.replace:
        print("[e0_import] %s was replaced.  Remove pairs that contain it from dataset.same_content in configs/default.yaml." % a.replace)
    print("[e0_import] next:  python -m experiments.e0_prepare   (masks and dataset audit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
