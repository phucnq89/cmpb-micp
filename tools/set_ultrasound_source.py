#!/usr/bin/env python3
"""Record the source of the five ultrasound images of the first submission.

The first submission named the catalogue "Ultrasound open access" as the source of its five
ultrasound images.  On 26 November 2026 the five files were matched, image by image, to files of
the record "Filtered Data" of the annotated heterogeneous ultrasound database (Yang et al.,
Scientific Data 12, 148, 2025; data at https://doi.org/10.6084/m9.figshare.26889334.v1): each of
them is the sector of one of those files, cut out and resized to 512 x 512.  This tool writes that
source into data/manifest.csv and carries the name into the three audit tables of
results/e0_prepare that print it:

    data/manifest.csv            columns dataset, original_file, url, licence, citation_key of the five rows
    dataset_table.csv            column dataset of the five rows
    table_dataset_summary.csv    column sources of the row Ultrasound
    table_pair_check.csv         columns dataset_a, original_a, dataset_b, original_b of the pairs of the five images

No image, mask or number is read or changed, and no experiment has to be run again: the column
dataset of the manifest is copied into audit tables only.  Before it writes, the tool checks that
every other cell of the four files stays as it was.  The files it replaces are kept in
_to_delete/source_t1e/.  A second run finds nothing to change.

    python tools/set_ultrasound_source.py            # show what would change
    python tools/set_ultrasound_source.py --apply    # write
"""
import argparse
import csv
import hashlib
import io
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cmpb import dataset as D      # noqa: E402

DATASET = "Annotated heterogeneous ultrasound database"
URL = "https://springernature.figshare.com/articles/dataset/An_annotated_heterogeneous_ultrasound_database/26889334"
LICENCE = "CC BY 4.0"
CITATION_KEY = "Yang2025"
BEFORE = "Ultrasound open access (NIDUS AI)"
# name: (file of the record "Filtered Data", SHA-1 of data/host/Ultrasound/<name>.png as registered in the manifest)
SOURCE = {
    "Ultrasound_1": ("Filtered Data/Photos_22_Vascular/[2].jpg", "204d4290f5afd4d362011a87d84eddbf46e78ede"),
    "Ultrasound_2": ("Filtered Data/Photos_22_Vascular/[3].jpg", "fa40ace4c8c9f552bf7ecc6038a69e7ed9b14883"),
    "Ultrasound_3": ("Filtered Data/Photos_12_Vascular/[4].jpg", "22f789d6849bd8b83d88c63a665192e1e26693be"),
    "Ultrasound_4": ("Filtered Data/Photos_12_Vascular/[3].jpg", "2430ccabe88ab560d0e6ed91a0fa2457d8d9f913"),
    "Ultrasound_5": ("Filtered Data/Photos_287_Anomalies/[3].jpg", "b2b1f1e79322e7628b4a3415db0f490ef114e413"),
}
SOURCE_COLUMNS = ["dataset", "original_file", "url", "licence", "citation_key"]


class Stop(Exception):
    """A file is not in the state this tool was written for: nothing is written."""


def md5(data):
    return hashlib.md5(data).hexdigest()


def parse(data, terminator):
    """Rows of a CSV file, after the check that writing them back gives the same bytes."""
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    if dump(rows, terminator) != data:
        raise Stop("the file is not in the form its writer gives; it is left as it is")
    return rows


def dump(rows, terminator):
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator=terminator).writerows(rows)
    return out.getvalue().encode("utf-8")


def changed_cells(old, new, pairs=False):
    """(row key, column, before, after) of every cell that differs; both tables have the same shape.
    The key of a row is its first cell, and the two image names in the table of pairs."""
    if len(old) != len(new) or any(len(a) != len(b) for a, b in zip(old, new)) or old[0] != new[0]:
        raise Stop("the table changed its shape")
    return [("%s, %s" % (a[1], a[2]) if pairs else a[0], old[0][j], x, y)
            for a, b in zip(old[1:], new[1:]) for j, (x, y) in enumerate(zip(a, b)) if x != y]


def new_manifest(rows):
    head = rows[0]
    col = {c: head.index(c) for c in ["name", "sha1", "added"] + SOURCE_COLUMNS}
    out, found = [list(r) for r in rows], set()
    for r in out[1:]:
        name = r[col["name"]]
        if name not in SOURCE:
            continue
        found.add(name)
        original, sha1 = SOURCE[name]
        if r[col["sha1"]] != sha1 or r[col["added"]] != "first submission":
            raise Stop("%s of the manifest is not the image of the first submission this tool knows" % name)
        if r[col["dataset"]] not in (BEFORE, DATASET):
            raise Stop("%s has the source %r, which this tool does not expect" % (name, r[col["dataset"]]))
        for c, v in zip(SOURCE_COLUMNS, [DATASET, original, URL, LICENCE, CITATION_KEY]):
            r[col[c]] = v
    if found != set(SOURCE):
        raise Stop("rows missing in the manifest: %s" % ", ".join(sorted(set(SOURCE) - found)))
    return out


def new_dataset_table(rows, manifest):
    head = rows[0]
    n, d = head.index("name"), head.index("dataset")
    out = [list(r) for r in rows]
    for r in out[1:]:
        if r[n] in manifest:
            r[d] = manifest[r[n]]["dataset"]
    return out


def new_summary(rows, table):
    """Column sources as experiments/e0_prepare.py writes it: the sorted source names of a modality, joined by '; '."""
    th = table[0]
    by_mod = {}
    for r in table[1:]:
        if r[th.index("dataset")]:
            by_mod.setdefault(r[th.index("modality")], set()).add(r[th.index("dataset")])
    head = rows[0]
    m, s = head.index("modality"), head.index("sources")
    out = [list(r) for r in rows]
    for r in out[1:]:
        if r[m] in by_mod:
            r[s] = "; ".join(sorted(by_mod[r[m]]))
    return out


def new_pair_check(rows, manifest):
    head = rows[0]
    out = [list(r) for r in rows]
    for r in out[1:]:
        for side in ("a", "b"):
            m = manifest.get(r[head.index("image_" + side)])
            if m is not None:
                r[head.index("dataset_" + side)], r[head.index("original_" + side)] = m["dataset"], m["original_file"]
    return out


def plan(data_dir, results_dir):
    """[(path, bytes before, bytes after, changed cells)] of the four files, after every check."""
    e0 = os.path.join(results_dir, "e0_prepare")
    paths = [D.manifest_path(data_dir)] + [os.path.join(e0, f) for f in ("dataset_table.csv", "table_dataset_summary.csv",
                                                                         "table_pair_check.csv")]
    raw = []
    for p in paths:
        if not os.path.exists(p):
            raise Stop("missing: %s" % p)
        with open(p, "rb") as f:
            raw.append(f.read())
    try:
        old = [parse(raw[0], "\r\n")] + [parse(b, "\n") for b in raw[1:]]
    except Stop as e:
        raise Stop("%s (%s)" % (e, ", ".join(os.path.relpath(p, ROOT) for p in paths)))
    man = new_manifest(old[0])
    manifest = {r[man[0].index("name")]: dict(zip(man[0], r)) for r in man[1:]}
    table = new_dataset_table(old[1], manifest)
    new = [man, table, new_summary(old[2], table), new_pair_check(old[3], manifest)]
    out = []
    for p, b, o, n, term in zip(paths, raw, old, new, ["\r\n", "\n", "\n", "\n"]):
        base = os.path.basename(p)
        cells = changed_cells(o, n, pairs=base == "table_pair_check.csv")
        for key, column, x, y in cells:                       # only the source of the five images may change
            if base == "table_dataset_summary.csv":
                ok = key == "Ultrasound" and column == "sources"
            elif base == "table_pair_check.csv":
                ok = column in ("dataset_a", "original_a", "dataset_b", "original_b") and any(s in key.split(", ") for s in SOURCE)
            else:
                ok = key in SOURCE and column in (SOURCE_COLUMNS if base == "manifest.csv" else ["dataset"])
            if not ok:
                raise Stop("%s: the cell %s of the row %s would change (%r -> %r); nothing was written" % (base, column, key, x, y))
        out.append((p, b, dump(n, term), cells))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true", help="write the four files (default: show what would change)")
    p.add_argument("--data", default=os.path.join(ROOT, "data"))
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--keep", default=os.path.join(ROOT, "_to_delete", "source_t1e"), help="folder for the replaced files")
    a = p.parse_args()
    try:
        steps = plan(a.data, a.results)
    except Stop as e:
        print("STOPPED: %s" % e)
        return 1
    total = 0
    for path, before, after, cells in steps:
        rel = os.path.relpath(path, ROOT)
        total += len(cells)
        print("%s: %d cell(s) %s, md5 %s -> %s" % (rel, len(cells), "changed" if a.apply else "to change", md5(before), md5(after)))
        for key, column, x, y in cells:
            print("   %s | %s | %s -> %s" % (key, column, x or "(empty)", y))
    if not total:
        print("RESULT: nothing to change, the source is already recorded")
        return 0
    if not a.apply:
        print("RESULT: %d cell(s) in %d file(s) would change, every other cell stays; run again with --apply" %
              (total, sum(bool(c) for _, _, _, c in steps)))
        return 0
    for path, before, after, cells in steps:
        if not cells:
            continue
        kept = os.path.join(a.keep, os.path.relpath(path, ROOT))
        if not os.path.exists(kept):                           # the first state is the one to keep
            os.makedirs(os.path.dirname(kept), exist_ok=True)
            shutil.copy2(path, kept)
        with open(path + ".tmp", "wb") as f:
            f.write(after)
        os.replace(path + ".tmp", path)
    print("RESULT: %d cell(s) in %d file(s) changed, every other cell identical; replaced files kept in %s" %
          (total, sum(bool(c) for _, _, _, c in steps), os.path.relpath(a.keep, ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
