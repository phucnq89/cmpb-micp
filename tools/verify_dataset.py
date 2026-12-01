#!/usr/bin/env python3
"""Compare the prepared host images and ROI masks with the checksums of the article.

    python tools/verify_dataset.py [--data data]

data/checksums.csv lists the SHA-256 checksum and the size of every prepared image
(host/<Modality>/<name>.png) and of every ROI mask (masks/<name>.png) used in the article.  The
tool compares the files under --data with that list and prints which ones differ or are missing.
The checksums are taken over the PNG files: a file with the same pixels written by another PNG
encoder is reported as different.  Exit code 0 when every listed file is present and identical.
"""
import argparse
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(ROOT, "data"), help="folder with host/ and masks/")
    p.add_argument("--checksums", default=os.path.join(ROOT, "data", "checksums.csv"))
    a = p.parse_args()
    with open(a.checksums, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = 0
    for group in ("host", "masks"):
        same, different, missing = [], [], []
        for r in rows:
            if not r["file"].startswith(group + "/"):
                continue
            path = os.path.join(a.data, *r["file"].split("/"))
            if not os.path.exists(path):
                missing.append(r["file"])
                continue
            with open(path, "rb") as f:
                (same if hashlib.sha256(f.read()).hexdigest() == r["sha256"] else different).append(r["file"])
        print("%-5s: %d listed, %d identical, %d different, %d missing" % (group, len(same) + len(different) + len(missing), len(same),
                                                                           len(different), len(missing)))
        for label, names in (("different", different), ("missing", missing)):
            if names:
                print("  %s: %s%s" % (label, ", ".join(names[:12]), " ..." if len(names) > 12 else ""))
        bad += len(different) + len(missing)
    print("RESULT: %s" % ("the image set and the masks are those of the article" if not bad else "%d file(s) differ or are missing" % bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
