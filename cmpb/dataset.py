"""Dataset bookkeeping: provenance manifest, origin of every ROI mask, agreement with reference
masks and screening for near-duplicate images.

    data/manifest.csv          one row per host image: source dataset, original file, licence, ...
    data/masks/_origin.csv     how every ROI mask was obtained (rule, model, expert review)
    data/masks_ref/<name>.png  optional reference annotation of the diagnostic region (expert
                               annotation shipped with a public dataset, or an anatomical model)
"""
import csv
import os
import time

import cv2
import numpy as np

MANIFEST_FIELDS = ["name", "modality", "dataset", "original_file", "url", "licence", "citation_key", "reference_mask",
                   "transform", "sha1", "added"]
ORIGIN_FIELDS = ["name", "method", "detail", "reviewer", "decision", "date"]


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    os.replace(tmp, path)


def manifest_path(data):
    return os.path.join(data, "manifest.csv")


def origin_path(data):
    return os.path.join(data, "masks", "_origin.csv")


def upsert(path, row, fields, key="name"):
    rows = [r for r in read_rows(path) if r.get(key) != row[key]]
    rows.append(row)
    write_rows(path, rows, fields)


def set_mask_origin(data, name, method, detail="", reviewer="", decision=""):
    """Record how the ROI mask of an image was obtained (overwrites the previous entry)."""
    upsert(origin_path(data), {"name": name, "method": method, "detail": detail, "reviewer": reviewer, "decision": decision,
                               "date": time.strftime("%Y-%m-%d")}, ORIGIN_FIELDS)


def mask_origins(data):
    return {r["name"]: r for r in read_rows(origin_path(data))}


def mask_agreement(roi, ref):
    """Agreement of a ROI mask with a reference annotation of the diagnostic region.
    coverage = share of the reference that lies inside the ROI (the clinically relevant
    quantity: a reference pixel outside the ROI could be modified by the embedding)."""
    roi, ref = np.asarray(roi, bool), np.asarray(ref, bool)
    inter = float((roi & ref).sum())
    return {"ref_fraction": float(ref.mean()), "coverage": inter / max(1.0, float(ref.sum())),
            "precision": inter / max(1.0, float(roi.sum())), "dice": 2.0 * inter / max(1.0, float(roi.sum() + ref.sum())),
            "iou": inter / max(1.0, float((roi | ref).sum())), "ref_pixels_outside_roi": int((ref & ~roi).sum())}


def dhash(gray, size=16):
    """Difference hash (size x size bits) of a greyscale image, used to screen for near-duplicates."""
    g = cv2.resize(np.asarray(gray, np.uint8), (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    bits = (g[:, 1:] > g[:, :-1] + 2.0).ravel()             # a margin of two grey levels keeps flat, noisy areas stable
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(int(a) ^ int(b)).count("1")
