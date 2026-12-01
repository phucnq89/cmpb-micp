"""E0b - anatomical ROI for chest radiographs (optional; needs PyTorch and torchxrayvision).

A chest radiograph has no background: the thoracic anatomy fills the frame, so a geometric
rule (roi.presets: central) cannot follow the diagnostic region.  This step segments the
thoracic structures with the pre-trained anatomical segmentation network distributed with
TorchXRayVision (PSPNet trained on ChestX-Det; 14 structures) and builds the ROI as the
convex hull of the lung fields, heart, mediastinum, hila and aorta and of the two lower
corners of the bounding box of the lung fields, enlarged by a safety margin, so that apices,
pleura and costophrenic angles lie inside the ROI.  The two corners keep both lung bases
inside when an effusion or a consolidation hides one base from the network: without them the
hull cuts across the costophrenic angle of that side.  The RONI then consists of the
shoulders, the arms, the neck, the sub-diaphragmatic abdomen and the margins.

    python -m experiments.e0_xray_roi             preview only: overlays, coverage table, reference masks
    python -m experiments.e0_xray_roi --apply     also replace the ROI masks of the modality

Without --apply the ROI masks are not changed.  The union of the segmented structures is
stored as reference annotation (data/masks_ref/<name>.png, reference "model") for images that
have none, so that E0 reports which share of the thoracic structures the current ROI covers.
The network was trained on frontal views; images in which it finds less than --min-area of
the frame (for example lateral views) keep their mask and are listed for the expert review.

Outputs (results/e0_prepare/xray_roi/):  <name>.jpg (current ROI yellow, anatomical ROI green,
lung fields tinted), table_xray_roi.csv
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import config as C, dataset as D, imageio, roi as R

STRUCTURES = ("Left Lung", "Right Lung", "Heart", "Mediastinum", "Left Hilus Pulmonis", "Right Hilus Pulmonis", "Aorta")
MODEL_NAME = "TorchXRayVision PSPNet (ChestX-Det)"


def load_model(device):
    try:
        import torch
        import torchxrayvision as xrv
    except ImportError as e:
        raise SystemExit("this step needs PyTorch and torchxrayvision:  pip install torch torchxrayvision   (%s)" % e)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = xrv.baseline_models.chestx_det.PSPNet().eval().to(device)
    return model, xrv, torch, device


def segment(model, xrv, torch, device, gray):
    """Probability maps (14, H, W) of the thoracic structures of one frontal chest radiograph."""
    x = xrv.datasets.normalize(gray.astype(np.float32), 255)[None, None]
    with torch.no_grad():
        out = model(torch.from_numpy(x).to(device))
    return torch.sigmoid(out)[0].float().cpu().numpy()


def lung_box_corners(lungs, min_part=0.005):
    """The two lower corners of the bounding box of the lung fields, as hull points (parts of
    the lung mask smaller than min_part of the frame are ignored)."""
    m = cv2.morphologyEx(lungs.astype(np.uint8) * 255, cv2.MORPH_OPEN, R._ellipse(7))
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = [c for c in cnt if cv2.contourArea(c) > min_part * m.size]
    if not cnt:
        return []
    x, y, w, h = cv2.boundingRect(np.vstack(cnt))
    return [np.array([[[x, y + h - 1]], [[x + w - 1, y + h - 1]]], np.int32)]


def anatomical_roi(prob, targets, margin, min_part=0.005):
    """(ROI mask, union of the thoracic structures, lung mask)."""
    idx = [targets.index(t) for t in STRUCTURES]
    union = (prob[idx] > 0.5).any(0).astype(np.uint8) * 255
    union = cv2.morphologyEx(union, cv2.MORPH_OPEN, R._ellipse(7))
    lungs = (prob[[targets.index("Left Lung"), targets.index("Right Lung")]] > 0.5).any(0)
    cnt, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = [c for c in cnt if cv2.contourArea(c) > min_part * union.size]
    roi = np.zeros_like(union)
    if cnt:
        cv2.fillConvexPoly(roi, cv2.convexHull(np.vstack(cnt + lung_box_corners(lungs, min_part))), 255)
        if margin > 0:
            roi = cv2.dilate(roi, R._ellipse(2 * margin + 1))
    return roi > 0, union > 0, lungs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--modality", default="Xray")
    p.add_argument("--margin", type=int, default=16, help="safety margin (px) added around the hull of the thoracic structures")
    p.add_argument("--min-area", type=float, default=0.08, help="smallest plausible share of the frame covered by the structures")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--apply", action="store_true", help="replace the ROI masks of the modality by the anatomical ROI")
    a = p.parse_args()
    cfg = C.load_config(a.config)
    model, xrv, torch, device = load_model(a.device)
    out = os.path.join(X.out_dir("e0_prepare"), "xray_roi")
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(X.DATA, "masks_ref"), exist_ok=True)
    manifest = {r["name"]: r for r in D.read_rows(D.manifest_path(X.DATA))}
    origins = D.mask_origins(X.DATA)
    rows = []
    for name, mod, path in imageio.list_dataset(os.path.join(X.DATA, "host")):
        if mod != a.modality:
            continue
        img = imageio.read_image(path, int(cfg.image_size))
        gray = imageio.luma_u8(img)
        roi_new, union, lungs = anatomical_roi(segment(model, xrv, torch, device, gray), model.targets, a.margin)
        mpath = os.path.join(X.DATA, "masks", name + ".png")
        cur = R.load_mask(mpath) if os.path.exists(mpath) else R.segment_roi(img, cfg.roi.presets.get(mod, "central"),
                                                                             float(cfg.roi.central_fraction))
        plausible = float(union.mean()) >= a.min_area
        row = {"name": name, "plausible": plausible, "structures_fraction": round(float(union.mean()), 4),
               "current_roi_fraction": round(float(cur.mean()), 4), "anatomical_roi_fraction": round(float(roi_new.mean()), 4),
               "lung_coverage_current": round(float((cur & lungs).sum()) / max(1, int(lungs.sum())), 4),
               "structure_coverage_current": round(float((cur & union).sum()) / max(1, int(union.sum())), 4),
               "current_origin": origins.get(name, {}).get("method", ""), "applied": False}
        rpath = os.path.join(X.DATA, "masks_ref", name + ".png")
        expert_ref = manifest.get(name, {}).get("reference_mask", "") not in ("", "model")
        if plausible and not expert_ref:
            R.save_mask(rpath, union)
            if name in manifest:
                D.upsert(D.manifest_path(X.DATA), dict(manifest[name], reference_mask="model"), D.MANIFEST_FIELDS)
        if a.apply and plausible and not origins.get(name, {}).get("method", "").startswith("expert"):
            R.save_mask(mpath, roi_new)
            D.set_mask_origin(X.DATA, name, "model:chestx_det", "%s; hull of %d structures and the lower corners of the lung box; margin=%d"
                              % (MODEL_NAME, len(STRUCTURES), a.margin))
            row["applied"] = True
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        vis[lungs] = (0.65 * vis[lungs] + 0.35 * np.array([255, 120, 0])).astype(np.uint8)
        for mask, col in ((cur, (0, 255, 255)), (roi_new, (0, 255, 0))):
            cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, col, 2)
        cv2.imwrite(os.path.join(out, name + ".jpg"), vis)
        rows.append(row)
    if not rows:
        print("[e0_xray_roi] no image of modality %s" % a.modality)
        return 1
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "table_xray_roi.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\n[e0_xray_roi] %d image(s) on %s; lung fields inside the current ROI: mean %.1f %%, minimum %.1f %%" % (
        len(df), device, 100 * df.lung_coverage_current.mean(), 100 * df.lung_coverage_current.min()))
    odd = df[~df.plausible]
    if len(odd):
        print("[e0_xray_roi] no reliable segmentation (kept unchanged, check in the expert review): %s" % ", ".join(odd.name))
    print("[e0_xray_roi] overlays in %s" % out)
    if a.apply:
        print("[e0_xray_roi] %d mask(s) replaced; next:  python -m experiments.e0_prepare" % int(df.applied.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
