"""Convert public datasets that are not distributed as plain 2D images into PNG files that
experiments/e0_import.py can read, and keep a record of every exported file.

    python tools/prepare_sources.py msd        <task folder>       <out>   one axial CT slice per labelled volume
    python tools/prepare_sources.py figshare   <folder with .mat>  <out>   brain tumour dataset of Cheng (MATLAB v7.3)
    python tools/prepare_sources.py camus      <CAMUS folder>      <out>   one echocardiographic frame per patient
    python tools/prepare_sources.py montgomery <MontgomerySet>     <out>   union of the left and the right lung mask
    python tools/prepare_sources.py hc18       <training_set>      <out>   filled ellipse of the fetal head
    python tools/prepare_sources.py fetch      <index URL>         <out>   download the files linked on an index page

msd, figshare and camus write <out>/images/<id>.png and <out>/masks/<id>.png (annotation of the
expert as 0 / 255, same geometry as the image).  montgomery and hc18 only write <out>/masks/,
because the images of these two sets are PNG files already.  Every converter writes
<out>/export.csv with one row per image: source file, patient or case, slice, grey-level
mapping.  Nothing is cropped or resized to the size of the experiments here: e0_import does that.

    msd        Medical Segmentation Decathlon, CT tasks (imagesTr/, labelsTr/, NIfTI).  The slice
               with the largest annotated area is exported.  Volumes are brought to the radiological
               display convention (anterior at the top, right side of the patient on the left) and
               mapped to 8 bit with a window (default: level 40 HU, width 400 HU).
    figshare   one PNG per .mat file, linear min-max mapping to 8 bit, named pid<patient>_<file>.png so
               that  e0_import --group-regex "^(pid[^_]+)_"  takes at most one slice per patient.
    camus      patient*_<view>_<instant>.nii.gz (default 4CH, ED), pixels made square.  --rot90 and
               --flip correct the display orientation if the contact sheet shows it is needed.

NIfTI files need SimpleITK and MATLAB v7.3 files need h5py:
    pip install SimpleITK h5py -c constraints.txt
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

TUMOUR = {1: "meningioma", 2: "glioma", 3: "pituitary tumour"}


def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError:
        sys.exit("SimpleITK is not installed:  pip install SimpleITK -c constraints.txt")
    return sitk


def _natural(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _dirs(out, images=True):
    for sub in (("images", "masks") if images else ("masks",)):
        os.makedirs(os.path.join(out, sub), exist_ok=True)


def _log(out, rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(os.path.join(out, "export.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _square_pixels(a, sx, sy, nearest):
    """Resample a 2D array (rows along y, columns along x) so that both pixel sizes equal the smaller one."""
    s = min(sx, sy)
    w, h = max(1, int(round(a.shape[1] * sx / s))), max(1, int(round(a.shape[0] * sy / s)))
    if (w, h) == (a.shape[1], a.shape[0]):
        return a
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def _fill_holes(mask_u8):
    h, w = mask_u8.shape
    pad = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 128)
    return np.where(pad[1:-1, 1:-1] == 128, 0, 255).astype(np.uint8)


def _done(out, n, what, hint):
    print("[prepare_sources] %d %s written to %s" % (n, what, out))
    if n:
        print("[prepare_sources] check them:  python tools/contact_sheet.py %s" % hint)


# ------------------------------------------------------------------------------------------ msd
def cmd_msd(a):
    sitk = _sitk()
    lab_dir, img_dir = os.path.join(a.src, "labelsTr"), os.path.join(a.src, "imagesTr")
    if not (os.path.isdir(lab_dir) and os.path.isdir(img_dir)):
        sys.exit("imagesTr/ and labelsTr/ not found in %s" % a.src)
    names = sorted((f for f in os.listdir(lab_dir) if f.endswith((".nii.gz", ".nii")) and not f.startswith(".")), key=_natural)
    lo, hi = a.level - a.width / 2.0, a.level + a.width / 2.0
    _dirs(a.out)
    rows, skipped = [], []
    for f in names:
        if a.limit and len(rows) >= a.limit:
            break
        ipath = os.path.join(img_dir, f)
        if not os.path.exists(ipath):
            skipped.append((f, "no image volume"))
            continue
        lab = sitk.ReadImage(os.path.join(lab_dir, f))
        if lab.GetDimension() != 3:
            skipped.append((f, "not a 3D volume"))
            continue
        size = lab.GetSize()
        lab = sitk.DICOMOrient(lab, "LPS")                    # columns: right -> left of the patient, rows: anterior -> posterior
        L = sitk.GetArrayFromImage(lab)                       # z, y, x
        sel = np.isin(L, a.labels) if a.labels else L > 0
        area = sel.reshape(sel.shape[0], -1).sum(axis=1)
        if int(area.max()) == 0:
            skipped.append((f, "empty annotation"))
            continue
        z = int(np.argmax(area))
        img = sitk.ReadImage(ipath)
        if img.GetDimension() != 3 or img.GetSize() != size:
            skipped.append((f, "image and annotation differ in size"))
            continue
        img = sitk.DICOMOrient(img, "LPS")
        s = sitk.GetArrayFromImage(img[:, :, z]).astype(np.float32)
        sx, sy = [float(v) for v in img.GetSpacing()[:2]]
        g = np.uint8(np.rint(np.clip((s - lo) / (hi - lo), 0.0, 1.0) * 255.0))
        m = sel[z].astype(np.uint8) * 255
        g, m = _square_pixels(g, sx, sy, False), _square_pixels(m, sx, sy, True)
        stem = "%s_z%03d" % (f.split(".nii")[0], z)
        cv2.imwrite(os.path.join(a.out, "images", stem + ".png"), g)
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), m)
        rows.append({"file": stem + ".png", "source_file": os.path.join("imagesTr", f), "case": f.split(".nii")[0],
                     "slice_index": z, "slices": int(L.shape[0]), "annotated_pixels": int(area[z]),
                     "pixel_mm": round(min(sx, sy), 4), "size": "%dx%d" % (g.shape[1], g.shape[0]),
                     "mapping": "window level %g HU, width %g HU" % (a.level, a.width), "orientation": "LPS (radiological)",
                     "exported": time.strftime("%Y-%m-%d")})
        print("  %-28s slice %3d of %3d, %6d annotated pixels" % (stem, z, L.shape[0], int(area[z])), flush=True)
    _log(a.out, rows)
    for f, why in skipped:
        print("  skipped %s: %s" % (f, why))
    _done(a.out, len(rows), "CT slice(s)", os.path.join(a.out, "images"))


# ------------------------------------------------------------------------------------- figshare
def _text(arr):
    v = np.asarray(arr).ravel()
    if v.dtype.kind in "ui" and v.size and all(32 <= int(c) < 127 for c in v):
        return "".join(chr(int(c)) for c in v)
    return "-".join(str(int(c)) if float(c).is_integer() else str(c) for c in v)


def cmd_figshare(a):
    try:
        import h5py
    except ImportError:
        sys.exit("h5py is not installed:  pip install h5py -c constraints.txt")
    files = sorted((f for f in glob.glob(os.path.join(a.src, "**", "*.mat"), recursive=True)
                    if not os.path.basename(f).startswith((".", "cvind"))), key=lambda p: _natural(os.path.basename(p)))
    if not files:
        sys.exit("no .mat file in %s" % a.src)
    _dirs(a.out)
    rows, skipped = [], []
    for f in files:
        try:
            with h5py.File(f, "r") as h:
                cj = h["cjdata"]
                img = np.array(cj["image"]).T.astype(np.float64)        # MATLAB stores arrays column by column
                msk = np.array(cj["tumorMask"]).T > 0
                pid = _text(cj["PID"])
                label = int(np.asarray(cj["label"]).ravel()[0])
        except (OSError, KeyError, ValueError) as e:
            skipped.append((os.path.basename(f), "%s: %s" % (type(e).__name__, str(e)[:80])))
            continue
        if img.ndim != 2 or img.shape != msk.shape:
            skipped.append((os.path.basename(f), "unexpected array shapes %s, %s" % (img.shape, msk.shape)))
            continue
        lo, hi = float(img.min()), float(img.max())
        g = np.uint8(np.rint(255.0 * (img - lo) / max(hi - lo, 1e-9)))
        stem = "pid%s_%s" % (re.sub(r"[^A-Za-z0-9]+", "-", pid).strip("-") or "unknown", os.path.splitext(os.path.basename(f))[0])
        cv2.imwrite(os.path.join(a.out, "images", stem + ".png"), g)
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), msk.astype(np.uint8) * 255)
        rows.append({"file": stem + ".png", "source_file": os.path.relpath(f, a.src), "patient": pid, "label": label,
                     "tumour": TUMOUR.get(label, ""), "tumour_pixels": int(msk.sum()), "size": "%dx%d" % (g.shape[1], g.shape[0]),
                     "mapping": "linear, %g..%g -> 0..255" % (lo, hi), "exported": time.strftime("%Y-%m-%d")})
    _log(a.out, rows)
    for f, why in skipped[:20]:
        print("  skipped %s: %s" % (f, why))
    print("[prepare_sources] %d slice(s) of %d patient(s); skipped %d file(s)"
          % (len(rows), len({r["patient"] for r in rows}), len(skipped)))
    _done(a.out, len(rows), "MRI slice(s)", os.path.join(a.out, "images") + " --per-sheet 64")


# ---------------------------------------------------------------------------------------- camus
def cmd_camus(a):
    sitk = _sitk()
    pattern = "patient*_%s_%s.nii.gz" % (a.view, a.instant)
    files = sorted(glob.glob(os.path.join(a.src, "**", pattern), recursive=True), key=_natural)
    if not files:
        sys.exit("no patient*_%s_%s.nii.gz below %s" % (a.view, a.instant, a.src))
    _dirs(a.out)

    def orient(x):
        x = np.rot90(x, a.rot90) if a.rot90 else x
        return np.ascontiguousarray(x[:, ::-1] if a.flip else x)

    rows = []
    for f in files:
        im = sitk.ReadImage(f)
        x = np.squeeze(sitk.GetArrayFromImage(im)).astype(np.float64)
        if x.ndim != 2:
            print("  skipped %s: not a 2D image" % os.path.basename(f))
            continue
        sx, sy = [float(v) for v in im.GetSpacing()[:2]]
        if x.min() < 0 or x.max() > 255:
            x = 255.0 * (x - x.min()) / max(float(x.max() - x.min()), 1e-9)
        g = orient(_square_pixels(np.uint8(np.rint(x)), sx, sy, False))
        stem = os.path.basename(f)[:-len(".nii.gz")]
        cv2.imwrite(os.path.join(a.out, "images", stem + ".png"), g)
        gpath, has = f[:-len(".nii.gz")] + "_gt.nii.gz", False
        if os.path.exists(gpath):
            m = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(gpath))) > 0
            m = orient(_square_pixels(m.astype(np.uint8) * 255, sx, sy, True))
            cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), m)
            has = True
        rows.append({"file": stem + ".png", "source_file": os.path.relpath(f, a.src), "patient": stem.split("_")[0],
                     "view": a.view, "instant": a.instant, "annotation": "yes" if has else "",
                     "pixel_mm": round(min(sx, sy), 4), "size": "%dx%d" % (g.shape[1], g.shape[0]),
                     "orientation": "rot90=%d flip=%d" % (a.rot90, int(a.flip)), "exported": time.strftime("%Y-%m-%d")})
    _log(a.out, rows)
    print("[prepare_sources] %d frame(s), %d with an annotation" % (len(rows), sum(r["annotation"] == "yes" for r in rows)))
    _done(a.out, len(rows), "ultrasound frame(s)", os.path.join(a.out, "images"))


# ----------------------------------------------------------------------------------- montgomery
def cmd_montgomery(a):
    cxr = os.path.join(a.src, "CXR_png")
    left, right = os.path.join(a.src, "ManualMask", "leftMask"), os.path.join(a.src, "ManualMask", "rightMask")
    for d in (cxr, left, right):
        if not os.path.isdir(d):
            sys.exit("folder not found: %s" % d)
    _dirs(a.out, images=False)
    rows, missing = [], []
    for f in sorted((x for x in os.listdir(cxr) if x.lower().endswith(".png") and not x.startswith(".")), key=_natural):
        pl, pr = os.path.join(left, f), os.path.join(right, f)
        ml = cv2.imread(pl, cv2.IMREAD_GRAYSCALE) if os.path.exists(pl) else None
        mr = cv2.imread(pr, cv2.IMREAD_GRAYSCALE) if os.path.exists(pr) else None
        if ml is None or mr is None or ml.shape != mr.shape:
            missing.append(f)
            continue
        m = ((ml > 127) | (mr > 127)).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(a.out, "masks", f), m)
        rows.append({"file": f, "source_file": os.path.join("CXR_png", f), "left_mask": os.path.join("ManualMask", "leftMask", f),
                     "right_mask": os.path.join("ManualMask", "rightMask", f), "size": "%dx%d" % (m.shape[1], m.shape[0]),
                     "lung_fraction": round(float((m > 0).mean()), 4), "exported": time.strftime("%Y-%m-%d")})
    _log(a.out, rows)
    if missing:
        print("  no usable pair of masks for %d image(s): %s" % (len(missing), ", ".join(missing[:8])))
    _done(a.out, len(rows), "lung mask(s)", os.path.join(a.out, "masks"))


# ----------------------------------------------------------------------------------------- hc18
def cmd_hc18(a):
    files = sorted((x for x in os.listdir(a.src) if x.endswith("_Annotation.png") and not x.startswith(".")), key=_natural)
    if not files:
        sys.exit("no *_Annotation.png in %s" % a.src)
    _dirs(a.out, images=False)
    rows, open_outline = [], []
    for f in files:
        g = cv2.imread(os.path.join(a.src, f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        edge = (g > 127).astype(np.uint8) * 255
        m = _fill_holes(edge)
        if int((m > 0).sum()) < 3 * int((edge > 0).sum()):
            open_outline.append(f)
            continue
        stem = f[:-len("_Annotation.png")]
        cv2.imwrite(os.path.join(a.out, "masks", stem + ".png"), m)
        rows.append({"file": stem + ".png", "source_file": f, "subject": stem.split("_")[0],
                     "head_fraction": round(float((m > 0).mean()), 4),
                     "size": "%dx%d" % (m.shape[1], m.shape[0]), "exported": time.strftime("%Y-%m-%d")})
    _log(a.out, rows)
    if open_outline:
        print("  outline not closed, no mask for %d file(s): %s" % (len(open_outline), ", ".join(open_outline[:8])))
    _done(a.out, len(rows), "head mask(s)", os.path.join(a.out, "masks"))


# ---------------------------------------------------------------------------------------- fetch
def cmd_fetch(a):
    import urllib.error
    import urllib.parse
    import urllib.request
    import urllib.robotparser
    from html.parser import HTMLParser

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.href = []

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self.href += [v for k, v in attrs if k == "href" and v]

    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": a.agent})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    base = urllib.parse.urlsplit(a.url)
    rp = urllib.robotparser.RobotFileParser("%s://%s/robots.txt" % (base.scheme, base.netloc))
    try:
        rp.read()
        if not rp.can_fetch(a.agent, a.url):
            sys.exit("robots.txt of %s does not allow this address" % base.netloc)
    except (urllib.error.URLError, OSError):
        pass                                                   # no robots.txt: nothing is disallowed
    parser = Links()
    parser.feed(get(a.url).decode("utf-8", "replace"))
    folder = a.url.rsplit("/", 1)[0] + "/"
    ext = tuple(e.lower() if e.startswith(".") else "." + e.lower() for e in a.ext)
    urls = []
    for h in parser.href:
        u = urllib.parse.urldefrag(urllib.parse.urljoin(a.url, h))[0]
        if u.startswith(folder) and urllib.parse.urlsplit(u).path.lower().endswith(ext) and u not in urls:
            urls.append(u)
    print("[prepare_sources] %d file(s) with the extension %s on %s" % (len(urls), "/".join(ext), a.url))
    if a.dry_run:
        for u in urls[:10]:
            print("   ", u)
        return
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for i, u in enumerate(urls):
        dst = os.path.join(a.out, urllib.parse.unquote(u.rsplit("/", 1)[1]))
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        try:
            data = get(u)
        except (urllib.error.URLError, OSError) as e:
            print("  failed %s: %s" % (u, e))
            continue
        with open(dst + ".part", "wb") as f:
            f.write(data)
        os.replace(dst + ".part", dst)
        n += 1
        if (i + 1) % 20 == 0:
            print("  %d of %d" % (i + 1, len(urls)), flush=True)
        time.sleep(a.delay)
    print("[prepare_sources] downloaded %d new file(s); %d file(s) in %s" % (n, len(os.listdir(a.out)), a.out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("msd")
    q.add_argument("src")
    q.add_argument("out")
    q.add_argument("--level", type=float, default=40.0, help="window level in HU")
    q.add_argument("--width", type=float, default=400.0, help="window width in HU")
    q.add_argument("--labels", type=int, nargs="*", default=[],
                   help="label values that define the slice (default: every label above 0)")
    q.add_argument("--limit", type=int, default=0, help="stop after this number of exported volumes (0 = all)")
    q.set_defaults(fn=cmd_msd)
    q = sub.add_parser("figshare")
    q.add_argument("src")
    q.add_argument("out")
    q.set_defaults(fn=cmd_figshare)
    q = sub.add_parser("camus")
    q.add_argument("src")
    q.add_argument("out")
    q.add_argument("--view", default="4CH", choices=("4CH", "2CH"))
    q.add_argument("--instant", default="ED", choices=("ED", "ES"))
    q.add_argument("--rot90", type=int, default=0, choices=(0, 1, 2, 3), help="quarter turns, counter-clockwise")
    q.add_argument("--flip", action="store_true", help="mirror left - right (after the rotation)")
    q.set_defaults(fn=cmd_camus)
    q = sub.add_parser("montgomery")
    q.add_argument("src")
    q.add_argument("out")
    q.set_defaults(fn=cmd_montgomery)
    q = sub.add_parser("hc18")
    q.add_argument("src")
    q.add_argument("out")
    q.set_defaults(fn=cmd_hc18)
    q = sub.add_parser("fetch")
    q.add_argument("url")
    q.add_argument("out")
    q.add_argument("--ext", nargs="+", default=[".png"])
    q.add_argument("--delay", type=float, default=0.3)
    q.add_argument("--agent", default="cmpb-v1 research data collection (prepare_sources.py)")
    q.add_argument("--dry-run", action="store_true")
    q.set_defaults(fn=cmd_fetch)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
