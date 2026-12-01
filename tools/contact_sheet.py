"""Contact sheets of a folder of images: screen candidate host images before they are imported.

    python tools/contact_sheet.py RAW/litfl-ct                  -> RAW/litfl-ct-sheets/sheet_01.jpg, ...
    python tools/contact_sheet.py RAW/litfl-ct --cols 8 --thumb 200 --per-sheet 64
    python tools/contact_sheet.py RAW/camus-png --pattern '*_4CH_ED.png'

Every tile shows one image (aspect ratio kept) with its file name.  The sheets are written to a folder
next to the image folder, so that they never become candidates themselves.  Open them in VS Code, then
copy the images that may enter the dataset to a folder of their own and import from that folder:

    mkdir -p RAW/litfl-ct-selected && cp RAW/litfl-ct/<file> ... RAW/litfl-ct-selected/
    python -m experiments.e0_import --modality CT --source RAW/litfl-ct-selected ...

Only NumPy and OpenCV are needed (requirements.txt).
"""
import argparse
import fnmatch
import os
import re
import sys

import cv2
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _natural(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _tile(path, thumb, label_h):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    tile = np.full((thumb + label_h, thumb, 3), 32, np.uint8)
    name = os.path.basename(path)
    if img is None:
        text = "unreadable"
    else:
        if img.dtype != np.uint8:                              # 16-bit images: scale to 8 bits for display
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        h, w = img.shape[:2]
        s = thumb / max(h, w)
        small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        y, x = (thumb - small.shape[0]) // 2, (thumb - small.shape[1]) // 2
        tile[y:y + small.shape[0], x:x + small.shape[1]] = small
        text = "%dx%d" % (w, h)
    stem = name if len(name) <= 30 else name[:14] + ".." + name[-14:]
    cv2.putText(tile, stem, (4, thumb + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, text, (4, thumb + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1, cv2.LINE_AA)
    return tile


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="folder with the images (sub-folders are not read)")
    p.add_argument("--pattern", default="*", help="file name pattern, e.g. '*_4CH_ED.png'")
    p.add_argument("--out", default="", help="folder of the sheets (default: <folder>-sheets)")
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--thumb", type=int, default=224, help="side of one tile in pixels")
    p.add_argument("--per-sheet", type=int, default=64)
    a = p.parse_args()
    if not os.path.isdir(a.folder):
        p.error("folder not found: %s" % a.folder)
    files = sorted((f for f in os.listdir(a.folder)
                    if not f.startswith(".") and f.lower().endswith(IMG_EXT) and fnmatch.fnmatch(f, a.pattern)), key=_natural)
    if not files:
        print("[sheet] no image in %s" % a.folder)
        return 1
    out = a.out or a.folder.rstrip("/") + "-sheets"
    os.makedirs(out, exist_ok=True)
    label_h, n_sheets = 36, 0
    for start in range(0, len(files), a.per_sheet):
        part = files[start:start + a.per_sheet]
        rows = (len(part) + a.cols - 1) // a.cols
        sheet = np.full((rows * (a.thumb + label_h), a.cols * a.thumb, 3), 32, np.uint8)
        for i, f in enumerate(part):
            r, c = divmod(i, a.cols)
            y, x = r * (a.thumb + label_h), c * a.thumb
            sheet[y:y + a.thumb + label_h, x:x + a.thumb] = _tile(os.path.join(a.folder, f), a.thumb, label_h)
        n_sheets += 1
        cv2.imwrite(os.path.join(out, "sheet_%02d.jpg" % n_sheets), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("[sheet] %d image(s) on %d sheet(s): %s" % (len(files), n_sheets, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
