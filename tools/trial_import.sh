#!/usr/bin/env bash
# Trial import: find out whether the images of a source can be protected, without touching data/.
#
#   bash tools/trial_import.sh --modality CT --source /data/.../images [further options of e0_import]
#
# The code and data/ are copied to $CMPB_TRIAL (default: ~/cmpb/trial; the folder is replaced at
# every call), TRIAL_N images (default 20) are imported there with the given options and E0 is
# run.  The script prints how many of the trial images are eligible, their ROI share and, when
# the source has annotations, how well the ROI covers them.  e0_import selects with a fixed
# seed, so the trial images are the first ones that the real import will take.  The data/
# folder of the project is not modified.  The overview with the ROI contours of the trial is
# kept next to the trial folder as trial_overview_<Modality>.jpg.
#
# Chest radiographs (--modality Xray) are audited with the anatomical ROI, which is the rule of
# the project for this modality (experiments/e0_xray_roi.py --apply; needs PyTorch and
# torchxrayvision).  Images without a reliable segmentation keep the rule of the configuration.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
T="${CMPB_TRIAL:-$HOME/cmpb/trial}"
N="${TRIAL_N:-20}"
case "$T" in
    */trial) ;;
    *) echo "CMPB_TRIAL must end with /trial (got: $T)" >&2; exit 2 ;;
esac
[ $# -gt 0 ] || { sed -n '2,17p' "$0"; exit 2; }
MOD=""; prev=""
for x in "$@"; do [ "$prev" = "--modality" ] && MOD="$x"; prev="$x"; done
[ -n "$MOD" ] || { echo "--modality is required" >&2; exit 2; }
[ -d "$ROOT/data/host" ] || { echo "data/host not found in $ROOT" >&2; exit 2; }

rm -rf "$T" && mkdir -p "$T" || exit 2
cp -r "$ROOT/cmpb" "$ROOT/experiments" "$ROOT/configs" "$ROOT/tools" "$ROOT/data" "$T"/ || exit 2
cd "$T" || exit 2
[ -f data/manifest.csv ] || python -m experiments.e0_import --init > /dev/null || exit 2
cp data/manifest.csv manifest_before.csv

python -m experiments.e0_import --dataset trial --url trial --licence trial "$@" --n "$N" > import.log 2>&1
grep -E "^\[e0_import\] .*(candidate|warning|imported)|error" import.log
if [ "$MOD" = "Xray" ]; then
    python -m experiments.e0_xray_roi --apply > xray_roi.log 2>&1 || {
        echo "[trial] the anatomical ROI could not be computed: see $T/xray_roi.log" >&2; tail -2 xray_roi.log >&2; exit 1; }
    grep -E "^\[e0_xray_roi\]" xray_roi.log | grep -v "overlays in"
fi
python -m experiments.e0_prepare --overview 50 > e0.log 2>&1
python - <<'EOF'
import pandas as pd
before = set(pd.read_csv("manifest_before.csv").name)
t = pd.read_csv("results/e0_prepare/dataset_table.csv")
new = t[~t.name.isin(before)]
if new.empty:
    raise SystemExit("[trial] no image was imported: see %s/import.log" % __import__("os").getcwd())
pd.set_option("display.width", 200)
agg = dict(images=("name", "size"), eligible=("eligible", "sum"), roi_min=("roi_fraction", "min"),
           roi_mean=("roi_fraction", "mean"), roi_max=("roi_fraction", "max"), slots_min=("slots", "min"),
           repetition_min=("repetition", "min"), anchors_min=("anchors", "min"),
           roi_rule=("roi_method", lambda v: ", ".join(sorted(set(v)))))
if "coverage" in new.columns and new.coverage.notna().any():
    agg.update(with_reference=("coverage", "count"), coverage_min=("coverage", "min"), coverage_mean=("coverage", "mean"))
print(new.groupby("modality").agg(**agg).round(3).to_string())
bad = new[~new.eligible]
if len(bad):
    print("\nnot eligible:")
    print(bad[["name", "roi_fraction", "slots", "anchors", "problem"]].to_string(index=False))
m = pd.read_csv("data/manifest.csv").set_index("name")
print("\nfirst files of the trial:", ", ".join(m.loc[new.name[:5], "original_file"]))
EOF
[ $? -eq 0 ] || exit 1
V="$(dirname "$T")/trial_overview_$MOD.jpg"
cp results/e0_prepare/roi_overview.jpg "$V" && echo "[trial] ROI contours and anchors (row $MOD, images after the first ones): $V"
