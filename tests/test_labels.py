"""Unit tests of the labels and of the table writer of experiments/make_figures.py (no dataset needed).

Run:  python -m tests.test_labels        or        pytest tests
"""
import csv
import os
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments import make_figures as MF      # noqa: E402


def _write(df, name, **kw):
    """Table written to a scratch folder: (text of the LaTeX file, rows of the CSV file)."""
    old = MF.TAB
    MF.TAB = tempfile.mkdtemp(prefix="cmpb_labels_")
    try:
        MF.table(df, name, "Caption.", **kw)
        tex = open(os.path.join(MF.TAB, name + ".tex"), encoding="utf-8").read()
        rows = list(csv.reader(open(os.path.join(MF.TAB, name + ".csv"), encoding="utf-8")))
    finally:
        MF.TAB = old
    return tex, rows


def test_modalities_groups_and_methods_have_display_names():
    assert MF.modality("Skin") == "Dermoscopy" and MF.modality("Xray") == "Chest radiography"
    assert MF.modality("Skin_1") == "Dermoscopy 1" and MF.modality("CT_12") == "CT 12"
    assert MF.modality("All") == "All" and MF.modality("Average") == "Average"          # summary rows keep their name
    assert [MF.GROUP_LABEL[g] for g in ("none", "conventional", "geometric", "compound", "all")] == \
        ["None", "Conventional", "Geometric", "Compound", "All"]
    from experiments import e8_baselines as E8
    assert set(E8.METHODS) == set(MF.METHOD_LABEL) == set(MF.METHOD_FAMILY)              # every method of E8 has a label and a family
    assert len({MF.METHOD_FAMILY[m] for m in MF.METHOD_FAMILY if m != "proposed"}) == 3  # four baselines from three families
    assert MF.plain(MF.METHOD_LABEL["dwt_dct"]) == "DWT–DCT hash" and MF.map_label("logistic-sine") == "Logistic--sine"


def test_roi_origins_are_readable_and_keep_the_numbers_of_images():
    assert MF.roi_origin("rule:body") == "Rule" and MF.roi_origin("annotation:dataset") == "Dataset annotation"
    assert MF.roi_origin("model:chestx_det") == "Segmentation model"
    assert MF.roi_origin("expert:enlarged(rule:lesion)") == "Rule, enlarged by the physician"       # wording of the manuscript
    assert MF.roi_origin("expert:redrawn(annotation:dataset)") == "Dataset annotation, redrawn by the physician"
    ct = ["rule:body"] * 48 + ["expert:enlarged(rule:body)", "expert:redrawn(rule:body)"]
    assert MF.roi_origin_counts(ct) == "Rule (48 + 1 enlarged + 1 redrawn)"
    skin = ["annotation:dataset"] * 37 + ["expert:enlarged(annotation:dataset)"] * 8 + ["expert:redrawn(annotation:dataset)"] * 3 + \
           ["expert:enlarged(rule:lesion)"] * 2
    text = MF.roi_origin_counts(skin)
    assert text == "Dataset annotation (37 + 8 enlarged + 3 redrawn); rule (2 enlarged)"
    assert sum(int(n) for n in __import__("re").findall(r"\d+", text)) == len(skin)      # no image is lost in the label
    assert MF.roi_origin_counts(["expert:enlarged(model:chestx_det)"] * 50) == "Segmentation model (50 enlarged)"


def test_mask_perturbations_and_statistics_have_labels():
    assert MF.mask_change("none:0") == "None" and MF.mask_change("dilate:4") == "Dilation by 4 px"
    assert MF.mask_change("erode:8") == "Erosion by 8 px" and MF.mask_change("shift_x:16") == "Shift by 16 px (x)"
    assert MF.mask_change("unknown:3") == "unknown:3"                                    # an unknown code is shown as it is
    assert MF.storage_columns(["bytes_template", "bytes_roi_mask_png"]) == ["Relocation template", "ROI mask (PNG)"]
    from experiments import e6_security as E6     # the statistics of the leakage table are those computed by E6
    src = open(E6.__file__, encoding="utf-8").read()
    assert all(k in src for k in MF.LEAKAGE_LABEL) and len(MF.LEAKAGE_LABEL) == 8


def test_headings_break_outside_math_and_stay_latex():
    assert MF.split_heading("NC conv.") == r"\makecell{NC\\conv.}"
    assert MF.split_heading(r"Impostor NC $\geq$ 0.9 (\%)") == r"\makecell{Impostor NC\\$\geq$ 0.9 (\%)}"
    assert MF.split_heading(r"Chaotic share, $\mu \in (0, 4]$ (\%)") == r"\makecell{Chaotic share,\\$\mu \in (0, 4]$ (\%)}"
    assert MF.split_heading("AUC") == "AUC"
    assert "AUC" not in MF.headings(["Method", "NC all", "AUC"], keep=("Method",)) and "Method" not in MF.headings(["Method"])


def test_table_changes_the_latex_only_never_the_numbers_of_the_csv():
    df = pd.DataFrame({"Class": ["Genuine", "Impostor"], "Trials": [20700, 30000], "Accepted": ["1521 (4.487)", "0 (0.00)"],
                       "NC": [0.99951, 0.4052], "ms": [111.7, 472.8], "Pending": [0, 0]})
    tex, rows = _write(df, "tab_test", digits={"NC": 4, "Trials": 0}, sep=("Trials", "Accepted"), tex_drop=("ms", "Pending"),
                       head={"NC": MF.stack("NC", "all")})
    assert "20,700" in tex and "30,000" in tex and "1,521 (4.487)" in tex and "0.9995" in tex
    assert "111.7" not in tex and "Pending" not in tex and r"\makecell{NC\\all}" in tex
    assert tex.count(r"\label{tab:test}") == 1 and r"\begin{table*}[!t]" in tex and r"\color{blue}" in tex
    assert rows[0] == list(df.columns)                                                   # the CSV file keeps every column
    assert rows[1] == ["Genuine", "20700", "1521 (4.487)", "0.99951", "111.7", "0"]      # and every value as it was
    wide, _ = _write(pd.DataFrame([[1] * 9], columns=list("ABCDEFGHI")), "tab_wide", tabcolsep=4)
    assert r"\resizebox{\textwidth}{!}{%" in wide and r"\setlength{\tabcolsep}{4pt}" in wide


def test_numbers_are_spelled_and_counted_as_in_the_captions():
    assert MF.word(4) == "four" and MF.word(7) == "seven" and MF.word(25) == "25"
    assert MF.thousands(89700) == "89,700" and MF.thousands(293) == "293"
    assert MF._fmt(0.0003, 4) == "0.0003" and MF._fmt(0.99951, 4) == "0.9995" and MF._fmt(float("nan"), 4) == "--"
    assert "tau_{\\mathrm{final}}" in MF.OWN_AUTH and MF.OWN_AUTH.startswith("Own.: ")


def test_units_signs_and_whole_numbers_use_the_notation_of_the_manuscript():
    assert MF.units("+5 deg") == r"$+5^{\circ}$" and MF.units("-30 deg") == r"$-30^{\circ}$"
    assert MF.units("0.5x") == r"$0.5\times$" and MF.units("2.0x") == r"$2.0\times$"
    assert MF.units("3x3") == r"$3 \times 3$" and MF.units("256 x 256 (MB)") == r"$256 \times 256$ (MB)"
    for same in ("Variance = 0.10", "Quality factor = 70", "5%", "Dilation by 4 px", "max", "16 px"):
        assert MF.units(same) == same                                                    # nothing else is touched
    assert MF.compound_setting("(Var = 0.10, 3x3)") == r"(variance 0.10, $3 \times 3$)"
    assert MF.compound_setting("(Q = 70, 10 deg)") == r"(QF 70, $10^{\circ}$)"
    assert MF.compound_setting("(0.25x, 10%)") == r"($0.25\times$, 10%)" and MF._tex(r"($0.25\times$, 10%)") == r"($0.25\times$, 10\%)"
    assert MF.compound_setting("(5 deg, 0.5x)") == r"($5^{\circ}$, $0.5\times$)"
    assert MF.regeneration_label("NLM + 0.75x resampling + JPEG 70") == r"NLM + $0.75\times$ resampling + JPEG (QF 70)"
    assert MF.regeneration_label("Down/up-sampling (0.5x) + sharpening") == r"Down/up-sampling ($0.5\times$) + sharpening"
    assert MF.regeneration_label("Bilateral filtering (d = 9)") == "Bilateral filtering (d = 9)"
    assert [MF.whole(v) for v in (1.0, 9.0, 126.0, 0.0, 0.5, 3.5)] == ["1", "9", "126", "0", "0.5", "3.5"]
    # a negative number is set in math mode (minus sign instead of a hyphen); the others are left as they were
    assert MF._fmt(-0.0571, 3) == "$-0.057$" and MF._fmt(0.016, 3) == "0.016" and MF._fmt(-3, 0) == "$-3$"
    assert MF._fmt(-12345, 0, sep=True) == "$-$12,345" and MF._fmt(12345, 0, sep=True) == "12,345"


def test_split_table_sets_one_tabular_per_parameter_and_keeps_the_csv():
    df = pd.DataFrame({"Parameter": ["$K$"] * 4 + [r"$\Delta$"] * 2, "Value": [1, 1, 3, 3, 16, 16], "Modality": ["CT", "MRI"] * 3,
                       "PSNR (dB)": [43.38, 45.92, 43.39, 45.93, 50.87, 52.89], "Margin": [-0.2, 0.1, 0.0, 0.3, -0.1, 0.2]})
    old = MF.TAB
    MF.TAB = tempfile.mkdtemp(prefix="cmpb_labels_")
    try:
        MF.table_split(df, "tab_two", "Caption.", by="Parameter", first="Value", digits={"Value": 0, "PSNR (dB)": 2, "Margin": 1},
                       head=MF.headings(df.columns, keep=("Parameter", "Value", "Modality")), colspec="rlcc", tabcolsep=4)
        tex = open(os.path.join(MF.TAB, "tab_two.tex"), encoding="utf-8").read()
        rows = list(csv.reader(open(os.path.join(MF.TAB, "tab_two.csv"), encoding="utf-8")))
    finally:
        MF.TAB = old
    assert tex.count(r"\begin{tabular}[t]{rlcc}") == 2 and tex.count(r"\end{tabular}") == 2      # two tabulars, side by side
    assert tex.count(r"\caption{") == 1 and tex.count(r"\label{tab:two}") == 1 and tex.count(r"\resizebox{\textwidth}{!}{%") == 1
    assert tex.split("\n")[1:5] == [r"\begin{table*}[!t]", r"\centering", r"\color{blue}", r"\small"]     # head of every table file
    assert "$K$ & Modality & " in tex and r"$\Delta$ & Modality & " in tex and "Parameter" not in tex    # parameter as heading
    assert tex.count(r"\addlinespace") == 1 and "1 & CT & 43.38 & $-0.2$" in tex and "16 & MRI & 52.89 & 0.2" in tex
    assert rows[0] == list(df.columns) and len(rows) == 7 and rows[1] == ["$K$", "1", "CT", "43.38", "-0.2"]   # long format kept


def test_examples_are_picked_by_position_never_by_hand():
    names = ["Ultrasound_%d" % i for i in range(6, 51)]                                  # the 45 added images of one modality
    assert MF.pick_evenly(names, 8) == ["Ultrasound_%d" % i for i in (6, 11, 17, 22, 28, 34, 39, 45)]
    assert MF.pick_evenly(list(range(46)), 8) == [0, 5, 11, 17, 23, 28, 34, 40] and len(set(MF.pick_evenly(list(range(47)), 8))) == 8
    assert MF.pick_evenly(["a", "b"], 8) == ["a", "b"] and MF.pick_evenly([], 8) == []       # short lists are taken whole
    assert (MF.EXAMPLE_COLUMNS * MF.EXAMPLE_TILE, 6 * MF.EXAMPLE_TILE) == (2560, 1920) and MF.EXAMPLE_QUALITY >= 95


def test_source_of_the_first_ultrasound_images_changes_source_cells_only():
    import importlib.util
    from cmpb import dataset as D
    spec = importlib.util.spec_from_file_location("set_ultrasound_source", os.path.join(ROOT, "tools", "set_ultrasound_source.py"))
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    with tempfile.TemporaryDirectory() as tmp:
        data, res = os.path.join(tmp, "data"), os.path.join(tmp, "results")
        e0 = os.path.join(res, "e0_prepare")
        os.makedirs(e0)
        rows = [{"name": n, "modality": "Ultrasound", "dataset": S.BEFORE, "url": "https://ultrasound-open-access.nidusai.ca",
                 "licence": "CC BY 4.0", "transform": "first submission (512 x 512)", "sha1": s, "added": "first submission"}
                for n, (_, s) in S.SOURCE.items()]
        rows.append({"name": "Ultrasound_6", "modality": "Ultrasound", "dataset": "CAMUS", "original_file": "patient0499_4CH_ED.png",
                     "transform": "square padding, 512 x 512", "sha1": "0" * 40, "added": "2026-11-22"})
        D.write_rows(D.manifest_path(data), rows, D.MANIFEST_FIELDS)
        pd.DataFrame({"name": [r["name"] for r in rows], "modality": "Ultrasound", "roi_fraction": [0.5109, 0.6295, 0.6279, 0.6807, 0.7678, 0.55],
                      "dataset": [r["dataset"] for r in rows]}).to_csv(os.path.join(e0, "dataset_table.csv"), index=False)
        pd.DataFrame({"images": [6, 6], "sources": ["CAMUS; " + S.BEFORE, ""]},
                     index=pd.Index(["Ultrasound", "All"], name="modality")).to_csv(os.path.join(e0, "table_dataset_summary.csv"))
        pd.DataFrame([{"modality": "Ultrasound", "image_a": "Ultrasound_1", "image_b": "Ultrasound_2", "share": 0.0113, "dataset_a": S.BEFORE,
                       "original_a": "", "dataset_b": S.BEFORE, "original_b": ""},
                      {"modality": "Ultrasound", "image_a": "Ultrasound_5", "image_b": "Ultrasound_6", "share": 0.006, "dataset_a": S.BEFORE,
                       "original_a": "", "dataset_b": "CAMUS", "original_b": "patient0499_4CH_ED.png"}]).to_csv(
            os.path.join(e0, "table_pair_check.csv"), index=False)
        steps = S.plan(data, res)
        assert [len(cells) for _, _, _, cells in steps] == [20, 5, 1, 6]          # licence was right already: four cells a row
        for path, _, after, _ in steps:
            with open(path, "wb") as f:
                f.write(after)
        man = {r["name"]: r for r in D.read_rows(D.manifest_path(data))}
        assert man["Ultrasound_4"]["dataset"] == S.DATASET and man["Ultrasound_4"]["original_file"] == "Filtered Data/Photos_12_Vascular/[3].jpg"
        assert man["Ultrasound_4"]["citation_key"] == "Yang2025" and man["Ultrasound_4"]["transform"] == "first submission (512 x 512)"
        assert man["Ultrasound_6"]["dataset"] == "CAMUS" and man["Ultrasound_6"]["sha1"] == "0" * 40
        table = pd.read_csv(os.path.join(e0, "dataset_table.csv"))
        assert list(table["roi_fraction"]) == [0.5109, 0.6295, 0.6279, 0.6807, 0.7678, 0.55] and list(table["dataset"]) == [S.DATASET] * 5 + ["CAMUS"]
        summ = pd.read_csv(os.path.join(e0, "table_dataset_summary.csv"), index_col=0)
        assert summ.loc["Ultrasound", "sources"] == S.DATASET + "; CAMUS" and summ.loc["Ultrasound", "images"] == 6
        assert all(not cells for _, _, _, cells in S.plan(data, res))               # a second run finds nothing to change
        rows[0]["sha1"] = "1" * 40                                                   # another image under the same name: stop
        D.write_rows(D.manifest_path(data), rows, D.MANIFEST_FIELDS)
        try:
            S.plan(data, res)
            raise AssertionError("an unknown image was accepted")
        except S.Stop:
            pass


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok  ", n)
    print("%d tests passed" % len(tests))
