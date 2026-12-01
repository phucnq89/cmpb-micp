#!/usr/bin/env python3
"""Check that a re-run of experiments/make_figures.py changed labels only.

A change of labels, captions or layout (experiments/make_figures.py) must leave every number
as it was.  This tool takes a snapshot of results/ before the re-run and compares afterwards:

    python tools/check_labels.py snapshot     # before:  md5 of every file, copy of the tables and figures
    python -m experiments.make_figures
    python tools/check_labels.py verify       # after

verify tests four things and ends with exit code 1 when one of them fails:

  1. every file of the experiment folders results/e*/ has the md5 of the snapshot;
  2. every results/tables/*.csv has the rows of the snapshot, and the numeric cells of each row
     are still there, in the same order (columns may have been added, renamed or removed only
     together with their numbers being reported below);
  3. no label or caption of results/tables/ and of figures_index.csv uses British spelling, an
     internal code of the project or a variable name (list WORDS below; file names and \\label
     keep "colour"), and none writes a unit or an operator as plain text ("5 deg", "0.5x", "3x3",
     "99.9 %", a negative number outside math mode; list TYPOGRAPHY below);
  4. the cells of tab_baselines.tex equal the values of
     results/e8_baselines/table_baselines_groups.csv, formatted independently of make_figures.

It also lists which tables and figures changed.  Options: --results DIR (default results/ of
the repository), --snapshot DIR (default _to_delete/labels_snapshot), --labels (print every
text cell and heading that changed, old -> new), --allow FILES (files of results/e*/ that the
package announces as changed, separated by commas: test 1 lists them and fails only for a
file that is not announced; tools/set_ultrasound_source.py reports their cells).

A snapshot is never overwritten.  A second round of label changes therefore takes its own
snapshot, with the same folder given to both commands:

    python tools/check_labels.py snapshot --snapshot _to_delete/labels_snapshot_2
    python -m experiments.make_figures
    python tools/check_labels.py verify --labels --snapshot _to_delete/labels_snapshot_2
"""
import argparse
import csv
import hashlib
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORDS = ["colour", "isation", "normalis", "quantis", "binaris", "localis", "equalis", "synchronis", "summaris", "optimise", "minimis",
         "maximis", "characterise", "generalis", "visualis", "utilis", "analyse", "centre", "grey", "behaviour", "neighbour", "favour",
         "labell", "modell", "VER-1", "E0 to E3", "corr share", "roi mask png", "path1 watermark", "path2 payload", "share balance",
         "hd between", "wm ones", "zero watermark", "registration template", "min rep.", "n_{low}", "first submission",
         "the reviewer"]
# Units and operators written as plain text.  The last pattern holds for LaTeX files only:
# a negative number of a cell that is not in math mode is printed with a hyphen.
TYPOGRAPHY = [("deg", re.compile(r"\d ?deg\b")), ("x between numbers", re.compile(r"\d ?x ?\d")), ("factor as 0.5x", re.compile(r"\dx(?![\w$])")),
              ("space before %", re.compile(r"\d \\?%"))]
TEXT_MINUS = ("negative number outside math mode", re.compile(r"(?:^|& )-\d"))
EXPERIMENT = re.compile(r"^e\d")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree(results):
    out = {}
    for d, _, files in os.walk(results):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, results).replace(os.sep, "/")] = md5(p)
    return out


def snapshot(results, snap):
    if os.path.exists(snap):
        raise SystemExit("the snapshot folder exists already: %s\nMove it away first; a snapshot is never overwritten." % snap)
    os.makedirs(snap)
    t = tree(results)
    with open(os.path.join(snap, "md5.txt"), "w") as f:
        f.write("".join("%s  %s\n" % (t[k], k) for k in sorted(t)))
    for sub in ("tables", "figures"):
        if os.path.isdir(os.path.join(results, sub)):
            shutil.copytree(os.path.join(results, sub), os.path.join(snap, sub))
    for name in ("git_commit.txt",):
        if os.path.exists(os.path.join(results, name)):
            shutil.copy(os.path.join(results, name), os.path.join(snap, name))
    print("snapshot of %d files written to %s" % (len(t), snap))
    return 0


def is_number(cell):
    try:
        float(cell)
        return cell.strip() != ""
    except ValueError:
        return False


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def compare_csv(old, new):
    """(problems, changed text cells) of one table."""
    a, b = read_csv(old), read_csv(new)
    problems, labels = [], []
    if len(a) != len(b):
        return ["%d rows before, %d rows after" % (len(a) - 1, len(b) - 1)], labels
    if a[0] != b[0]:
        gone, came = [h for h in a[0] if h not in b[0]], [h for h in b[0] if h not in a[0]]
        labels.append(("headings", "; ".join(gone), "; ".join(came)))
    for i, (ra, rb) in enumerate(zip(a[1:], b[1:]), 1):
        na, nb = [float(c) for c in ra if is_number(c)], [float(c) for c in rb if is_number(c)]
        k = 0
        for v in nb:                                           # the old numbers must be a subsequence of the new ones
            if k < len(na) and (v == na[k] or (v != v and na[k] != na[k])):
                k += 1
        if k < len(na):
            problems.append("row %d: number %r of the snapshot is missing (row before: %s | after: %s)" % (i, na[k], ra, rb))
        ta, tb = [c for c in ra if not is_number(c)], [c for c in rb if not is_number(c)]
        for x, y in zip(ta, tb):
            if x != y:
                labels.append(("row %d" % i, x, y))
        if len(nb) > len(na):
            labels.append(("row %d" % i, "", "%d new number(s)" % (len(nb) - len(na))))
    return problems, labels


def scan_words(results):
    hits = []
    tabs = os.path.join(results, "tables")
    files = [os.path.join(tabs, f) for f in sorted(os.listdir(tabs)) if f.endswith((".tex", ".csv"))]
    idx = os.path.join(results, "figures", "figures_index.csv")
    for p in files + ([idx] if os.path.exists(idx) else []):
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            if line.startswith("\\label{") or line.startswith("% generated"):
                continue
            text = re.sub(r"\b(tab|table|fig)_\w+", "", line)        # names of files keep their spelling
            for w in WORDS:
                if w.lower() in text.lower():
                    hits.append("%s:%d: '%s' in: %s" % (os.path.relpath(p, results), n, w, line.strip()[:110]))
            for w, pattern in TYPOGRAPHY + ([TEXT_MINUS] if p.endswith(".tex") else []):
                if pattern.search(text):
                    hits.append("%s:%d: %s in: %s" % (os.path.relpath(p, results), n, w, line.strip()[:110]))
    return hits


def baseline_cells(results):
    """Rows of tab_baselines.tex against table_baselines_groups.csv (four digits; two for PSNR, EER and the share)."""
    src = os.path.join(results, "e8_baselines", "table_baselines_groups.csv")
    tex = os.path.join(results, "tables", "tab_baselines.tex")
    if not (os.path.exists(src) and os.path.exists(tex)):
        return [], ["tab_baselines: not checked (file missing)"]
    rows = [r for r in csv.DictReader(open(src, encoding="utf-8"))]
    body = [l[:-2].strip() for l in open(tex, encoding="utf-8").read().split("\n") if l.rstrip().endswith("\\\\")][1:]
    spec = [("psnr", 2, 1), ("nc_conventional", 4, 1), ("ber_conventional", 4, 1), ("nc_geometric", 4, 1), ("ber_geometric", 4, 1),
            ("nc_compound", 4, 1), ("ber_compound", 4, 1), ("nc_all", 4, 1), ("imp_nc_max", 4, 1), ("imp_share_nc_above_0_9", 2, 100),
            ("eer", 2, 100), ("auc", 4, 1)]
    problems, notes = [], []
    if len(rows) != len(body):
        return ["tab_baselines: %d rows in the table, %d in the CSV file of E8" % (len(body), len(rows))], notes
    for r, line in zip(rows, body):
        cells = [c.strip() for c in line.split(" & ")]
        want = ["--" if r[k] in ("", "nan") else ("%." + str(nd) + "f") % (f * float(r[k])) for k, nd, f in spec]
        got = cells[-len(want):] if len(cells) >= len(want) + 2 else cells[-(len(want) - 1):]
        if len(got) < len(want):                               # the table has no column for the share of impostor trials
            want = [w for (k, _, _), w in zip(spec, want) if k != "imp_share_nc_above_0_9"]
        if got != want:
            problems.append("tab_baselines, row %s:\n      table  %s\n      E8     %s" % (r["method"], got, want))
        notes.append("%-13s %s" % (r["method"], "  ".join(got)))
    return problems, notes


def verify(results, snap, show_labels, allow=()):
    if not os.path.exists(os.path.join(snap, "md5.txt")):
        raise SystemExit("no snapshot in %s: run 'python tools/check_labels.py snapshot' before make_figures" % snap)
    old = dict(reversed(l.rstrip("\n").split("  ", 1)) for l in open(os.path.join(snap, "md5.txt")))
    new = tree(results)
    fails = 0
    # 1. experiment folders
    exp_old = {k: v for k, v in old.items() if EXPERIMENT.match(k)}
    exp_new = {k: v for k, v in new.items() if EXPERIMENT.match(k)}
    diff = sorted(k for k in set(exp_old) | set(exp_new) if exp_old.get(k) != exp_new.get(k))
    surprise = [k for k in diff if k not in allow]
    print("1. experiment folders results/e*/: %d files before, %d after, %d different%s"
          % (len(exp_old), len(exp_new), len(diff), (", %d of them announced, %d not announced" % (len(diff) - len(surprise), len(surprise))) if allow else ""))
    for k in (surprise + [k for k in diff if k in allow])[:20]:
        print("     %s: %s%s" % ("changed" if k in exp_old and k in exp_new else ("missing" if k in exp_old else "new"), k,
                               " (announced)" if k in allow else ""))
    for k in sorted(set(allow) - set(diff)):
        print("     announced but identical: %s" % k)
    fails += bool(surprise)
    # 2. numbers of the tables
    tabs_old, tabs_new = os.path.join(snap, "tables"), os.path.join(results, "tables")
    names = sorted(f for f in os.listdir(tabs_old) if f.endswith(".csv"))
    bad, all_labels, changed_csv = 0, [], 0
    for f in names:
        if not os.path.exists(os.path.join(tabs_new, f)):
            print("     %s: missing after the re-run" % f)
            bad += 1
            continue
        problems, labels = compare_csv(os.path.join(tabs_old, f), os.path.join(tabs_new, f))
        changed_csv += bool(labels)
        all_labels += [(f,) + l for l in labels]
        for msg in problems[:5]:
            print("     %s: %s" % (f, msg))
        bad += bool(problems)
    extra = sorted(f for f in os.listdir(tabs_new) if f.endswith(".csv") and f not in names)
    print("2. results/tables/*.csv: %d tables, %d with new labels or columns, %d with a changed or missing number%s"
          % (len(names), changed_csv, bad, ("; new tables: " + ", ".join(extra)) if extra else ""))
    fails += bool(bad)
    # 3. wording
    hits = scan_words(results)
    print("3. spelling, internal codes and variable names in labels and captions: %d hit(s)" % len(hits))
    for h in hits[:30]:
        print("     " + h)
    fails += bool(hits)
    # 4. baseline table
    problems, notes = baseline_cells(results)
    print("4. tab_baselines against e8_baselines/table_baselines_groups.csv: %s" % ("%d row(s) differ" % len(problems) if problems else "equal"))
    for msg in problems + notes:
        print("     " + msg)
    fails += bool(problems)
    # summary of the files written by make_figures
    for sub, ext in (("tables", ".tex"), ("tables", ".csv"), ("figures", ".png"), ("figures", ".pdf")):
        keys = sorted(k for k in set(old) | set(new) if k.startswith(sub + "/") and k.endswith(ext) and "/data/" not in k)
        same = [k for k in keys if old.get(k) == new.get(k)]
        diff = [k for k in keys if k not in same]
        short = lambda ks: ", ".join(os.path.basename(k)[:-len(ext)] for k in ks)       # the shorter of the two lists is printed
        names = (" (identical: " + short(same) + ")") if 0 < len(same) <= min(12, len(diff)) else \
            (" (changed: " + short(diff) + ")") if 0 < len(diff) <= 16 and len(same) else ""
        print("   %s/*%s: %d files, %d identical, %d changed%s" % (sub, ext, len(keys), len(same), len(diff), names))
    # every other file that differs, also a new file and a file of figures/ that is neither PNG nor PDF
    listed = lambda k: (k.startswith("tables/") and k.endswith((".tex", ".csv"))) or \
        (k.startswith("figures/") and k.endswith((".png", ".pdf")) and "/data/" not in k)
    other = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k) and not EXPERIMENT.match(k) and not listed(k))
    print("   other files of results/ that differ: %s" % (", ".join(k + ("" if k in old else " (new)") for k in other) or "none"))
    if show_labels:
        print("changed text cells and headings (table, place, before -> after):")
        seen = set()
        for f, where, x, y in all_labels:
            if (f, x, y) not in seen:
                seen.add((f, x, y))
                print("   %s | %s | %s -> %s" % (f[:-4], where, x, y))
    print("RESULT: %s" % ("all four checks passed" if not fails else "%d check(s) FAILED" % fails))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["snapshot", "verify"])
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--snapshot", default=os.path.join(ROOT, "_to_delete", "labels_snapshot"))
    p.add_argument("--labels", action="store_true")
    p.add_argument("--allow", default="", help="files of results/e*/ announced as changed, separated by commas")
    a = p.parse_args()
    allow = tuple(k.strip() for k in a.allow.split(",") if k.strip())
    return snapshot(a.results, a.snapshot) if a.action == "snapshot" else verify(a.results, a.snapshot, a.labels, allow)


if __name__ == "__main__":
    sys.exit(main())
