#!/usr/bin/env python3
"""Check that every table of results/tables/ fits on a page of the manuscript.

The manuscript uses the class elsarticle with the options final, 5p, times, twocolumn: the text is
522 pt wide and 682 pt high.  A table (table*) must not be wider than the text, and the whole
float (caption and tabular, as printed) must not be higher than the text.

    python tools/check_table_size.py                      # results/tables of the repository
    python tools/check_table_size.py --tables DIR --work DIR --csv sizes.csv

The tool compiles all tab_*.tex in one test document (pdflatex is needed) and measures, for each
table, the natural width of its tabular material (before \\resizebox) and the height of the
float.  It uses elsarticle.cls when it is installed.  Otherwise the class is emulated (article
10pt, Times metrics, the same text width and height); the first line of the output says which.
Exit code 1 when a table is too wide or too high, or when LaTeX reports an error.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXTWIDTH, TEXTHEIGHT = 522.0, 682.0


def document(tabs, names, elsarticle):
    head = [r"\documentclass[final,5p,times,twocolumn,numbers]{elsarticle}"] if elsarticle else \
        [r"\documentclass[10pt,twocolumn]{article}", r"\usepackage{mathptmx}", r"\usepackage[T1]{fontenc}",
         r"\setlength{\textwidth}{522pt}", r"\setlength{\columnsep}{18pt}", r"\setlength{\oddsidemargin}{-40pt}",
         r"\setlength{\evensidemargin}{-40pt}", r"\setlength{\textheight}{682pt}", r"\setlength{\topmargin}{-60pt}"]
    doc = head + [r"\usepackage{amssymb,amsmath,booktabs,graphicx,xcolor,array,makecell}", r"\begin{document}",
                  r"\newbox\tb \newbox\fb", r"\makeatletter",
                  # the float as a box of the text width: caption and tabular, as they are printed
                  r"\newcommand\measurefloat[2]{\begingroup",
                  r"  \renewenvironment{table*}[1][]{\global\setbox\fb\vbox\bgroup\hsize=\textwidth \linewidth=\textwidth",
                  r"    \columnwidth=\textwidth \def\@captype{table}}{\par\egroup}%",
                  r"  \input{#2}\typeout{FLOATHT #1 \the\dimexpr\ht\fb+\dp\fb\relax}\endgroup}", r"\makeatother"]
    for n in names:
        path = os.path.join(tabs, n).replace(os.sep, "/")
        src = open(path + ".tex", encoding="utf-8").read()
        m = re.search(r"\\begin\{tabular\}.*\\end\{tabular\}", src, re.S)       # all tabulars and what stands between them
        size = "\\small" if "\\small" in src else ""
        t = re.search(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", src)
        size += " " + t.group(0) if t else ""
        doc += [r"\setbox\tb\hbox{%s %s}" % (size, m.group(0)), r"\typeout{NATWIDTH %s \the\wd\tb}" % n,
                r"\measurefloat{%s}{%s}" % (n, path), r"\typeout{REALFLOAT %s}" % n, r"\input{%s}" % path, r"\clearpage"]
    return "\n".join(doc + [r"\end{document}"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", default=os.path.join(ROOT, "results", "tables"))
    p.add_argument("--work", default=None, help="folder of the test document (default: a temporary folder)")
    p.add_argument("--csv", default=None, help="write the sizes to this CSV file")
    a = p.parse_args()
    if shutil.which("pdflatex") is None:
        print("pdflatex is not installed on this machine: the sizes cannot be measured here")
        return 2
    tabs = os.path.abspath(a.tables)
    work = a.work or tempfile.mkdtemp(prefix="cmpb_tables_")
    os.makedirs(work, exist_ok=True)
    names = sorted(f[:-4] for f in os.listdir(tabs) if f.startswith("tab_") and f.endswith(".tex"))
    els = subprocess.run(["kpsewhich", "elsarticle.cls"], capture_output=True, text=True).stdout.strip() != ""
    with open(os.path.join(work, "alltables.tex"), "w", encoding="utf-8") as f:
        f.write(document(tabs, names, els))
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "alltables.tex"], cwd=work, capture_output=True,
                       text=True, errors="replace")
    log = open(os.path.join(work, "alltables.log"), encoding="utf-8", errors="replace").read()
    widths = {m.group(1): float(m.group(2)) for m in re.finditer(r"NATWIDTH (\S+) ([0-9.]+)pt", log)}
    heights = {m.group(1): float(m.group(2)) for m in re.finditer(r"FLOATHT (\S+) ([0-9.]+)pt", log)}
    errors = re.findall(r"^! .*$", log, re.M)
    over = re.findall(r"^Overfull \\hbox \(([0-9.]+)pt too wide\).*$", log, re.M)
    too_large = {}
    for chunk in log.split("REALFLOAT ")[1:]:
        m = re.search(r"Float too large for page by ([0-9.]+)pt", chunk)
        if m:
            too_large[chunk.split()[0]] = float(m.group(1))
    print("class: %s; pdflatex exit %d; tables %d; errors %d; overfull boxes %d; floats too large for the page: %d" % (
        "elsarticle" if els else "article emulation (text 522 x 682 pt)", r.returncode, len(names), len(errors), len(over), len(too_large)))
    for e in errors[:10]:
        print("   " + e)
    print("%-32s %8s %7s %-15s %8s %s" % ("table", "natural", "resize", "width", "height", "note"))
    bad, rows = 0, []
    for n in names:
        rs = "\\resizebox" in open(os.path.join(tabs, n + ".tex"), encoding="utf-8").read()
        w, h = widths.get(n, float("nan")), heights.get(n, float("nan"))
        wnote, note = ("scaled by %.2f" % (TEXTWIDTH / w) if rs else ""), []
        if not rs and not w <= TEXTWIDTH:
            wnote = "TOO WIDE %.0f pt" % (w - TEXTWIDTH)
            bad += 1
        if not h <= TEXTHEIGHT:
            note.append("TOO HIGH by %.0f pt" % (h - TEXTHEIGHT))
            bad += 1
        if n in too_large:
            note.append("LaTeX: float too large by %.0f pt" % too_large[n])
        print("%-32s %8.1f %7s %-15s %8.1f %s" % (n, w, "yes" if rs else "no", wnote, h, "; ".join(note)))
        rows.append((n, w, rs, TEXTWIDTH / w if rs else 1.0, h))
    plain = [q for q in rows if not q[2]]
    print("largest width without scaling: %.1f pt (%s); largest height: %.1f pt (%s)" % (
        max(q[1] for q in plain) if plain else 0.0, max(plain, key=lambda q: q[1])[0] if plain else "-",
        max(q[4] for q in rows), max(rows, key=lambda q: q[4])[0]))
    fail = bool(bad or errors or r.returncode or too_large or over)
    print("RESULT: %s" % ("%d tables within %g x %g pt" % (len(rows), TEXTWIDTH, TEXTHEIGHT) if not fail else
                          "FAILED (%d table(s) too wide or too high, %d LaTeX error(s), %d overfull box(es))" % (bad, len(errors), len(over))))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("table,natural_width_pt,resizebox,scale,height_pt\n")
            f.write("".join("%s,%.1f,%s,%.3f,%.1f\n" % (n, w, "yes" if rs else "no", sc, h) for n, w, rs, sc, h in rows))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
