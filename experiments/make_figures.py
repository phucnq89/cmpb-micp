"""Figures and LaTeX tables of the revised manuscript, generated from the stored results.

Every figure is written as PDF and PNG to results/figures/ together with the numbers it
shows (results/figures/data/<figure>.csv); every table is written as CSV and as a LaTeX
snippet to results/tables/.  Nothing is typed in by hand: re-running the experiments and
then this script regenerates all numbers of the experimental section.

The figures use one fixed categorical colour order (validated for colour-vision
deficiencies), distinct markers per series, a legend whenever two or more series are shown,
one y-axis per panel and light solid grid lines.

Labels and captions are part of the manuscript: they use its notation (Table of symbols), its
names of the modalities and American spelling.  The CSV files of the experiments keep their
internal codes; the display names are assigned here (MODALITY_LABEL, GROUP_LABEL, METHOD_LABEL,
roi_origin, LEAKAGE_LABEL, ...).  Changing a label never changes a number: the CSV file written
next to every table holds the same values as before, with the new labels.  Units and operators
(degree, times, minus) are set in math mode in the tables (units(), _fmt()) and as Unicode
characters in the figures.

Usage:  python -m experiments.make_figures [--only NAME ...]
"""
import argparse
import json
import os
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap      # noqa: E402

from experiments import common as X, e2_robustness as E2      # noqa: E402
from cmpb import attacks, chaos, config as C, integrity as integ, metrics, scheme, tamper      # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]     # fixed categorical order
MARKERS = ["o", "s", "^", "D", "v"]
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3de", "#a8a79f"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
FIG = os.path.join(X.RESULTS, "figures")
TAB = os.path.join(X.RESULTS, "tables")
INDEX = []

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5.5, "lines.markeredgecolor": "white",
    "lines.markeredgewidth": 0.9, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight"})


# ---------------------------------------------------------------- display names
MODALITY_LABEL = {"Skin": "Dermoscopy", "Xray": "Chest radiography"}          # codes of the dataset -> names of the manuscript
GROUP_LABEL = {"none": "None", "conventional": "Conventional", "geometric": "Geometric", "compound": "Compound", "all": "All"}
OWN_AUTH = ("Own.: accepted at the ownership level ($S_w \\geq \\tau_w$); Auth.: accepted at the dual-path level "
            "($S_w \\geq \\tau_w$ and $S_{\\mathrm{final}} \\geq \\tau_{\\mathrm{final}}$).")
NUMBER_WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def modality(name):
    """Display name of a modality code or of an image name: 'Xray' -> 'Chest radiography', 'Skin_1' -> 'Dermoscopy 1'."""
    code, _, rest = str(name).partition("_")
    return MODALITY_LABEL.get(code, code) + (" " + rest if rest else "")


def word(n):
    return NUMBER_WORD[n] if 0 <= n < len(NUMBER_WORD) else "%d" % n


def thousands(n):
    return "{:,}".format(int(n))


def plain(text):
    """A table label (LaTeX) as plain text for a figure: typographic en dash instead of '--'."""
    return text.replace("--", "\u2013")


def units(text):
    """Units and operators of a setting in LaTeX math: '+5 deg' -> '$+5^{\\circ}$', '0.5x' -> '$0.5\\times$',
    '3x3' and '256 x 256' -> '$3 \\times 3$' and '$256 \\times 256$'.  Text without such a unit is returned unchanged.
    The experiments store the settings as plain text (cmpb/attacks.py); the tables use the notation of the manuscript."""
    if not isinstance(text, str):                               # an empty cell (NaN) stays what it is
        return text
    out = re.sub(r"([+-]?\d+(?:\.\d+)?) deg\b", r"$\1^{\\circ}$", text)
    out = re.sub(r"\b(\d+) ?x ?(\d+)\b", r"$\1 \\times \2$", out)
    out = re.sub(r"\b(\d+(?:\.\d+)?)x(?![\w$])", r"$\1\\times$", out)
    return out


def compound_setting(text):
    """Setting of a compound attack: '(Var = 0.10, 3x3)' -> '(variance 0.10, $3 \\times 3$)', '(Q = 70, 10 deg)' ->
    '(QF 70, $10^{\\circ}$)'.  QF is the abbreviation of the manuscript for the JPEG quality factor."""
    return units(re.sub(r"\bQ = ", "QF ", re.sub(r"\bVar = ", "variance ", text))) if isinstance(text, str) else text


def regeneration_label(text):
    """Label of a regeneration surrogate: 'Down/up-sampling (0.75x)' -> 'Down/up-sampling ($0.75\\times$)',
    '... + JPEG 70' -> '... + JPEG (QF 70)'."""
    return units(re.sub(r"\bJPEG (\d+)\b", r"JPEG (QF \1)", text)) if isinstance(text, str) else text


def whole(v):
    """A parameter value without a trailing '.0': 9.0 -> '9', 0.5 -> '0.5'."""
    if v is None or v != v:
        return "--"
    return "%d" % v if float(v).is_integer() else "%g" % v


def res(exp, name=None):
    return os.path.join(X.RESULTS, exp, name or exp + ".csv")


def load(exp, name=None):
    return pd.read_csv(res(exp, name))


def save(fig, name, data=None, note=""):
    os.makedirs(os.path.join(FIG, "data"), exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    if data is not None:
        data.to_csv(os.path.join(FIG, "data", name + ".csv"), index=False)
    INDEX.append({"kind": "figure", "name": name, "note": note})


def _tex(text):
    """Escape plain text for LaTeX.  A string that already contains LaTeX markup is kept, apart from a percent sign that
    is not escaped yet (a setting such as '($0.5\\times$, 5%)')."""
    if "$" in text or "\\" in text:
        return re.sub(r"(?<!\\)%", r"\\%", text)
    return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def _fmt(v, nd, sep=False):
    """One cell.  sep: thousands separator for counts (also for a count that opens a text cell such as '1521 (4.49)').
    A negative number is set in math mode, so that it is printed with a minus sign and not with a hyphen."""
    if isinstance(v, str):
        return _tex(re.sub(r"^\d{4,}(?= \(|$)", lambda m: thousands(m.group(0)), v) if sep else v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, float) and np.isinf(v):
        return r"$\infty$"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)) or nd == 0:
        s = thousands(round(float(v))) if sep else "%d" % int(round(float(v)))
    else:
        s = ("%." + str(nd) + "f") % float(v)
    if not s.startswith("-"):
        return s
    return "$-$" + s[1:] if "," in s else "$%s$" % s            # a thousands separator stays outside math mode


def stack(*parts, align="c"):
    """Several lines in one cell of a LaTeX table (package makecell, loaded by the manuscript)."""
    parts = [_tex(str(q)) for q in parts if str(q) != ""]
    return parts[0] if len(parts) == 1 else r"\makecell%s{%s}" % ("" if align == "c" else "[%s]" % align, r"\\".join(parts))


def table(df, name, caption, digits=3, note="", tex_drop=(), sep=(), colspec=None, head=None, cells=None, tabcolsep=None):
    """Write a table as CSV and as a LaTeX (booktabs) snippet.  digits: int or {column: int}.
    The CSV file always holds every column under its plain name.  The other arguments concern the LaTeX table only:
    tex_drop: columns that are left out;  sep: columns of counts printed with a thousands separator;
    colspec: column specification of the tabular (default: first column left, the others centred);
    head: {column: LaTeX text of its heading}, e.g. a heading on two lines made with stack();
    cells: {column: function that renders one value as LaTeX};  tabcolsep: column separation in pt (default of the class
    when None), set for wide tables so that the scaling to the text width stays moderate."""
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, name + ".csv"), index=False)
    cols = [c for c in df.columns if c not in tex_drop]
    lines = _float_head(name, caption, tabcolsep)
    wide = len(cols) > 8                                       # wide tables are scaled to the text width (graphicx)
    if wide:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines += _tabular(df, cols, digits, sep, colspec, head, cells)
    lines[-1] += "}" if wide else ""
    lines += [r"\end{table*}", ""]
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    INDEX.append({"kind": "table", "name": name, "note": note})


def _float_head(name, caption, tabcolsep=None):
    """First lines of every table file: the float, its colour and size, the caption and the label."""
    lines = ["% generated by experiments/make_figures.py - do not edit by hand",
             r"\begin{table*}[!t]", r"\centering", r"\color{blue}", r"\small", r"\caption{%s}" % caption,
             r"\label{tab:%s}" % name.replace("tab_", "", 1)]
    return lines + ([r"\setlength{\tabcolsep}{%gpt}" % tabcolsep] if tabcolsep is not None else [])


def _tabular(df, cols, digits=3, sep=(), colspec=None, head=None, cells=None, pos="", block=None):
    """Lines of one tabular.  pos: '[t]' for tabulars set side by side;  block: column whose change of value opens a new
    block of rows (a small vertical space, booktabs)."""
    nd = (lambda c: digits.get(c, 3)) if isinstance(digits, dict) else (lambda c: digits)
    head, cells = head or {}, cells or {}
    lines = [r"\begin{tabular}%s{%s}" % (pos, colspec or "l" + "c" * (len(cols) - 1)), r"\toprule",
             " & ".join(head.get(c, _tex(str(c))) for c in cols) + r" \\", r"\midrule"]
    last = None
    for _, row in df.iterrows():
        if block is not None and last is not None and row[block] != last:
            lines.append(r"\addlinespace")
        last = row[block] if block is not None else None
        lines.append(" & ".join(cells[c](row[c]) if c in cells else _fmt(row[c], nd(c), c in sep) for c in cols) + r" \\")
    return lines + [r"\bottomrule", r"\end{tabular}"]


def table_split(df, name, caption, by, first, digits=3, note="", head=None, cells=None, colspec=None, tabcolsep=None, gap="2em"):
    """A long table as several tabulars side by side in one table* (one caption, one label), so that it fits on a page.
    by: column whose values define the tabulars (in their order of appearance);  first: the column that follows it.  In the
    LaTeX table the column `by` is left out and its value becomes the heading of the column `first`, whose values open the
    blocks of rows.  The CSV file keeps the long format with every column, as written by table()."""
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, name + ".csv"), index=False)
    cols = [c for c in df.columns if c != by]
    lines = _float_head(name, caption, tabcolsep) + [r"\resizebox{\textwidth}{!}{%"]
    parts = list(dict.fromkeys(df[by]))
    for i, p in enumerate(parts):
        lines += _tabular(df[df[by] == p], cols, digits, (), colspec, dict(head or {}, **{first: _tex(str(p))}), cells, "[t]", first)
        lines[-1] += "%" if i < len(parts) - 1 else "}"
        if i < len(parts) - 1:
            lines.append(r"\hspace{%s}%%" % gap)
    lines += [r"\end{table*}", ""]
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    INDEX.append({"kind": "table", "name": name, "note": note})


def legend(fig, handles, labels, ncol=None, y=1.0):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels), handlelength=2.2,
               columnspacing=1.6)


def line(ax, x, y, k, label=None, **kw):
    return ax.plot(x, y, color=SERIES[k], marker=MARKERS[k], label=label, **kw)[0]


# ---------------------------------------------------------------- attack families with an ordered strength
FAMILIES = [("Gaussian noise", "gauss_", "variance"), ("Salt & pepper noise", "sp_", "density"), ("Speckle noise", "speckle_", "variance"),
            ("JPEG compression", "jpeg_", "quality factor"), ("Rotation", "rot_", "angle (\u00b0)"),
            ("Scaling", "scale_", "factor"), ("Translation", "trans_", "shift / width"),
            ("Cropping", "crop_", "removed border"), ("Clipping (X)", "clipx_", "blanked share"),
            ("Clipping (Y)", "clipy_", "blanked share")]


def strength_ticks(ax, values):
    xs = np.arange(len(values))
    ax.set_xticks(xs)
    ax.set_xticklabels(["%g" % v for v in values], rotation=45 if len(values) > 4 else 0, fontsize=6.5 if len(values) > 4 else 7.5)
    return xs


def strength(name, prefix):
    if not name.startswith(prefix) or "+" in name:
        return None
    try:
        return abs(float(name[len(prefix):]))
    except ValueError:
        return None


def family_curves(df, value_cols, by=None):
    """Mean of value_cols per (family, strength[, by])."""
    rows = []
    for title, prefix, xlabel in FAMILIES:
        s = df.attack.map(lambda n: strength(str(n), prefix))
        d = df[s.notna()].assign(strength=s[s.notna()])
        keys = ["strength"] + ([by] if by else [])
        g = d.groupby(keys)[value_cols].mean().reset_index()
        g.insert(0, "family", title)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- figures
def fig_fidelity_examples(cfg):
    items = {it["name"]: it for it in X.load_items(cfg)}
    picks = [n for n in ("CT_1", "Colonoscopy_1") if n in items] or list(items)[:2]
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.2, 1.85 * len(picks)))
    axes = np.atleast_2d(axes)
    rows = []
    for r, name in enumerate(picks):
        img, roi, wm = X.materialise(items[name], cfg)
        prot, rec = scheme.protect(img, roi, wm, X.keys_for(items[name], cfg), cfg)
        diff = np.abs(prot.astype(int) - img.astype(int)).reshape(img.shape[0], img.shape[1], -1).max(axis=2)
        part = np.full(img.shape[:2] + (3,), 255, np.uint8)
        part[roi] = (205, 226, 251)
        sh = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img
        cnt, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        over = sh.copy()
        cv2.drawContours(over, cnt, -1, (42, 120, 214), 3)
        for x, y, rad, th in rec.anchors:
            cv2.circle(over, (int(round(x)), int(round(y))), int(round(rad)), (235, 104, 52), 2)
        panels = [(sh, "Original"), (cv2.cvtColor(prot, cv2.COLOR_GRAY2RGB) if prot.ndim == 2 else prot, "Protected"),
                  (np.clip(diff * 20, 0, 255).astype(np.uint8), "Difference \u00d7 20"), (over, "ROI contour and anchors")]
        for c, (im, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title if r == 0 else "", pad=3)
        axes[r, 1].set_xlabel("PSNR %.1f dB" % metrics.psnr(img, prot), fontsize=7.5, labelpad=2.5)    # one row of titles only
        axes[r, 0].set_ylabel(modality(name))
        rows.append({"image": name, "psnr": metrics.psnr(img, prot), "roi_changed_pixels": int((diff[roi] > 0).sum()),
                     "max_abs_diff": int(diff.max())})
    fig.subplots_adjust(wspace=0.04, hspace=0.2)
    save(fig, "fig_fidelity_examples", pd.DataFrame(rows), "original, protected, amplified difference, ROI and anchors")


def fig_method(cfg):
    """Illustration of the method on one image (Section 3 of the manuscript): regions and
    embedding slots, anchors, normalised sampling of the first anchor, its map, signature and
    zero-watermark share, and the pixels changed by the embedding.  Everything is computed by
    the same functions as the experiments; nothing is drawn by hand."""
    from cmpb import embed as emb, features as ft
    items = {it["name"]: it for it in X.load_items(cfg)}
    name = "CT_1" if "CT_1" in items else list(items)[0]
    img, roi, wm = X.materialise(items[name], cfg)
    keys = X.keys_for(items[name], cfg)
    prot, rec = scheme.protect(img, roi, wm, keys, cfg)
    sh = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img
    blue, orange = (42, 120, 214), (235, 104, 52)
    cnt, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # (a) ROI contour and admissible slots (shaded)
    bh, bw = emb.slot_shape(int(cfg.embed.block), cfg.embed.coef)
    cell = np.zeros(img.shape[:2], bool)
    for y, x in rec.slots:
        cell[y:y + bh, x:x + bw] = True
    pa = sh.astype(np.float32)
    pa[cell] = 0.30 * pa[cell] + 0.70 * np.array((247, 196, 172), np.float32)       # light tint of the slot colour
    pa = pa.astype(np.uint8)
    cv2.drawContours(pa, cnt, -1, blue, 3)
    # (b) anchors and their sampling discs
    pb = sh.copy()
    cv2.drawContours(pb, cnt, -1, blue, 3)
    for x, y, rad, th in rec.anchors:
        cv2.circle(pb, (int(round(x)), int(round(y))), int(round(rad)), orange, 2)
    # (c) to (g): first anchor
    g = ft.smooth_luma(img, cfg)
    x0, y0, rad, th = rec.anchors[0]
    mx, my = ft._sampling_grid(x0, y0, rad, th, cfg)
    lp = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    ll = ft.anchor_map(g, rec.anchors[0], cfg)[0]
    bits = (ft.signature(ll[None], keys["kp"], cfg, wm.size) > 0)[0].reshape(wm.shape)
    share = rec.z[0].reshape(wm.shape)
    diff = np.abs(prot.astype(int) - img.astype(int)).reshape(img.shape[0], img.shape[1], -1).max(axis=2)
    ph = cv2.cvtColor(np.clip(diff * 20, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    cv2.drawContours(ph, cnt, -1, blue, 3)

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.95))
    def show(ax, im, title, **kw):
        ax.imshow(im, **kw)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, pad=3, fontsize=7.5)
    show(axes[0, 0], pa, "(a) ROI and slots")
    show(axes[0, 1], pb, "(b) Anchors (K = %d)" % len(rec.anchors))
    half = 1.25 * rad
    ax = axes[0, 2]
    show(ax, g, "(c) Sampling grid", cmap="gray", vmin=0, vmax=255)
    for v in range(0, mx.shape[1], 18):
        ax.plot(np.append(mx[:, v], mx[0, v]), np.append(my[:, v], my[0, v]), color="white", lw=0.5, alpha=0.8)
    ax.plot(np.append(mx[:, -1], mx[0, -1]), np.append(my[:, -1], my[0, -1]), color=SERIES[1], lw=1.2)
    for u in range(0, mx.shape[0], 16):
        ax.plot(mx[u], my[u], color="white", lw=0.5, alpha=0.8)
    ax.plot(mx[0], my[0], color=SERIES[1], lw=1.2)                      # reference direction (orientation of the anchor)
    ax.set_xlim(x0 - half, x0 + half), ax.set_ylim(y0 + half, y0 - half)
    show(axes[0, 3], lp, "(d) Normalized patch", cmap="gray")
    axes[0, 3].set_xlabel("log radius", fontsize=6.5, labelpad=1.5), axes[0, 3].set_ylabel("direction", fontsize=6.5, labelpad=1.5)
    show(axes[1, 0], ll, "(e) Map $L_1$", cmap="gray", interpolation="nearest")
    show(axes[1, 1], bits, "(f) Signature $B_1$", cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
    show(axes[1, 2], share, "(g) Share $Z_1$", cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
    show(axes[1, 3], ph, "(h) Changed pixels (x 20)")
    fig.subplots_adjust(wspace=0.14, hspace=0.24)
    row = {"image": name, "anchors": len(rec.anchors), "slots": int(rec.meta["n_slots"]), "coded_bits": int(rec.meta["n_coded"]),
           "repetition": float(rec.meta["repetition"]), "psnr": metrics.psnr(img, prot),
           "roi_changed_pixels": int((diff[roi] > 0).sum()), "max_abs_diff": int(diff.max()),
           "anchor1_radius": float(rad), "signature_ones": float(bits.mean())}
    save(fig, "fig_method", pd.DataFrame([row]), "method illustration: regions, anchors, sampling, signature, share, changed pixels")


def fig_robustness_paths(cfg):
    df = load("e2_robustness")
    cur = family_curves(df[df.attack != "none"], ["ber_zero", "ber_roni", "nc"])
    fig, axes = plt.subplots(2, 5, figsize=(7.4, 3.3), sharey=True)
    h = []
    for ax, (title, prefix, xlabel) in zip(axes.ravel(), FAMILIES):
        d = cur[cur.family == title].sort_values("strength")
        xs = strength_ticks(ax, list(d.strength))
        h = [line(ax, xs, d.ber_zero, 0), line(ax, xs, d.ber_roni, 1)]
        ax.set_title(title, pad=3)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_ylim(-0.02, 0.55)
    for ax in axes[:, 0]:
        ax.set_ylabel("bit error rate")
    legend(fig, h, [r"BER$_{\mathrm{Zero}}$ (Path 1, registered zero-watermark)", r"BER$_{\mathrm{RONI}}$ (Path 2, embedded payload)"], y=0.94)
    fig.subplots_adjust(wspace=0.12, hspace=0.72)
    save(fig, "fig_robustness_paths", cur.round(5), "bit error rate of both paths versus attack strength")


def fig_acceptance(cfg):
    df = E2.decide(load("e2_robustness"), cfg)
    df = df[df.attack != "none"]
    g = df.groupby(["group", "label"], sort=False)[["own", "accept"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(5.2, 0.24 * len(g) + 0.9))
    y = np.arange(len(g))[::-1]
    ax.hlines(y, 100 * g.accept, 100 * g.own, color=MUTED, linewidth=1.2, zorder=1)
    b = ax.plot(100 * g.accept, y, linestyle="none", color=SERIES[1], marker=MARKERS[1], markersize=7.5, zorder=2)[0]
    a = ax.plot(100 * g.own, y, linestyle="none", color=SERIES[0], marker=MARKERS[0], markersize=4.2, zorder=3)[0]
    ax.set_yticks(y)
    ax.set_yticklabels(g.label)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("accepted protected images (%)")
    ax.grid(axis="y", visible=False)
    ax.legend([a, b], [r"ownership level ($S_w \geq \tau_w$)",
                       r"dual-path level ($S_w \geq \tau_w$ and $S_{\mathrm{final}} \geq \tau_{\mathrm{final}}$)"],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0, fontsize=7)
    save(fig, "fig_acceptance", g.round(4), "acceptance at both decision levels per attack type")


def _decision_points(pos, neg, a, roc, corner=0.74, tail=0.55):
    """Operating points and groups of trials behind the shape of the ROC curves of fig_decision, panel (b).

    roc: {score: (thr, tpr, fpr)} as returned by metrics.roc_curve (thresholds in decreasing order, +inf first), for the
    scores S_final, S_w and S_f.  Returns two tables, written as data files of the figure.

    points: the three markers of the inset (the last operating point of S_final without a false acceptance, and the first
    operating point, at the largest finite threshold, of S_w and of S_f) and four reference points: the operating point of
    S_final at the round threshold `corner`, at which its second segment has ended;  the operating point of S_final at the
    lowest fused score of the non-genuine trials with S_w at its maximum;  the operating point of S_f nearest the round
    threshold `tail`, where its last segment begins;  and the point of that last segment which lies highest above the chord
    from its beginning to the corner (1, 1) (column tpr_minus_chord).

    groups: the trials with lower <= score <= upper, for S_w and S_f at their maximum, for the two ranges of S_final that
    end at the largest non-genuine score, and for S_f below the operating point nearest `tail`.  Per group: the number of
    genuine trials, of non-genuine trials and of each non-genuine class, with the mean and the standard deviation (n - 1)
    of S_w and of S_f."""
    score = {"S_final": (a * pos.s_w + (1 - a) * pos.s_f, a * neg.s_w + (1 - a) * neg.s_f), "S_w": (pos.s_w, neg.s_w),
             "S_f": (pos.s_f, neg.s_f)}

    def at(kind, what, name, i, chord=np.nan):
        thr, tpr, fpr = roc[name]
        sp, sn = score[name]
        return {"kind": kind, "point": what, "score": name, "threshold": thr[i], "fpr": fpr[i], "tpr": tpr[i],
                "n_neg_accepted": int((sn >= thr[i]).sum()), "n_pos_accepted": int((sp >= thr[i]).sum()), "tpr_minus_chord": chord}

    thr, tpr, fpr = roc["S_final"]
    i_end = int(np.flatnonzero(fpr == 0)[-1])
    i_corner = int(np.flatnonzero(thr >= corner)[-1])
    top = max(pos.s_w.max(), neg.s_w.max())
    i_low = int(np.flatnonzero(thr >= score["S_final"][1][neg.s_w == top].min())[-1])
    thr_f, tpr_f, fpr_f = roc["S_f"]
    i_tail = int(np.abs(thr_f[1:-1] - tail).argmin()) + 1
    above = tpr_f[i_tail:] - (tpr_f[i_tail] + (fpr_f[i_tail:] - fpr_f[i_tail]) * (1 - tpr_f[i_tail]) / (1 - fpr_f[i_tail]))
    points = pd.DataFrame([
        at("marker", "end of the vertical segment", "S_final", i_end),
        at("marker", "first operating point", "S_w", 1),
        at("marker", "first operating point", "S_f", 1),
        at("reference", "operating point at the threshold %g" % corner, "S_final", i_corner),
        at("reference", "lowest score of the non-genuine trials with S_w at its maximum", "S_final", i_low),
        at("reference", "operating point nearest the threshold %g" % tail, "S_f", i_tail, 0.0),
        at("reference", "largest height above the chord from the previous point to the top right corner", "S_f",
           i_tail + int(above.argmax()), float(above.max()))])

    classes = list(neg.cls.unique())
    out = []
    for group, name, lo, hi in (
            ("S_w at its maximum", "S_w", top, top),
            ("S_f at its maximum", "S_f", thr_f[1], thr_f[1]),
            ("second segment of the fused curve down to the threshold %g" % corner, "S_final", thr[i_corner], score["S_final"][1].max()),
            ("second segment of the fused curve down to the lowest non-genuine trial with S_w at its maximum", "S_final", thr[i_low],
             score["S_final"][1].max()),
            ("last segment of the S_f curve", "S_f", thr_f[-2], thr_f[i_tail + 1])):
        for trials, d, s in (("genuine", pos, score[name][0]), ("non-genuine", neg, score[name][1])):
            m = (s >= lo) & (s <= hi)
            for cls, q in [("all", d[m])] + ([(c, d[m & (d.cls == c)]) for c in classes] if trials == "non-genuine" else []):
                out.append({"group": group, "score": name, "lower": lo, "upper": hi, "trials": trials, "cls": cls, "n": len(q),
                            "mean_s_w": q.s_w.mean(), "sd_s_w": q.s_w.std(), "mean_s_f": q.s_f.mean(), "sd_s_f": q.s_f.std()})
    return points, pd.DataFrame(out)


def fig_decision(cfg):
    pos = load("e2_robustness")
    neg = load("e3_decision")
    neg = neg[neg.cls != "same_content"]
    grid = load("e3_decision", "grid_alpha_tau.csv")
    a, tau, tau_w = float(cfg.decision.alpha), float(cfg.decision.tau), float(cfg.decision.tau_w)
    g1 = neg[neg.cls.isin(["impostor", "wrong_key", "wrong_kw", "roi_substitution"])]
    g2 = neg[~neg.cls.isin(["impostor", "wrong_key", "wrong_kw", "roi_substitution"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.12]})
    ax = axes[0]
    hs = [ax.plot(d.s_w, d.s_f, linestyle="none", marker=MARKERS[k], color=SERIES[k], markersize=3.6, markeredgewidth=0.4,
                  alpha=0.75, rasterized=True)[0] for k, d in enumerate((pos, g1, g2))]
    xs = np.linspace(0, 1, 50)
    l1 = ax.plot(xs, (tau - a * xs) / (1 - a), color=INK, linewidth=1.0)[0]
    l2 = ax.axvline(tau_w, color=INK2, linewidth=0.8, linestyle=(0, (4, 2)))
    ax.set_xlim(0.15, 1.02), ax.set_ylim(0.35, 1.03)
    ax.set_xlabel(r"$S_w$ (Path 1)"), ax.set_ylabel(r"$S_f$ (Path 2)")
    # the legend of panel (a) stands above the panels: inside the axes it would hide trials and the decision line
    fig.legend(hs + [l1, l2], ["genuine (attacked)", "other content or wrong key", "payload absent or foreign",
                               r"$S_{\mathrm{final}} = \tau_{\mathrm{final}}$", r"$S_w = \tau_w$"], loc="lower left",
               bbox_to_anchor=(0.085, 0.965), ncol=5, fontsize=6.8, handletextpad=0.3, columnspacing=1.1, markerscale=1.5,
               title="Panel (a):", title_fontsize=6.8, alignment="left")
    ax.set_title("(a) score plane", pad=3)
    ax = axes[1]
    rows, roc = [], []
    for k, (lab, sp, sn) in enumerate(((r"$S_{\mathrm{final}}$ ($\alpha$ = %.1f)" % a, a * pos.s_w + (1 - a) * pos.s_f, a * neg.s_w + (1 - a) * neg.s_f),
                                       (r"$S_w$ only", pos.s_w, neg.s_w), (r"$S_f$ only", pos.s_f, neg.s_f))):
        thr, tpr, fpr, auc = metrics.roc_curve(sp.values, sn.values)
        ax.plot(fpr, tpr, color=SERIES[k], label="%s, AUC %.3f" % (lab, auc))
        rows.append(pd.DataFrame({"score": lab, "fpr": fpr, "tpr": tpr}))
        roc.append((thr, tpr, fpr))
    ax.set_xlabel("false acceptance rate"), ax.set_ylabel("genuine acceptance rate")
    ax.set_xlim(-0.02, 1.0), ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=6.5)
    ax.set_title("(b) ROC, all non-genuine classes", pad=3)
    # inset of panel (b): the small false acceptance rates, where the three curves turn.  Every curve is drawn again with
    # all its operating points.  The markers are the end of the vertical segment of the fused curve and the first operating
    # point of each single path (rows "marker" of data/fig_decision_markers.csv)
    points, groups = _decision_points(pos, neg, a, dict(zip(("S_final", "S_w", "S_f"), roc)))
    zoom, box = (-0.004, 0.125), (0.42, 0.36, 0.54, 0.42)          # enlarged false acceptance rates;  place of the inset in the panel
    axins = ax.inset_axes(box)
    for k, (thr, tpr, fpr) in enumerate(roc):
        axins.plot(fpr, tpr, color=SERIES[k])
    for k, m in enumerate(points[points.kind == "marker"].itertuples()):
        axins.plot([m.fpr], [m.tpr], linestyle="none", marker="o", markersize=4, markerfacecolor="white", markeredgecolor=SERIES[k],
                   markeredgewidth=0.9, zorder=4, clip_on=False)
    axins.set_xlim(*zoom), axins.set_ylim(0, 1.02)
    axins.set_xticks([0, 0.05, 0.10], labels=["0", "0.05", "0.10"]), axins.set_yticks([0, 0.5, 1.0], labels=["0", "0.5", "1.0"])
    axins.tick_params(labelsize=6.5, length=2, width=0.5, pad=1.5)
    for side in axins.spines.values():
        side.set_visible(True), side.set_linewidth(0.5), side.set_edgecolor(INK2)
    # the enlarged range is shaded in the panel and joined to the inset by one line.  A frame around the range and a second
    # line (Axes.indicate_inset_zoom) would run through the legend
    ax.axvspan(*zoom, facecolor="#ebeae4", linewidth=0, zorder=0)
    corner = ax.transData.inverted().transform(ax.transAxes.transform((box[0], box[1] + box[3])))
    ax.plot([zoom[1], corner[0]], [1.02, corner[1]], color=INK2, linewidth=0.5, zorder=1.5)
    ax = axes[2]
    piv = grid.pivot(index="tau", columns="alpha", values="tpr_all")
    fa = grid.pivot(index="tau", columns="alpha", values="fpr_all")
    z = np.ma.masked_where(fa.values > 0, 100 * piv.values)
    ext = [piv.columns.min() - 0.025, piv.columns.max() + 0.025, piv.index.min() - 0.005, piv.index.max() + 0.005]
    ax.imshow(np.where(fa.values > 0, 1.0, np.nan), origin="lower", extent=ext, aspect="auto", cmap="Greys", vmin=0, vmax=4)
    im = ax.imshow(z, origin="lower", extent=ext, aspect="auto", cmap=SEQ, vmin=0, vmax=100)
    ax.plot([a], [tau], marker="o", color="white", markeredgecolor=INK, markersize=6)
    ax.annotate("configured", (a, tau), (a + 0.03, tau - 0.135), fontsize=7, color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6})
    ax.text(0.5, 0.56, "false acceptance > 0", fontsize=7, color=INK2, ha="center")
    ax.set_xlabel(r"fusion weight $\alpha$"), ax.set_ylabel(r"threshold $\tau_{\mathrm{final}}$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("genuine acceptance (%)", fontsize=7)
    cb.outline.set_visible(False)
    ax.set_title("(c) operating region", pad=3)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig_decision", pd.concat(rows).iloc[::5].round(5), "score plane, ROC curves and (alpha, tau) operating region")
    points.to_csv(os.path.join(FIG, "data", "fig_decision_markers.csv"), index=False, float_format="%.6f")
    groups.to_csv(os.path.join(FIG, "data", "fig_decision_groups.csv"), index=False, float_format="%.6f")


VARIANT_LABEL = {
    "full": "Complete framework", "vote_hard": "Unweighted voting", "single_anchor": "Single anchor ($K = 1$)",
    "pixel_majority": "Pixel-wise majority fusion", "pixel_majority_median": "Pixel-wise majority + median bits",
    "median_bits": "Median binarization", "grid_anchors": "Grid anchors (no SIFT selection)", "no_clearance": "No anchor clearance",
    "cartesian": "Cartesian patch (no log-polar)",
    "no_consensus": "No consensus validation", "no_relocation": "No relocation", "cartesian_no_reloc": "Cartesian patch, no relocation",
    "redetect_anchors": "Re-detected anchors, no relocation", "hard_decoding": "Hard BCH decoding", "no_ecc": "No ECC (repetition only)",
    "dc_qim": "QIM on block sum", "pixel_qim": "Pixel-domain QIM"}
PATH1 = ["full", "vote_hard", "single_anchor", "pixel_majority", "pixel_majority_median", "median_bits", "grid_anchors", "no_clearance", "cartesian",
         "no_consensus", "no_relocation", "cartesian_no_reloc", "redetect_anchors"]
PATH2 = ["full", "hard_decoding", "no_ecc", "dc_qim", "pixel_qim"]


def _barh(ax, labels, values, title, fmt="%.3f", xlabel="", first_is_reference=True):
    y = np.arange(len(values))[::-1]
    colors = [SERIES[0] if (i == 0 and first_is_reference) else MUTED for i in range(len(values))]
    ax.barh(y, values, height=0.62, color=colors)
    span = max(1e-9, float(np.nanmax(np.abs(values))))
    for yi, v in zip(y, values):
        ax.text(max(v, 0) + 0.02 * span, yi, (fmt % v).replace("-", "−"), va="center", fontsize=6.8, color=INK2)    # minus sign
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(min(0.0, float(np.nanmin(values)) * 1.15), span * 1.22)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, pad=3)
    ax.set_xlabel(xlabel)


def fig_ablation(cfg):
    t = load("e4_ablation", "table_ablation.csv").set_index("variant")
    p1 = [v for v in PATH1 if v in t.index]
    p2 = [v for v in PATH2 if v in t.index]
    n_att = len(X.eval_suite())
    fig = plt.figure(figsize=(7.5, 3.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.05, 1.0], wspace=0.78)
    left = outer[0].subgridspec(1, 2, wspace=0.08)
    ax_a, ax_b = fig.add_subplot(left[0]), fig.add_subplot(left[1])
    right = outer[1].subgridspec(2, 1, height_ratios=[len(p2) + 1.2, max(1.0, len(p1) - len(p2))], hspace=0.0)
    ax_c = fig.add_subplot(right[0])
    _barh(ax_a, [VARIANT_LABEL[v] for v in p1], t.loc[p1, "ber_zero"].values, r"(a) BER$_{\mathrm{Zero}}$")
    ax_a.set_xlabel("mean over %d attack settings" % n_att, fontsize=7)
    _barh(ax_b, [""] * len(p1), t.loc[p1, "margin_nc"].values, "(b) separation margin", fmt="%+.3f")
    ax_b.set_xlabel("genuine NC (1st percentile)\nminus largest impostor NC", fontsize=7)
    ax_b.axvline(0, color=INK2, linewidth=0.7)
    _barh(ax_c, ["%s\n(PSNR %.1f dB)" % (VARIANT_LABEL[v], t.loc[v, "psnr"]) for v in p2], t.loc[p2, "ber_roni"].values,
          r"(c) BER$_{\mathrm{RONI}}$")
    ax_c.set_xlabel("mean over %d attack settings" % n_att, fontsize=7)
    ax_c.tick_params(axis="y", labelsize=6.8)
    save(fig, "fig_ablation", t.reset_index().round(5), "module ablation: robustness, separation and payload reliability")


def _sweep_panel(ax, d, cols, labels, default, ylabel, pct=False, show_legend=True, legend_headroom=False):
    hs = []
    for k, c in enumerate(cols):
        hs.append(line(ax, d["value"], d[c] * (100 if pct else 1), k, labels[k]))
    ax.axvline(default, color=INK2, linewidth=0.7, zorder=0)
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(d["value"]))
    if len(cols) > 1 and show_legend:
        if legend_headroom:                                    # no free corner: the legend gets a band above the curves
            lo, hi = ax.get_ylim()
            ticks = [v for v in ax.get_yticks() if lo <= v <= hi]
            ax.set_ylim(lo, hi + 0.34 * (hi - lo))
            ax.set_yticks(ticks)
            ax.legend(fontsize=6.5, loc="upper left", handlelength=1.8, borderaxespad=0.2)
        else:
            ax.legend(fontsize=6.5, loc="best", handlelength=1.8)
    return hs


def fig_sensitivity(cfg):
    t = load("e5_sensitivity", "table_sweeps.csv")
    k, dl = t[t.sweep == "K"].sort_values("value"), t[t.sweep == "delta"].sort_values("value")
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.9))
    z, r = r"BER$_{\mathrm{Zero}}$", r"BER$_{\mathrm{RONI}}$"
    _sweep_panel(axes[0, 0], k, ["ber_zero", "ber_roni"], [z, r], cfg.anchor.K, "bit error rate")
    _sweep_panel(axes[0, 1], k, ["own", "accept"], ["ownership level", "dual-path level"], cfg.anchor.K, "accepted (%)", pct=True)
    _sweep_panel(axes[0, 2], k, ["nc_min", "imp_nc_max"], ["smallest genuine NC", "largest impostor NC"], cfg.anchor.K, "NC",
                 legend_headroom=True)
    _sweep_panel(axes[1, 0], dl, ["ber_zero", "ber_roni"], [z, r], cfg.embed.delta, "bit error rate")
    _sweep_panel(axes[1, 1], dl, ["own", "accept"], ["ownership level", "dual-path level"], cfg.embed.delta, "accepted (%)", pct=True)
    _sweep_panel(axes[1, 2], dl, ["psnr"], ["PSNR"], cfg.embed.delta, "global PSNR (dB)")
    for ax in axes[0]:
        ax.set_xlabel("number of anchors $K$")
    for ax in axes[1]:
        ax.set_xlabel(r"quantization step $\Delta$")
    axes[0, 0].set_title("(a) error of both paths", pad=3), axes[0, 1].set_title("(b) acceptance", pad=3)
    axes[0, 2].set_title("(c) separation / fidelity", pad=3)
    fig.subplots_adjust(wspace=0.38, hspace=0.42)
    save(fig, "fig_sensitivity", pd.concat([k, dl]).round(5), "sensitivity to K and Delta (vertical line: configured value)")
    feats = [("sigma", r"pre-smoothing $\sigma_s$ (px)", cfg.feature.presmooth_sigma), ("n_low", r"spectrum size $q$", cfg.feature.n_low),
             ("gamma", r"equalization exponent $\gamma$", cfg.feature.gamma)]
    if all((t.sweep == f[0]).any() for f in feats):
        fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.6), sharey="row")
        for c, (name, xl, dv) in enumerate(feats):
            d = t[t.sweep == name].sort_values("value")
            _sweep_panel(axes[0, c], d, ["ber_zero", "ber_zero_max"], ["mean", "largest"], dv, r"BER$_{\mathrm{Zero}}$" if c == 0 else "",
                         show_legend=c == 0)
            _sweep_panel(axes[1, c], d, ["nc_min", "imp_nc_max"], ["smallest genuine NC", "largest impostor NC"], dv, "NC" if c == 0 else "",
                         show_legend=c == 0)
            axes[1, c].set_xlabel(xl)
        fig.subplots_adjust(wspace=0.1, hspace=0.25)
        save(fig, "fig_sensitivity_features", t[t.sweep.isin([f[0] for f in feats])].round(5),
             "robustness versus uniqueness of the signature parameters")


def fig_security(cfg):
    t = load("e6_security", "table_key_sensitivity.csv")
    wk = load("e6_security", "wrong_key_trials.csv")
    names = {"kw": r"$k_w$ (watermark scrambling)", "kp": r"$k_p$ (signature projection)", "kf": r"$k_f$ (payload scrambling)",
             "kd": r"$k_d$ (digest projection)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    hs = []
    for ax, par, ttl in ((axes[0], "x0", r"(a) perturbation of $x_0$"), (axes[1], "mu", r"(b) perturbation of $\mu$")):
        hs = []
        for k, key in enumerate(("kw", "kp", "kf", "kd")):
            d = t[(t.key == key) & (t.parameter == par)].sort_values("exponent")
            err = d.ber_zero if key in ("kw", "kp") else 1.0 - d.s_f
            hs.append(line(ax, d.exponent, err, k))
        ax.set_xlabel("perturbation $10^{-e}$, exponent $e$")
        exps = sorted(t.exponent.unique())
        ax.set_xticks(exps)                                    # every exponent keeps its tick; of two neighbours one unit apart
        ax.set_xticklabels(["" if (e - 1 in exps and e + 1 in exps) else "%d" % e for e in exps])    # the middle one is not labelled
        ax.set_ylim(-0.03, 0.6)
        ax.invert_xaxis()
        ax.set_title(ttl, pad=3)
    axes[0].set_ylabel("bit error rate with the perturbed key")
    ax = axes[2]
    ax.hist(wk.nc, bins=24, color=SERIES[0], edgecolor=SERIES[0], linewidth=0.3)
    ax.axvline(float(cfg.decision.tau_w), color=INK, linewidth=1.0)
    ax.text(float(cfg.decision.tau_w) - 0.01, ax.get_ylim()[1] * 0.92, r"$\tau_w$", ha="right", fontsize=7.5)
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("NC with a wrong descrambling key"), ax.set_ylabel("trials")
    ax.set_title("(c) %d wrong keys" % len(wk), pad=3)
    legend(fig, hs, [names[k] for k in ("kw", "kp", "kf", "kd")], ncol=4, y=0.95)
    fig.subplots_adjust(wspace=0.36)
    save(fig, "fig_security", t.round(5), "key sensitivity and wrong-key trials")


MAP_LABEL = {"logistic": "Logistic", "tent": "Tent", "sine": "Sine", "logistic-sine": "Logistic--sine", "logistic-tent": "Logistic--tent"}


def map_label(name):
    return MAP_LABEL.get(name, str(name).capitalize().replace("-", "--"))


def fig_chaos(cfg):
    r = np.linspace(0.004, 4.0, 1000)
    fig, axes = plt.subplots(1, len(chaos.MAPS), figsize=(7.4, 1.9), sharey=True)
    rows = []
    for ax, name in zip(axes, chaos.MAPS):
        lam = chaos.map_lyapunov(name, 0.3141592653, r, n=1500)
        ax.plot(r, np.clip(lam, -2.0, 1.0), color=SERIES[0], linewidth=0.9)
        ax.axhline(0, color=INK2, linewidth=0.7)
        ax.set_title("%s\nchaotic for %.0f%% of $\\mu$" % (plain(map_label(name)), 100 * (lam > 0).mean()), pad=3, fontsize=7.5)
        ax.set_xlabel("control parameter $\\mu$")
        ax.set_ylim(-2.05, 1.0)
        rows.append(pd.DataFrame({"map": name, "r": r, "lyapunov": lam}))
    axes[0].set_ylabel("Lyapunov exponent")
    fig.subplots_adjust(wspace=0.1)
    save(fig, "fig_chaos", pd.concat(rows).iloc[::4].round(5), "Lyapunov exponent of the compared chaotic maps")


OPS = [("removal", "Lesion removal"), ("insertion", "Lesion insertion"), ("copy_move", "Copy-move"), ("resize", "Local resize"),
       ("splice", "Splice")]


def fig_integrity(cfg):
    det = load("e7_integrity", "table_detection.csv")
    roc = load("e7_integrity", "roc_tamper_score.csv")
    summ = json.load(open(res("e7_integrity", "integrity_summary.json")))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.45))
    ax = axes[0]
    for k, (op, lab) in enumerate(OPS):
        d = det[(det.post == "none") & (det.op == op)].sort_values("size")
        line(ax, d["size"], 100 * d.detection, k, lab)
    ax.set_xticks(sorted(det["size"].unique()))
    ax.set_xlabel("modified region, diameter (px)"), ax.set_ylabel("detected (%)")
    ax.set_ylim(-4, 104)
    ax.legend(fontsize=6.3, loc="lower right", handlelength=1.8)
    ax.set_title("(a) manipulation type", pad=3)
    ax = axes[1]
    for k, (post, lab) in enumerate((("none", "no further processing"), ("jpeg_70", "then JPEG (QF 70)"), ("rot_+5", r"then rotation ($5^{\circ}$)"))):
        d = det[det.post == post].groupby("size").detection.mean().reset_index()
        line(ax, d["size"], 100 * d.detection, k, lab)
    ax.set_xticks(sorted(det["size"].unique()))
    ax.set_xlabel("modified region, diameter (px)")
    ax.set_ylim(-4, 104)
    ax.legend(fontsize=6.3, loc="lower right", handlelength=1.8)
    ax.set_title("(b) after benign processing", pad=3)
    ax = axes[2]
    ax.plot(100 * roc.false_alarm, 100 * roc.detection, color=SERIES[0], marker="o", markersize=3.5)
    sel = roc[roc.min_cluster == summ["selected"]["min_cluster"]]
    if len(sel):
        ax.plot(100 * sel.false_alarm, 100 * sel.detection, marker="o", color="white", markeredgecolor=INK, markersize=7, linestyle="none")
        ax.annotate("operating point", (100 * float(sel.false_alarm.iloc[0]), 100 * float(sel.detection.iloc[0])),
                    (100 * float(sel.false_alarm.iloc[0]) + 6, 100 * float(sel.detection.iloc[0]) - 14), fontsize=7,
                    arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6})
    ax.set_xlabel("false alarms on\nbenign processing (%)"), ax.set_ylabel("detected manipulations (%)")
    ax.set_xlim(-1, max(30.0, 100 * roc.false_alarm.max() * 0.6)), ax.set_ylim(0, 102)
    ax.set_title("(c) ROC of the tamper score", pad=3)
    fig.subplots_adjust(wspace=0.36)
    save(fig, "fig_integrity", det.round(5), "detection of malicious ROI modifications by the integrity code")


def fig_integrity_examples(cfg):
    items = X.load_items(cfg)
    by = {it["name"]: (i, it) for i, it in enumerate(items)}
    picks = [(n, op, s) for n, op, s in (("Skin_1", "removal", 48), ("MRI_1", "insertion", 32), ("CT_2", "copy_move", 32)) if n in by]
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.0, 1.95 * len(picks)))
    axes = np.atleast_2d(axes)
    rows, notes = [], []
    for r, (name, op, size) in enumerate(picks):
        i, item = by[name]
        img, roi, wm = X.materialise(item, cfg)
        keys = X.keys_for(item, cfg)
        prot, rec = scheme.protect(img, roi, wm, keys, cfg)
        rng = np.random.default_rng([int(cfg.seed), 707, i, size, len(op)])
        tam, gt = tamper.ROI_TAMPERS[op](prot, roi, rng, size)
        out = scheme.verify(tam, rec, wm, keys, cfg)
        mp = integ.upsample(out["_tamper_map"], int(cfg.integrity.tile), roi.shape)
        rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2RGB) if x.ndim == 2 else x
        over = rgb(tam).copy()
        over[mp] = (0.45 * over[mp] + 0.55 * np.array([235, 104, 52])).astype(np.uint8)
        g = np.zeros(roi.shape + (3,), np.uint8) + 255
        g[roi] = (205, 226, 251)
        g[gt] = (13, 54, 107)
        for c, (im, title) in enumerate(((rgb(prot), "Protected"), (rgb(tam), dict(OPS)[op] + " (%d px)" % size), (g, "Modified pixels"),
                                          (over, "Marked tiles"))):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title, pad=3, fontsize=7.5)
        axes[r, 0].set_ylabel(modality(name))
        notes.append(r"$S_w$ = %.3f,  $S_f$ = %.3f,  tamper score = %d marked tiles (alarm: %s)" % (
            out["s_w"], out["s_f"], out["tamper_cluster"], "yes" if out["tamper_alarm"] else "no"))
        rows.append({"image": name, "operation": op, "size": size, "s_w": out["s_w"], "s_f": out["s_f"], "ber_zero": out["ber_zero"],
                     "tamper_score": out["tamper_cluster"], "alarm": out["tamper_alarm"]})
    fig.subplots_adjust(wspace=0.04, hspace=0.34)
    for r, txt in enumerate(notes):
        box = axes[r, 0].get_position()
        fig.text(0.5, box.y0 - 0.022, txt, ha="center", va="top", fontsize=7.2, color=INK2)
    save(fig, "fig_integrity_examples", pd.DataFrame(rows), "examples: robust scores stay high while the integrity code localizes the change")


# Four baselines from three method families.  The order is the order of the rows of the
# table: the proposed framework closes it, as in results/e8_baselines/table_baselines_groups.csv.
METHOD_LABEL = {"proposed": "Proposed (Path 1)", "dwt_dct": "DWT--DCT hash", "vgg_fc_dct": "VGG19 class scores + DCT",
                "vgg_conv_dct": "VGG19 conv. features + DCT", "roni_qim": "RONI QIM embedding"}
METHOD_FAMILY = {"proposed": "This work", "dwt_dct": "Classical zero-watermarking", "vgg_fc_dct": "Deep-feature zero-watermarking",
                 "vgg_conv_dct": "Deep-feature zero-watermarking", "roni_qim": "Region-based embedding"}


def _methods_frame():
    b = load("e8_baselines")
    b = b[b.attack != "capacity_error"]
    p = load("e2_robustness")
    p = pd.DataFrame({"method": "proposed", "name": p.name, "attack": p.attack, "group": p.group, "nc": p.nc, "ber": p.ber_zero})
    return pd.concat([p, b[["method", "name", "attack", "group", "nc", "ber"]]], ignore_index=True)


def fig_baselines(cfg):
    df = _methods_frame()
    methods = [m for m in METHOD_LABEL if m in set(df.method)]
    cur = family_curves(df[df.attack != "none"], ["nc", "ber"], by="method")
    fig, axes = plt.subplots(2, 5, figsize=(7.4, 3.5), sharey=True)
    hs = []
    for ax, (title, prefix, xlabel) in zip(axes.ravel(), FAMILIES):
        hs = []
        for k, m in enumerate(methods):
            d = cur[(cur.family == title) & (cur.method == m)].sort_values("strength")
            hs.append(line(ax, np.arange(len(d)), d.nc, k, markersize=4.2, linewidth=1.3))
        d = cur[(cur.family == title) & (cur.method == methods[0])].sort_values("strength")
        strength_ticks(ax, list(d.strength))
        ax.set_title(title, pad=3)
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_ylim(0.2, 1.03)
    for ax in axes[:, 0]:
        ax.set_ylabel("NC")
    legend(fig, hs, [plain(METHOD_LABEL[m]) for m in methods], ncol=min(3, len(methods)), y=0.94)
    fig.subplots_adjust(wspace=0.12, hspace=0.72)
    save(fig, "fig_baselines", cur.round(5), "NC of the proposed framework and the re-implemented baselines versus attack strength")
    imp = load("e8_baselines", "impostor_trials.csv")
    zw = [m for m in methods if m in set(imp.method)]
    # single-column figure: with the margin added on saving it is 3.5 in wide, so it is printed at its nominal size and
    # the smallest lettering stays at 7 pt
    fig, ax = plt.subplots(figsize=(3.3, 0.34 * len(zw) + 0.9), layout="constrained")
    rows = []
    for i, m in enumerate(zw):
        y = len(zw) - 1 - i
        g, q = df[(df.method == m) & (df.attack != "none")].nc, imp[imp.method == m].nc
        a = ax.hlines(y + 0.14, g.quantile(0.01), g.max(), color=SERIES[0], linewidth=4.5)
        b = ax.hlines(y - 0.14, q.min(), q.max(), color=SERIES[1], linewidth=4.5)
        ax.plot([g.mean()], [y + 0.14], marker="|", color=INK, markeredgecolor=INK, markersize=9, markeredgewidth=1.1)
        ax.plot([q.mean()], [y - 0.14], marker="|", color=INK, markeredgecolor=INK, markersize=9, markeredgewidth=1.1)
        rows.append({"method": m, "genuine_p01": g.quantile(0.01), "genuine_mean": g.mean(), "genuine_max": g.max(),
                     "impostor_min": q.min(), "impostor_mean": q.mean(), "impostor_max": q.max()})
    ax.set_yticks(range(len(zw)))
    ax.set_yticklabels([plain(METHOD_LABEL[m]) for m in zw][::-1], fontsize=7)
    ax.set_xlabel("NC of the recovered watermark", fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlim(0.1, 1.02)
    ax.grid(axis="y", visible=False)
    fig.legend([a, b], ["registered image under attack (1st percentile to maximum)", "other images (minimum to maximum)"],
               loc="outside upper left", ncol=1, fontsize=7, handlelength=1.6)
    save(fig, "fig_baselines_separation", pd.DataFrame(rows).round(5), "range of NC for genuine and impostor trials (tick: mean)")


def fig_watermarks(cfg):
    w = pd.read_csv(res("e9_scale", "extracted_watermarks.csv"), dtype={"w_hat": str, "w_ref": str})
    shows = [a for a in ("none", "gauss_0.05", "sp_0.05", "jpeg_50", "median_5", "rot_-30", "crop_0.20", "scale0.25+crop0.10") if a in set(w.attack)]
    lab = {"none": "No attack\n", "gauss_0.05": "Gaussian noise\nvar. 0.05", "sp_0.05": "Salt & pepper\ndensity 0.05",
           "jpeg_50": "JPEG\nQF 50", "median_5": "Median filter\n5 \u00d7 5", "rot_-30": "Rotation\n\u221230\u00b0",
           "crop_0.20": "Cropping\n20%", "scale0.25+crop0.10": "Scaling 0.25\u00d7\n+ cropping 10%"}
    names = [n for n in ("CT_1", "Skin_1") if n in set(w.name)] or list(w.name.unique()[:2])
    sizes = sorted(w.setting.unique())
    rows = [(s, n) for s in sizes for n in names]
    fig, axes = plt.subplots(len(rows), len(shows) + 1, figsize=(7.4, 0.86 * len(rows) + 0.5))
    bits = lambda s_, n_: np.array([int(c) for c in str(s_)[1:]], np.uint8).reshape(n_, n_)
    for r, (s, n) in enumerate(rows):
        d = w[(w.setting == s) & (w.name == n)].set_index("attack")
        cells = [("Reference\n", bits(d.w_ref.iloc[0], int(s)), None)] + [(lab[a], bits(d.loc[a, "w_hat"], int(s)), d.loc[a, "nc"]) for a in shows]
        for c, (title, im, nc) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for sp in ax.spines.values():
                sp.set_color(GRID)
            if r == 0:
                ax.set_title(title, fontsize=5.6, pad=2)
            if nc is not None:
                ax.set_xlabel("NC %.3f" % nc, fontsize=6.2, labelpad=1.5)
        axes[r, 0].set_ylabel("%s\n%d \u00d7 %d" % (modality(n), int(s), int(s)), fontsize=6.5)
    fig.subplots_adjust(wspace=0.08, hspace=0.42)
    save(fig, "fig_watermarks", w[w.name.isin(names)][["setting", "name", "attack", "nc", "ber_zero"]].round(5),
         "watermarks recovered for different images, watermark sizes and attacks")


def fig_timing(cfg):
    t = pd.read_csv(res("e9_scale", "table_timing_ms.csv"))
    sizes = [c for c in t.columns if c not in ("phase", "stage")]
    merge = {"anchor_selection": "anchor selection (SIFT)", "registration_template": "relocation template (SIFT)",
             "payload_embedding": "payload embedding", "relocation": "relocation (SIFT + RANSAC)", "feature_extraction": "feature extraction",
             "path2_payload": "payload extraction"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 1.9))
    rows = []
    for ax, phase, ttl in ((axes[0], "protect", "(a) protection"), (axes[1], "verify", "(b) verification")):
        d = t[(t.phase == phase) & (t.stage != "total")].copy()
        d["stage"] = d.stage.map(lambda s: merge.get(s, "other steps"))
        d = d.groupby("stage", sort=False)[sizes].sum()
        d = d.loc[[s for s in d.index if s != "other steps"] + (["other steps"] if "other steps" in d.index else [])]
        left = np.zeros(len(sizes))
        y = np.arange(len(sizes))[::-1]
        for k, (stage, v) in enumerate(d.iterrows()):
            ax.barh(y, v.values, left=left, height=0.5, color=SERIES[k] if stage != "other steps" else MUTED, edgecolor="white",
                    linewidth=1.2, label=stage)
            left += v.values
        for yi, tot in zip(y, left):
            ax.text(tot + 0.01 * left.max(), yi, "%.0f ms" % tot, va="center", fontsize=7, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels(["%s \u00d7 %s" % (s, s) for s in sizes])
        ax.set_xlim(0, left.max() * 1.2)
        ax.set_xlabel("time per image (ms)")
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1.2, columnspacing=1.2)
        ax.set_title(ttl, pad=3)
        rows.append(d.reset_index().assign(phase=phase))
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig_timing", pd.concat(rows).round(3), "running time per stage at three resolutions")


def pick_evenly(items, k):
    """k items spread evenly over a list: the items at the positions (i * n) // k, i = 0 .. k - 1 (every item when the
    list holds no more than k)."""
    n = len(items)
    return list(items) if n <= k else [items[(i * n) // k] for i in range(k)]


EXAMPLE_COLUMNS, EXAMPLE_TILE, EXAMPLE_QUALITY = 8, 320, 95


def fig_dataset_examples(cfg):
    """Examples of the dataset with their ROI contour and anchors: one row per modality, EXAMPLE_COLUMNS images in each.
    Only images of results/e0_prepare/dataset_table.csv that were added to the dataset for the revision are shown (column
    `added` of data/manifest.csv is not 'first submission').  They are picked by position in the natural order of their
    names (pick_evenly), never by hand.  The drawing is the one of results/e0_prepare/roi_overview.jpg: contour of the
    reviewed ROI mask in yellow (2 px) and sampling discs of the anchors in green (1 px) on the 512 x 512 image, the
    anchors being selected as in E0 with the current configuration.  Every tile is then reduced to EXAMPLE_TILE pixels;
    the sheet has no text and no gap (2560 x 1920 pixels for six modalities) and is written as JPEG.  The file
    figures/data/fig_dataset_examples.csv lists the cells.  The function stops when an image does not have the number of
    anchors or the mask origin recorded in dataset_table.csv."""
    from cmpb import dataset as D, features as ft, imageio, roi as R
    table = load("e0_prepare", "dataset_table.csv").set_index("name")
    manifest = {r["name"]: r for r in D.read_rows(D.manifest_path(X.DATA))}
    origins = D.mask_origins(X.DATA)
    listing = [it for it in imageio.list_dataset(os.path.join(X.DATA, "host"))
               if it[0] in table.index and it[0] in manifest and manifest[it[0]].get("added", "") != "first submission"]
    rows, sheet = [], []
    for mod in sorted({m for _, m, _ in listing}):
        tiles = []
        for name, _, path in pick_evenly([it for it in listing if it[1] == mod], EXAMPLE_COLUMNS):
            img = imageio.read_image(path, int(cfg.image_size))
            roi = R.load_mask(os.path.join(X.DATA, "masks", name + ".png"))
            if roi.shape != img.shape[:2]:
                roi = cv2.resize(roi.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            anchors = ft.select_anchors(imageio.luma_u8(img), roi, cfg)
            origin = origins.get(name, {}).get("method", "")
            if len(anchors) != int(table.loc[name, "anchors"]) or origin != str(table.loc[name, "roi_method"]):
                raise RuntimeError("%s: %d anchors and mask origin %r, but dataset_table.csv records %d and %r"
                                   % (name, len(anchors), origin, int(table.loc[name, "anchors"]), table.loc[name, "roi_method"]))
            vis = (img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)).copy()
            cnt, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, (255, 255, 0), 2)
            for x, y, r, th in anchors:
                cv2.circle(vis, (int(round(x)), int(round(y))), int(round(r)), (0, 255, 0), 1)
            tiles.append(cv2.resize(vis, (EXAMPLE_TILE, EXAMPLE_TILE), interpolation=cv2.INTER_AREA))
            rows.append({"row": len(sheet) + 1, "column": len(tiles), "name": name, "modality": mod,
                         "dataset": manifest[name].get("dataset", ""), "added": manifest[name].get("added", ""),
                         "roi_method": origin, "anchors": len(anchors)})
        sheet.append(tiles)
    if not rows or min(len(t) for t in sheet) < EXAMPLE_COLUMNS:
        # quick check (one image per modality) or a dataset without added images: the figure needs the complete dataset
        print("[make_figures] fig_dataset_examples needs %d added images per modality; not written" % EXAMPLE_COLUMNS, flush=True)
        return
    os.makedirs(os.path.join(FIG, "data"), exist_ok=True)
    out = np.vstack([np.hstack(t) for t in sheet])
    cv2.imwrite(os.path.join(FIG, "fig_dataset_examples.jpg"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, EXAMPLE_QUALITY])
    pd.DataFrame(rows).to_csv(os.path.join(FIG, "data", "fig_dataset_examples.csv"), index=False)
    INDEX.append({"kind": "figure", "name": "fig_dataset_examples",
                  "note": "examples of the dataset (images added for the revision): ROI contour and anchors"})


# ---------------------------------------------------------------- tables
def _pct(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = 100.0 * df[c]
    return df


def split_heading(text):
    """A heading on two lines, broken at the space nearest to its middle (LaTeX math stays in one piece)."""
    cuts = [i for i, ch in enumerate(text) if ch == " " and text[:i].count("$") % 2 == 0]
    if not cuts:
        return _tex(text)
    i = min(cuts, key=lambda j: abs(j - len(text) / 2.0))
    return stack(text[:i], text[i + 1:])


def headings(cols, keep=()):
    """{column: heading on two lines} for wide tables, so that the scaling to the text width stays moderate."""
    return {c: split_heading(str(c)) for c in cols if c not in keep and " " in str(c)}


ALARM = "Alarm: trials in which the integrity code raises an alarm."
STORAGE_LABEL = {"modality": "Modality", "bytes_shares": "Shares", "bytes_anchors": "Anchors", "bytes_template": "Relocation template",
                 "bytes_roi_mask_png": "ROI mask (PNG)", "bytes_integrity_code": "Integrity code", "bytes_total": "Total"}
PHASE_LABEL = {"protect": "Protection", "verify": "Verification"}
STAGE_LABEL = {"zero_watermark": "Zero-watermark shares", "path1_watermark": "Path 1 (watermark)", "path2_payload": "Path 2 (payload)",
               "registration_template": "Relocation template", "total": "Total"}
OVERWRITE_LABEL = {"owner_record_on_overwritten_image": "Owner's record, overwritten image",
                   "owner_record_on_owner_image": "Owner's record, owner's image",
                   "second_party_record_on_overwritten_image": "Second party's record, overwritten image",
                   "second_party_record_on_owner_image": "Second party's record, owner's image"}
# Statistics of experiments/e6_security.py (part "leakage"), named after their definition in that file.  z: the K shares of
# one image; the table gives mean, minimum and maximum over the images (last row: over the pairs of images).
LEAKAGE_LABEL = {
    "share_balance": "Fraction of ones in the shares of an image",                                 # z.mean()
    "share_balance_dev": "Largest deviation of a share's fraction of ones from 0.5",               # max_i |mean(z_i) - 0.5|
    "corr_share_wm": "Absolute correlation of a share and the watermark",                          # mean_i |corr(z_i, W)|
    "corr_share_scrambled_wm": "Absolute correlation of a share and the scrambled watermark",      # mean_i |corr(z_i, W_s)|
    "hd_between_shares": "Hamming distance between the shares of one image",                       # mean over the pairs (i, j)
    "wm_ones": "Fraction of ones in the watermark",
    "scrambled_balance": "Fraction of ones in the scrambled watermark",
    "hd_between_images": "Hamming distance between the first shares of different images"}          # first 256 bits of z_1
ROI_BASE = {"rule": "Rule", "annotation": "Dataset annotation", "model": "Segmentation model"}
REFERENCE_LABEL = {"expert annotation": "Expert annotation", "model": "Segmentation model"}


def storage_columns(cols):
    return [STORAGE_LABEL.get(c, str(c).replace("bytes_", "").replace("_", " ").capitalize()) for c in cols]


def _roi_parts(code):
    """('rule', None) for 'rule:body', ('rule', 'enlarged') for 'expert:enlarged(rule:body)'."""
    m = re.fullmatch(r"expert:(\w+)\((.*)\)", str(code).strip())
    return (m.group(2) if m else str(code).strip()).split(":")[0], (m.group(1) if m else None)


def roi_origin(code):
    """Readable origin of an ROI mask: 'Rule', 'Dataset annotation, enlarged by the physician', 'Segmentation model', ...
    The manuscript calls the person who reviewed the masks a physician; 'reviewer' is kept for the referees of the journal."""
    base, change = _roi_parts(code)
    return ROI_BASE.get(base, base.capitalize()) + (", %s by the physician" % change if change else "")


def roi_origin_counts(codes):
    """Origins of the masks of one modality with their numbers of images, e.g. 'Rule (48 + 1 enlarged + 1 redrawn)':
    masks used as generated, plus the masks that the reviewing physician enlarged or redrew."""
    n = {}
    for code in codes:
        base, change = _roi_parts(code)
        n.setdefault(base, {}).setdefault(change, 0)
        n[base][change] += 1
    out = []
    for base, c in sorted(n.items(), key=lambda kv: -sum(kv[1].values())):
        terms = (["%d" % c[None]] if None in c else []) + ["%d %s" % (c[k], k) for k in sorted(k for k in c if k)]
        label = ROI_BASE.get(base, base.capitalize())
        out.append("%s (%s)" % (label if not out else label[0].lower() + label[1:], " + ".join(terms)))
    return "; ".join(out)


def mask_change(code):
    """'dilate:4' -> 'Dilation by 4 px' (perturbations of the mask in experiments/e9_scale.py)."""
    kind, _, px = str(code).partition(":")
    text = {"none": "None", "dilate": "Dilation by %s px", "erode": "Erosion by %s px", "shift_x": "Shift by %s px (x)",
            "shift_y": "Shift by %s px (y)"}.get(kind)
    return str(code) if text is None else (text % px if "%s" in text else text)


def impostor_note(exp, key, unit):
    """Sentence of a caption: number of impostor trials behind the impostor columns of E4 and E5."""
    import importlib
    text = "Impostor statistics rest on %s other images per record" % word(int(importlib.import_module("experiments." + exp).N_IMPOSTORS))
    if os.path.exists(res(exp)):
        d = pd.read_csv(res(exp), usecols=list(key) + ["cls"])
        c = d[d.cls == "impostor"].groupby(list(key)).size()
        if len(c):
            text += (" (%s impostor trials per %s)" % (thousands(c.max()), unit) if c.min() == c.max() else
                     " (%s to %s impostor trials per %s)" % (thousands(c.min()), thousands(c.max()), unit))
    return text + "."


def tab_fidelity(cfg):
    t = load("e1_fidelity", "table_fidelity_by_modality.csv")
    t["modality"] = t.modality.map(modality)
    t = t.rename(columns={"modality": "Modality", "roi_fraction": "ROI share", "psnr_global": "PSNR (dB)", "psnr_roni": "RONI PSNR (dB)",
                          "ssim": "SSIM", "roi_changed_pixels": "Changed ROI pixels", "max_abs_diff": "Largest change",
                          "repetition": "Repetition", "slots": "Slots"})
    table(t, "tab_fidelity", "Visual quality, ROI preservation, and embedding capacity of the protected images per modality "
          "(ROI PSNR is infinite for every image).", digits={"ROI share": 2, "PSNR (dB)": 2, "RONI PSNR (dB)": 2, "SSIM": 3,
                                                              "Changed ROI pixels": 0, "Largest change": 1, "Repetition": 2, "Slots": 0})
    f = res("e1_fidelity", "table_colour.csv")
    if os.path.exists(f):
        c = pd.read_csv(f)
        c["modality"] = c.modality.map(modality)
        c = c[["modality", "psnr_global_mean", "psnr_r_mean", "psnr_g_mean", "psnr_b_mean", "max_abs_dcb_max", "max_abs_dcr_max",
               "delta_e_mean_roni_mean", "delta_e_max_max"]]
        c.columns = ["Modality", "PSNR (dB)", "PSNR R", "PSNR G", "PSNR B", r"Max $|\Delta C_b|$", r"Max $|\Delta C_r|$",
                     r"Mean $\Delta E$ (RONI)", r"Max $\Delta E$"]
        table(c, "tab_colour", "Fidelity of the color modalities: per-channel PSNR, largest chrominance deviation, and CIELAB "
              "color difference.", digits=2)           # file name and label keep the spelling of the first package
    s = load("e1_fidelity", "table_record_storage.csv")
    s[s.columns[0]] = s[s.columns[0]].map(modality)
    s.columns = storage_columns(s.columns)
    table(s, "tab_record_storage", "Size of the registration record (bytes) per modality.", digits=0)


def tab_robustness(cfg):
    df = load("e2_robustness")
    per, grp, mod = E2.summarise(df, cfg)
    names = {"label": "Attack", "param": "Setting", "nc": "NC", "ber_zero": r"BER$_{\mathrm{Zero}}$", "ber_roni": r"BER$_{\mathrm{RONI}}$",
             "s_final": r"$S_{\mathrm{final}}$", "own": "Own. (\\%)", "accept": "Auth. (\\%)"}
    cap = {"conventional": "conventional signal-processing attacks", "geometric": "geometric attacks", "compound": "compound attacks"}
    dg = {"NC": 4, names["ber_zero"]: 4, names["ber_roni"]: 4, names["s_final"]: 4, "Own. (\\%)": 1, "Auth. (\\%)": 1}
    for g in ("conventional", "geometric", "compound"):
        d = _pct(per[per.group == g], ["own", "accept"])[list(names)].rename(columns=names)
        d["Setting"] = d.Setting.map(compound_setting if g == "compound" else units)
        table(d, "tab_robustness_" + g, "Robustness of both verification paths under %s (mean over the %d host images). "
              "Own.: ownership-level acceptance; Auth.: dual-path acceptance." % (cap[g], df.name.nunique()), digits=dg)
    g2 = _pct(grp.reset_index(), ["own", "accept", "reloc_fail"])[["group", "nc", "ber_zero", "ber_roni", "s_final", "own", "accept", "reloc_fail"]].copy()
    g2["group"] = g2.group.map(lambda g: GROUP_LABEL.get(g, g))
    g2.columns = ["Attack group", "NC", names["ber_zero"], names["ber_roni"], names["s_final"], "Own. (\\%)", "Auth. (\\%)", "Reloc. failures (\\%)"]
    table(g2, "tab_robustness_groups", "Summary of the robustness experiment per attack group. " + OWN_AUTH +
          " Reloc. failures: trials with a relocation error above %g px." % E2.RELOC_FAIL_PX, digits=dict(dg, **{"Reloc. failures (\\%)": 2}))
    m2 = _pct(mod.reset_index(), ["own", "accept"])[["modality", "nc", "ber_zero", "ber_roni", "s_final", "own", "accept"]].copy()
    m2["modality"] = m2.modality.map(modality)
    m2.columns = ["Modality", "NC", names["ber_zero"], names["ber_roni"], names["s_final"], "Own. (\\%)", "Auth. (\\%)"]
    table(m2, "tab_robustness_modality", "Robustness per imaging modality (mean over the 69 attack settings). " + OWN_AUTH, digits=dg)
    r = _pct(E2.relocation_table(df, cfg), ["aligned_rate", "fail_rate", "unconfirmed_rate"])
    r = r[["group", "label", "n", "aligned_rate", "err_mean", "err_max", "fail_rate", "unconfirmed_rate", "consensus_min"]].copy()
    r["group"] = r.group.map(lambda g: GROUP_LABEL.get(g, g))
    r.columns = ["Group", "Attack", "Trials", "Re-aligned (\\%)", "Mean error (px)", "Max error (px)", "Failures (\\%)", "Not confirmed (\\%)",
                 "Min consensus"]
    table(r, "tab_relocation", "Post-attack relocation: share of trials in which a non-identity alignment was selected, relocation error "
          "with respect to the true attack geometry, failures (error above %.0f px), and trials whose consensus fell below the "
          "confirmation level." % E2.RELOC_FAIL_PX, digits={"Trials": 0, "Re-aligned (\\%)": 1, "Mean error (px)": 3, "Max error (px)": 2,
                                                            "Failures (\\%)": 2, "Not confirmed (\\%)": 2, "Min consensus": 3},
          sep=("Trials",))


def tab_decision(cfg):
    pos, neg = load("e2_robustness"), load("e3_decision")
    a, tau, tau_w = float(cfg.decision.alpha), float(cfg.decision.tau), float(cfg.decision.tau_w)
    rows = []
    desc = {"genuine": "Protected image, attacked", "impostor": "Other protected image", "wrong_key": "Wrong keys", "wrong_kw": "Wrong scrambling key",
            "false_claim": "False ownership claim", "roi_substitution": "ROI substituted", "roni_replacement": "RONI replaced",
            "roni_wipe": "RONI flattened", "unprotected": "Unprotected original", "same_content": "Same lesion, other view"}
    frames = [("genuine", pos[pos.attack != "none"])] + [(c, neg[neg.cls == c]) for c in desc if c != "genuine" and (neg.cls == c).any()]
    for c, d in frames:
        d = X.decide(d, cfg)                                   # both levels, nested (scheme.decide)
        rows.append({"Class": desc[c], "Trials": len(d), r"$S_w$ mean": d.s_w.mean(), r"$S_w$ min": d.s_w.min(), r"$S_w$ max": d.s_w.max(),
                     r"$S_f$ mean": d.s_f.mean(), r"$S_f$ max": d.s_f.max(), r"$S_{\mathrm{final}}$ max": d.s_final.max(),
                     "Own. (\\%)": 100 * d.own.mean(), "Auth. (\\%)": 100 * d.accept.mean()})
    table(pd.DataFrame(rows), "tab_decision_classes", "Scores and acceptance of genuine and non-genuine trials at the ownership level "
          "($S_w \\geq %.2f$) and at the dual-path level ($S_w \\geq %.2f$ and $S_{\\mathrm{final}} \\geq %.2f$, $\\alpha = %.1f$)."
          % (tau_w, tau_w, tau, a), digits={"Trials": 0, "Own. (\\%)": 1, "Auth. (\\%)": 1}, sep=("Trials",))
    imp = X.decide(neg[neg.cls == "impostor"], cfg)    # ownership level by modality: images of one source share structures
    imp["same"] = imp.modality == imp.other.str.rsplit("_", n=1).str[0]
    groups = [("Another modality", imp[~imp.same])] + [("Same modality: " + modality(m), g) for m, g in imp[imp.same].groupby("modality")]
    mrows = [{"Presented image": lab, "Trials": len(g), r"$S_w$ mean": g.s_w.mean(), r"$S_w$ max": g.s_w.max(),
              r"BER$_{\mathrm{Zero}}$ mean": g.ber_zero.mean(), "Consensus mean": g.consensus.mean(),
              "Own. (\\%)": 100 * g.own.mean(), "Auth. (\\%)": 100 * g.accept.mean()}
             for lab, g in groups + [("All impostor trials", imp)] if len(g)]
    table(pd.DataFrame(mrows), "tab_impostor_modality", "Impostor trials (another protected image is presented to a record) by the "
          "modality of the presented image.  Own.: accepted at the ownership level ($S_w \\geq %.2f$); Auth.: accepted at the "
          "dual-path level ($S_w \\geq %.2f$ and $S_{\\mathrm{final}} \\geq %.2f$)." % (tau_w, tau_w, tau),
          digits={"Trials": 0, r"$S_w$ mean": 3, r"$S_w$ max": 3, r"BER$_{\mathrm{Zero}}$ mean": 3, "Consensus mean": 3,
                  "Own. (\\%)": 2, "Auth. (\\%)": 2}, sep=("Trials",))
    al = load("e3_decision", "table_alpha.csv")
    al = _pct(al[(al.alpha * 20).round() % 2 == 0], ["tpr_all", "tpr_conventional", "tpr_geometric", "tpr_compound"])
    al = al[["alpha", "neg_max", "tau_zero_fa", "tpr_all", "tpr_conventional", "tpr_geometric", "tpr_compound", "auc"]]
    al.columns = [r"$\alpha$", "Largest non-genuine score", r"$\tau_{\mathrm{final}}$ (zero false acc.)", "Acc. all (\\%)", "Acc. conv. (\\%)", "Acc. geom. (\\%)",
                  "Acc. comp. (\\%)", "AUC"]
    table(al, "tab_alpha", "Effect of the fusion weight $\\alpha$: largest score of a non-genuine trial, smallest threshold without false "
          "acceptance (margin 0.02), and the resulting genuine acceptance.  The analysis concerns the fused score "
          "$S_{\\mathrm{final}}$ alone: the condition $S_w \\geq \\tau_w$ of the dual-path level is not applied.",
          digits={r"$\alpha$": 1, "Largest non-genuine score": 3, r"$\tau_{\mathrm{final}}$ (zero false acc.)": 2, "Acc. all (\\%)": 1, "Acc. conv. (\\%)": 1,
                  "Acc. geom. (\\%)": 1, "Acc. comp. (\\%)": 1, "AUC": 3}, head=headings(al.columns))
    f = res("e3_decision", "table_ownership_operating_points.csv")
    if os.path.exists(f):
        tab_ownership_points(pd.read_csv(f), cfg)


def tab_ownership_points(op, cfg):
    """Operating points of the ownership level: one column per value of tau_w.  Genuine trials as
    acceptance rate, non-genuine trials as number of accepted trials with the rate in brackets."""
    taus = sorted(op.tau_w.unique())
    cls = {"impostor": "Other protected image", "wrong_key": "Wrong keys", "wrong_kw": "Wrong scrambling key",
           "roi_substitution": "ROI substituted"}
    lab = {("genuine", "clean and attacked"): "Genuine, clean and attacked", ("genuine", "attacked"): "Genuine, attacked",
           ("non-genuine", "four ownership classes"): "Non-genuine, four classes", ("impostor", "another modality"): "Impostor, another modality"}
    rows = []
    for (kind, subset), g in op.groupby(["kind", "subset"], sort=False):
        if kind == "non-genuine, record of modality":
            continue                                           # kept in the CSV of E3; the table lists the impostors per modality
        name = lab.get((kind, subset)) or {"genuine, attacked": "Genuine, attacked: %s" % modality(subset),
                                           "non-genuine": "Non-genuine: %s" % cls.get(subset, subset),
                                           "impostor, same modality": "Impostor, same modality: %s" % modality(subset)}[kind]
        g = g.set_index("tau_w")
        row = {"Set of trials": name, "Trials": int(g.trials.iloc[0])}
        for t in taus:
            row[r"$\tau_w$ = %.2f" % t] = ("%.2f" % (100 * g.rate[t])) if kind.startswith("genuine") else \
                "%d (%.2f)" % (g.accepted[t], 100 * g.rate[t])
        rows.append(row)
    table(pd.DataFrame(rows), "tab_ownership_operating_points", "Operating points of the ownership level ($S_w \\geq \\tau_w$).  Genuine "
          "trials: acceptance (\\%%).  Non-genuine trials of the four classes that concern the ownership level, and impostor trials by "
          "the modality of the presented image: number of accepted trials, with the rate (\\%%) in brackets.  Configured value: "
          "$\\tau_w = %.2f$." % float(cfg.decision.tau_w), digits={"Trials": 0},
          sep=["Trials"] + [r"$\tau_w$ = %.2f" % t for t in taus])


def tab_clearance_control(cfg):
    """Control of the anchor-clearance rule (experiments/e3_clearance_control.py)."""
    t = load("e3_clearance_control", "table_clearance_control.csv")
    src = json.load(open(res("e3_clearance_control", "sources.json")))
    v = {(r.section, r.quantity): r for r in t.itertuples()}
    pct = lambda x, nd=2: ("%." + str(nd) + "f") % (100 * float(x))
    rows = []

    def add(label, r, fmt):
        rows.append({"Quantity": label, "Trials": int(r.trials), "Without the rule": fmt(r.without_rule), "With the rule": fmt(r.with_rule)})

    add("Eligible images", v[("dataset", "eligible images")], lambda x: "%d" % float(x))
    add("Changed ROI pixels", v[("fidelity", "changed ROI pixels, all images")], lambda x: "%d" % float(x))
    add("PSNR (dB), mean", v[("fidelity", "PSNR (dB), mean")], lambda x: "%.2f" % float(x))
    add("Genuine, attacked: $S_w$ mean", v[("genuine, attacked", "S_w, mean")], lambda x: "%.4f" % float(x))
    add("Genuine, attacked: $S_w$ first percentile", v[("genuine, attacked", "S_w, first percentile")], lambda x: "%.4f" % float(x))
    for r in t[(t.section == "genuine, attacked") & t.quantity.str.startswith("ownership acceptance")].itertuples():
        add("Genuine, attacked: ownership acceptance (\\%%), $\\tau_w$ = %s" % r.quantity.rsplit("= ", 1)[1], r, pct)
    for r in t[(t.section == "genuine, attacked") & t.quantity.str.startswith("dual-path acceptance")].itertuples():
        add("Genuine, attacked: dual-path acceptance (\\%)", r, pct)
    own = t[t.section == "ownership level, non-genuine"]
    for r in own[own.quantity.str.startswith("accepted")].itertuples():
        tw = r.quantity.rsplit("= ", 1)[1]
        rate = v[("ownership level, non-genuine", "false acceptance rate, tau_w = %s" % tw)]
        rows.append({"Quantity": "Non-genuine, ownership level: accepted, $\\tau_w$ = %s" % tw, "Trials": int(r.trials),
                     "Without the rule": "%d (%s)" % (float(r.without_rule), pct(rate.without_rule, 3)),
                     "With the rule": "%d (%s)" % (float(r.with_rule), pct(rate.with_rule, 3))})
    sm = t[t.section.str.startswith("impostor of the same modality")]
    tw = sm.section.iloc[0].rsplit("= ", 1)[1]
    for r in sm[sm.quantity.str.endswith(", accepted")].itertuples():
        m = r.quantity.rsplit(",", 1)[0]
        rate = v[(r.section, "%s, rate" % m)]
        rows.append({"Quantity": "Impostor of the same modality, %s: accepted, $\\tau_w$ = %s" % (modality(m), tw), "Trials": int(r.trials),
                     "Without the rule": "%d (%s)" % (float(r.without_rule), pct(rate.without_rule)),
                     "With the rule": "%d (%s)" % (float(r.with_rule), pct(rate.with_rule))})
    for r in t[t.section.str.startswith("impostor of another modality")].itertuples():
        add("Impostor of another modality: accepted, $\\tau_w$ = %s" % tw, r, lambda x: "%d" % float(x))
    add("Non-genuine, dual-path level: accepted", v[("dual-path level, non-genuine", "accepted, all classes")], lambda x: "%d" % float(x))
    add("Non-genuine: largest $S_{\\mathrm{final}}$", v[("dual-path level, non-genuine", "largest S_final, all classes")], lambda x: "%.4f" % float(x))
    add("ROI substituted: largest $S_{\\mathrm{final}}$", v[("dual-path level, non-genuine", "largest S_final, roi_substitution")],
        lambda x: "%.4f" % float(x))
    d = src["decision"]
    table(pd.DataFrame(rows), "tab_clearance_control", "Control of the anchor-clearance rule: the preparation, fidelity, robustness, and decision experiments without the rule "
          "(clearance %g px) and with the rule (clearance %g px) on the same %d images.  Accepted trials are given as a number with the "
          "rate (\\%%) in brackets.  Ownership level: $S_w \\geq \\tau_w$; dual-path level as defined for the trial: "
          "$S_{\\mathrm{final}} \\geq %.2f$ with $\\alpha = %.1f$." % (src["without_rule"]["clearance"], src["with_rule"]["clearance"],
                                                                 src["trials"]["images"], d["tau"], d["alpha"]), digits={"Trials": 0},
          sep=("Trials", "Without the rule", "With the rule"))
    c = load("e3_clearance_control", "table_clearance_criteria.csv")
    c = c[["criterion", "statement", "without_rule", "with_rule", "measured", "required", "met"]]
    c.columns = ["No.", "Criterion fixed before the trial", "Without the rule", "With the rule", "Measured", "Required", "Met"]
    # the statements are sentences: paragraph columns keep the table inside the text width (it was 1,240 pt wide)
    para = "".join(r">{\raggedright\arraybackslash}p{%dpt}" % w for w in (140, 80, 80, 58, 58))
    table(c, "tab_clearance_criteria", "Criteria fixed before the trial of the anchor-clearance rule, and their outcome.", digits={"No.": 0},
          colspec="c" + para + "c", tabcolsep=4)


def tab_xray_heldout(cfg):
    """Held-out check of the anatomical ROI rule (experiments/e0_xray_heldout.py)."""
    s = _pct(load("e0_xray_heldout", "table_xray_heldout_summary.csv"), ["coverage_mean", "coverage_min"])
    s = s[["modality", "roi_method", "films", "with_reference", "coverage_mean", "coverage_min", "fully_covered",
           "coverage_at_least_0.999", "eligible", "roi_fraction_mean", "roi_fraction_min", "roi_fraction_max"]].copy()
    s["modality"], s["roi_method"] = s.modality.map(modality), s.roi_method.map(roi_origin)
    s.columns = ["Modality", "ROI origin", "Films", "With annotation", "Coverage (\\%)", "Coverage, min (\\%)", "Fully covered",
                 "Coverage of 99.9\\% or more", "Eligible", "ROI share", "ROI share (min)", "ROI share (max)"]
    table(s, "tab_xray_heldout", "Anatomical ROI rule on chest radiographs that are not part of the dataset: share of the manual "
          "lung-field annotation that lies inside the ROI, and eligibility of the films for protection.",
          digits={"Films": 0, "With annotation": 0, "Coverage (\\%)": 2, "Coverage, min (\\%)": 2, "Fully covered": 0,
                  "Coverage of 99.9\\% or more": 0, "Eligible": 0, "ROI share": 3, "ROI share (min)": 3, "ROI share (max)": 3},
          head=headings(s.columns, keep=("Modality", "ROI origin")), tabcolsep=4)


def tab_ablation(cfg):
    t = load("e4_ablation", "table_ablation.csv")
    n_img = int(t.n_images.max())
    t["variant"] = t.variant.map(VARIANT_LABEL)
    t["removed_module"] = t.removed_module.replace("-", "--").map(lambda c: c[:1].upper() + c[1:])
    t = _pct(t, ["own", "accept", "reloc_fail"])[["variant", "removed_module", "psnr", "nc", "ber_zero", "ber_roni", "own", "accept",
                                                  "reloc_fail", "imp_nc_max", "margin_nc"]]
    t.columns = ["Variant", "Removed / replaced module", "PSNR (dB)", "NC", r"BER$_{\mathrm{Zero}}$", r"BER$_{\mathrm{RONI}}$", "Own. (\\%)",
                 "Auth. (\\%)", "Reloc. fail. (\\%)", "Impostor NC max", "Margin"]
    cap = ("Module-level ablation on the full attack suite (69 settings, %d images). " % n_img + OWN_AUTH +
           " Reloc. fail.: trials with a relocation error above %g px." % E2.RELOC_FAIL_PX +
           " Margin: first percentile of the genuine NC minus the largest impostor NC. " + impostor_note("e4_ablation", ["variant"], "variant"))
    table(t, "tab_ablation", cap, digits={"PSNR (dB)": 2, "NC": 4, r"BER$_{\mathrm{Zero}}$": 4, r"BER$_{\mathrm{RONI}}$": 4,
                                          "Own. (\\%)": 1, "Auth. (\\%)": 1, "Reloc. fail. (\\%)": 2, "Impostor NC max": 3, "Margin": 3},
          head=headings(t.columns, keep=("Variant",)), tabcolsep=4)


def tab_sensitivity(cfg):
    t = load("e5_sensitivity", "table_sweeps.csv")
    # notation of the manuscript (table of symbols).  The sweep "digest_bits" varies digest.max_bits, the limit on the total number
    # K n_d of digest bits (126, 256, 504 give n_d = 14, 28, 56), so its values are not values of n_d.
    name = {"K": "$K$", "delta": r"$\Delta$", "sigma": r"$\sigma_s$", "n_low": "$q$", "gamma": r"$\gamma$",
            "digest_bits": "Limit on the digest bits $K n_d$", "template": "Template points $n_T$",
            "clearance": r"Anchor clearance $g_{\mathrm{a}}$ (px)"}
    t["Parameter"] = t.sweep.map(name)
    t = _pct(t, ["own", "accept"])[["Parameter", "value", "psnr", "nc", "nc_min", "ber_zero", "ber_roni", "own", "accept", "imp_nc_max", "margin_nc"]]
    t.columns = ["Parameter", "Value", "PSNR (dB)", "NC", "NC min", r"BER$_{\mathrm{Zero}}$", r"BER$_{\mathrm{RONI}}$", "Own. (\\%)", "Auth. (\\%)",
                 "Impostor NC max", "Margin"]
    table(t, "tab_sensitivity", "One-at-a-time parameter sensitivity on the 27-setting core suite. " + OWN_AUTH +
          " Margin: first percentile of the genuine NC minus the largest impostor NC. "
          + impostor_note("e5_sensitivity", ["sweep", "value"], "setting"), digits={
        "Value": 1, "PSNR (dB)": 2, "NC": 4, "NC min": 3, r"BER$_{\mathrm{Zero}}$": 4, r"BER$_{\mathrm{RONI}}$": 4, "Own. (\\%)": 1,
        "Auth. (\\%)": 1, "Impostor NC max": 3, "Margin": 3}, head=headings(t.columns, keep=("Parameter",)),
          cells={"Value": whole})                                 # whole numbers without '.0'; the CSV file keeps the values
    m = load("e5_sensitivity", "table_sweeps_modality.csv")
    m = m[m.sweep.isin(["K", "delta"])]
    m = _pct(m, ["own", "accept"])[["sweep", "value", "modality", "psnr", "nc", "ber_zero", "ber_roni", "own", "accept"]].copy()
    m["sweep"], m["modality"] = m.sweep.map(name), m.modality.map(modality)
    m.columns = ["Parameter", "Value", "Modality", "PSNR (dB)", "NC", r"BER$_{\mathrm{Zero}}$", r"BER$_{\mathrm{RONI}}$", "Own. (\\%)", "Auth. (\\%)"]
    # 78 rows do not fit on a page: one tabular per parameter, side by side (the parameter is the heading of its values)
    table_split(m, "tab_sensitivity_modality", "Sensitivity to $K$ and $\\Delta$ per imaging modality. " + OWN_AUTH, by="Parameter",
                first="Value", digits={"Value": 0, "PSNR (dB)": 2, "NC": 4, r"BER$_{\mathrm{Zero}}$": 4, r"BER$_{\mathrm{RONI}}$": 4,
                                       "Own. (\\%)": 1, "Auth. (\\%)": 1},
                head=headings(m.columns, keep=("Parameter", "Value", "Modality")), colspec="rl" + "c" * (len(m.columns) - 3), tabcolsep=4)


def tab_security(cfg):
    s = json.load(open(res("e6_security", "security_summary.json")))
    eff = s["smallest_effective_perturbation_exponent"]
    rows = [{"Key": "$k_%s$" % k[1:], r"Smallest effective $\delta x_0$": "$10^{-%s}$" % eff.get(k + ".x0"), r"Smallest effective $\delta\mu$": "$10^{-%s}$" % eff.get(k + ".mu"),
             "Key space (bits)": s["key_space_bits_per_key"][k]} for k in ("kw", "kp", "kf", "kd")]
    table(pd.DataFrame(rows), "tab_key_space", "Key sensitivity and key space of the four chaotic keys.", digits=1)
    ov = pd.DataFrame(s["overwrite"]).T.reset_index().rename(columns={"index": "Case"})
    ov["Case"] = ov.Case.map(lambda c: OVERWRITE_LABEL.get(c, str(c).replace("_", " ").capitalize()))
    ov = _pct(ov, ["own", "accept"])
    ov.columns = ["Case", r"$S_w$", r"$S_f$", "Own. (\\%)", "Auth. (\\%)"]
    table(ov, "tab_overwrite", "Ambiguity attack with re-embedding by a second party. " + OWN_AUTH, digits={r"$S_w$": 3, r"$S_f$": 3, "Own. (\\%)": 1, "Auth. (\\%)": 1})
    rg = _pct(load("e6_security", "table_regeneration.csv"), ["own", "accept", "tamper_alarm"])
    rg = rg[["label", "psnr", "nc", "ber_zero", "ber_roni", "own", "accept", "tamper_alarm"]]
    rg.columns = ["Regeneration surrogate", "PSNR (dB)", "NC", r"BER$_{\mathrm{Zero}}$", r"BER$_{\mathrm{RONI}}$", "Own. (\\%)", "Auth. (\\%)", "Alarm (\\%)"]
    rg["Regeneration surrogate"] = rg["Regeneration surrogate"].map(regeneration_label)
    table(rg, "tab_regeneration", "Non-learned surrogates of regeneration (concealed removal) attacks. " + OWN_AUTH + " " + ALARM, digits={
        "PSNR (dB)": 2, "NC": 4, r"BER$_{\mathrm{Zero}}$": 4, r"BER$_{\mathrm{RONI}}$": 4, "Own. (\\%)": 1, "Auth. (\\%)": 1, "Alarm (\\%)": 1})
    cm = load("e6_security", "table_chaotic_maps.csv")
    cm = _pct(cm, ["chaotic_share_full_range", "chaotic_share_r_3.6_4"])
    cm = cm[["map", "chaotic_share_full_range", "chaotic_share_r_3.6_4", "lyapunov_at_r0", "keystream_balance", "keystream_serial_corr",
             "bit_change_dx0_1e-15", "ms_per_1e5_iterations"]].copy()
    cm["map"] = cm["map"].map(map_label)
    wide, high = "Chaotic share, $\\mu \\in (0, 4]$ (\\%)", "Chaotic share, $\\mu \\in [3.6, 4]$ (\\%)"
    cm.columns = ["Map", wide, high, "Lyapunov exponent", "Key-stream balance", "Serial correlation",
                  "Bit change, $\\delta x_0 = 10^{-15}$", "ms per $10^5$ iterations"]
    # the running time is measured anew at every run of E6 and is not a result: it stays in the CSV file only
    table(cm, "tab_chaotic_maps", "Dynamical characteristics of the compared chaotic sources.", digits={
        wide: 1, high: 1, "Lyapunov exponent": 3, "Key-stream balance": 3,
        "Serial correlation": 3, "Bit change, $\\delta x_0 = 10^{-15}$": 3, "ms per $10^5$ iterations": 1},
        tex_drop=("ms per $10^5$ iterations",), head=headings(cm.columns, keep=("Map",)))
    lk = load("e6_security", "table_leakage.csv")
    lk.columns = ["Statistic", "Mean", "Min", "Max"]
    lk["Statistic"] = lk.Statistic.map(lambda c: LEAKAGE_LABEL.get(c, str(c).replace("_", " ").capitalize()))
    table(lk, "tab_leakage", "Statistics of the registered zero-watermark shares: mean, minimum, and maximum over the images (last row: "
          "over the pairs of images). Correlations are absolute values averaged over the shares of an image. Hamming distances are "
          "fractions of differing bits, and the last row compares the first 256 bits of the first share.", digits=4)


def tab_integrity(cfg):
    det = load("e7_integrity", "table_detection.csv")
    rows = []
    for post, pl in (("none", "None"), ("jpeg_70", "JPEG (QF 70)"), ("rot_+5", "Rotation by $5^{\\circ}$")):
        for op, lab in OPS:
            d = det[(det.post == post) & (det.op == op)].set_index("size")
            row = {"Manipulation": lab, "Subsequent processing": pl}
            for sz in sorted(det["size"].unique()):
                row["%d px" % sz] = 100 * d.loc[sz, "detection"]
            row["F1 (localization)"] = d.f1.mean()
            rows.append(row)
    table(pd.DataFrame(rows), "tab_integrity_detection", "Detection rate (\\%) of malicious ROI modifications by the integrity code for four "
          "sizes of the modified region, without and with subsequent benign processing.", digits={"F1 (localization)": 3, **{"%d px" % s: 1 for s in (16, 24, 32, 48)}})
    fa = _pct(load("e7_integrity", "table_false_alarms.csv"), ["false_alarm"])
    fa.columns = ["Group", "Benign processing", "False alarms (\\%)", "Trials"]
    fa["Group"] = fa.Group.map(lambda g: GROUP_LABEL.get(g, g))
    table(fa, "tab_integrity_false_alarms", "False alarms of the integrity code under content-preserving processing.",
          digits={"False alarms (\\%)": 1, "Trials": 0}, sep=("Trials",))
    rp = load("e7_integrity", "table_robust_paths_on_tampered.csv")
    rp["op"] = rp.op.map(dict(OPS))
    rp.columns = ["Manipulation", "Size (px)", r"$S_w$ min", r"$S_w$ mean", r"$S_f$ min", r"$S_f$ mean", r"BER$_{\mathrm{Zero}}$ max"]
    table(rp, "tab_integrity_robust_paths", "Scores of the two robust paths on the tampered images (no further processing).",
          digits={"Size (px)": 0, r"$S_w$ min": 3, r"$S_w$ mean": 4, r"$S_f$ min": 3, r"$S_f$ mean": 4, r"BER$_{\mathrm{Zero}}$ max": 4})


def tab_baselines(cfg):
    t = load("e8_baselines", "table_baselines_groups.csv")
    code = list(t.method)
    base = [m for m in code if m != "proposed"]
    n_img = dict(zip(t.method, t.n_images.astype(int)))
    names = {"method": "Method", "family": "Family", "psnr": "PSNR (dB)", "nc_conventional": "NC conv.", "ber_conventional": "BER conv.",
             "nc_geometric": "NC geom.", "ber_geometric": "BER geom.", "nc_compound": "NC comp.", "ber_compound": "BER comp.",
             "nc_all": "NC all", "imp_nc_max": "Impostor NC max", "imp_share_nc_above_0_9": "Impostor NC $\\geq$ 0.9 (\\%)",
             "eer": "EER (\\%)", "auc": "AUC"}
    t.insert(1, "family", t.method.map(METHOD_FAMILY))
    t["method"] = t.method.map(METHOD_LABEL)
    t = _pct(t, [c for c in ("eer", "imp_share_nc_above_0_9") if c in t.columns])[[c for c in names if c in t.columns]].rename(columns=names)
    cap = ("Comparison with %s re-implemented baselines from %s method families on the same images, watermark, keys, attack settings, "
           "and metrics. The suffixes conv., geom., and comp. denote the conventional, geometric, and compound attack groups. "
           "The zero-watermarking baselines do not modify the image, so no PSNR is reported for them."
           % (word(len(base)), word(len({METHOD_FAMILY[m] for m in base}))))
    n_all = max(n_img.values())
    if n_img.get("roni_qim", n_all) < n_all:
        cap += (" The RONI baseline was evaluated on %d of the %d images, because the RONI of %s images cannot hold the watermark."
                % (n_img["roni_qim"], n_all, word(n_all - n_img["roni_qim"])))
    f = res("e8_baselines", "impostor_trials.csv")
    if os.path.exists(f):                                       # number of impostor trials behind the last columns
        n_imp = pd.read_csv(f, usecols=["method"]).method.value_counts()
        zw = sorted({int(n_imp[m]) for m in base if m in n_imp.index})
        if len(zw) == 1 and "proposed" in n_imp.index:
            cap += (" The impostor statistics rest on %s trials for each zero-watermarking baseline and on %s trials for the proposed "
                    "framework." % (thousands(zw[0]), thousands(n_imp["proposed"])))
    dg = {c: 4 for c in t.columns}
    dg.update({"PSNR (dB)": 2, "Impostor NC $\\geq$ 0.9 (\\%)": 2, "EER (\\%)": 2})
    # the family and the headings are set on two lines: with fourteen columns the table would otherwise be scaled to 58 %
    head = {c: stack(*c.split(" ", 1)) for c in t.columns if c not in ("Method", "Family", "AUC") and not c.startswith("Impostor")}
    head.update({"Impostor NC max": stack("Impostor", "NC max"), "Impostor NC $\\geq$ 0.9 (\\%)": stack("Impostor NC", "$\\geq$ 0.9 (\\%)")})
    table(t, "tab_baselines", cap, digits=dg, head=head, tabcolsep=3.5,
          cells={"Family": lambda v: v if " " not in v or v == "This work" else stack(*v.split(" ", 1))})


def tab_scale(cfg):
    spec = [("resolution", "Image size", "Effect of the image resolution (core suite)."),
            ("wm_size", "Watermark size", "Effect of the watermark size (core suite)."),
            ("roi_size", "ROI ellipse axis ratio", "Effect of the ROI size: central elliptical ROI (core suite)."),
            ("roi_mask", "Mask perturbation", "Segmentation errors: the mask used for protection is perturbed with respect to the reference mask.")]
    first_digits = {"resolution": 0, "wm_size": 0, "roi_size": 1}
    for part, first, cap in spec:
        f = res("e9_scale", "table_%s.csv" % part)
        if not os.path.exists(f):
            continue
        t = _pct(pd.read_csv(f), ["own", "accept"])
        keep = ["setting", "n_images", "capacity_errors", "psnr", "repetition"] + [c for c in ("roi_fraction", "ref_roi_changed_pixels") if c in t.columns] + \
               ["nc", "nc_min", "ber_zero", "ber_roni", "own", "accept"]
        t = t[keep].copy()
        if part == "roi_mask":
            t["setting"] = t.setting.map(mask_change)
        ren = {"setting": first, "n_images": "Images", "capacity_errors": "Capacity errors", "psnr": "PSNR (dB)", "repetition": "Repetition",
               "roi_fraction": "ROI share", "ref_roi_changed_pixels": "Changed reference-ROI pixels", "nc": "NC", "nc_min": "NC min",
               "ber_zero": r"BER$_{\mathrm{Zero}}$", "ber_roni": r"BER$_{\mathrm{RONI}}$", "own": "Own. (\\%)", "accept": "Auth. (\\%)"}
        t = t.rename(columns=ren)
        dg = {"Images": 0, "Capacity errors": 0, "PSNR (dB)": 2, "Repetition": 2, "ROI share": 2, "Changed reference-ROI pixels": 0,
              "NC": 4, "NC min": 3, r"BER$_{\mathrm{Zero}}$": 4, r"BER$_{\mathrm{RONI}}$": 4, "Own. (\\%)": 1, "Auth. (\\%)": 1}
        if part in first_digits:                               # sizes are whole numbers, the axis ratio has one decimal
            dg[first] = first_digits[part]
        table(t, "tab_scale_" + part, cap + " " + OWN_AUTH, digits=dg,
              head=headings(t.columns, keep=(first,)) if part == "roi_mask" else None, tabcolsep=4 if part == "roi_mask" else None)
    f = res("e9_scale", "table_mask_sync.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        t[t.columns[0]] = t[t.columns[0]].map(mask_change)
        t.columns = ["Mask displacement at verification", "NC", r"BER$_{\mathrm{RONI}}$", r"$S_f$", "Slots (reference)", "Slots (used)"]
        table(t, "tab_scale_mask_sync", "Payload path when the slot layout is re-derived from a displaced mask instead of the stored one.",
              digits={"NC": 4, r"BER$_{\mathrm{RONI}}$": 3, r"$S_f$": 3, "Slots (reference)": 0, "Slots (used)": 0})


def tab_runtime(cfg):
    t = pd.read_csv(res("e9_scale", "table_timing_ms.csv"))
    t["phase"] = t.phase.map(lambda c: PHASE_LABEL.get(c, str(c).capitalize()))
    t["stage"] = t.stage.map(lambda c: STAGE_LABEL.get(c, str(c).replace("_", " ").capitalize()))
    t = t.rename(columns={"phase": "Phase", "stage": "Stage"})
    t.columns = [c if c in ("Phase", "Stage") else "$%s \\times %s$ (ms)" % (c, c) for c in t.columns]
    table(t, "tab_runtime", "Running time per stage (single thread).", digits=1)
    m = pd.read_csv(res("e9_scale", "table_memory_mb.csv"))
    m.columns = ["Phase"] + ["$%s \\times %s$ (MB)" % (c, c) for c in m.columns[1:]]
    m["Phase"] = m.Phase.map(lambda c: PHASE_LABEL.get(c, str(c).capitalize()))
    table(m, "tab_memory", "Peak traced memory of protection and verification.", digits=1)
    s = pd.read_csv(res("e9_scale", "table_storage_bytes.csv"))
    s.columns = ["Image size"] + storage_columns(s.columns[1:])
    table(s, "tab_storage", "Size of the registration record (bytes).", digits=0)


def tab_dataset(cfg):
    """Composition of the dataset, agreement of the ROI masks with reference annotations and
    outcome of the clinical review of the masks."""
    s = load("e0_prepare", "table_dataset_summary.csv")
    s = s.rename(columns={s.columns[0]: "modality"})
    t = s[["modality", "images", "colour", "roi_rule", "roi_fraction", "roi_fraction_min", "roi_fraction_max", "slots",
           "repetition", "repetition_min"]].copy()
    t["roi_rule"] = t.roi_rule.fillna("").astype(str)
    f = res("e0_prepare", "dataset_table.csv")
    if os.path.exists(f):                                       # numbers of images per origin, from the table of the images
        per = pd.read_csv(f, usecols=["modality", "roi_method"]).groupby("modality").roi_method.apply(roi_origin_counts)
        t["roi_rule"] = [per.get(m, "") for m in t.modality]
    else:
        t["roi_rule"] = t.roi_rule.map(lambda c: "; ".join(dict.fromkeys(roi_origin(x) for x in c.split(", "))) if c else "")
    t["modality"] = t.modality.map(modality)
    t.columns = ["Modality", "Images", "Color", "ROI origin", "ROI share", "ROI share (min)", "ROI share (max)", "Slots", "Repetition",
                 "Repetition (min)"]
    table(t, "tab_dataset", "Composition of the dataset: number of images, number of color images, origin of the ROI masks, share of "
          "the image covered by the ROI, number of embedding slots, and repetition factor of the payload. ROI origin: number of masks "
          "used as generated, plus the masks that the reviewing physician enlarged or redrew.",
          digits={"Images": 0, "Color": 0, "ROI share": 3, "ROI share (min)": 3, "ROI share (max)": 3, "Slots": 0, "Repetition": 2,
                  "Repetition (min)": 2}, head=headings(t.columns, keep=("Modality", "ROI origin")), tabcolsep=4,
          cells={"ROI origin": lambda v: stack(*[q + (";" if i < v.count("; ") else "") for i, q in enumerate(v.split("; "))]) if v else ""})
    f = res("e0_prepare", "table_roi_validation.csv")
    if os.path.exists(f):
        v = _pct(pd.read_csv(f), ["coverage_mean", "coverage_min"])
        v = v[["modality", "roi_method", "reference", "images", "coverage_mean", "coverage_min", "fully_covered", "dice"]].copy()
        v["modality"], v["roi_method"] = v.modality.map(modality), v.roi_method.map(roi_origin)
        v["reference"] = v.reference.map(lambda c: REFERENCE_LABEL.get(c, str(c).capitalize()))
        v.columns = ["Modality", "ROI origin", "Reference", "Images", "Coverage (\\%)", "Coverage, min (\\%)", "Fully covered", "Dice"]
        table(v, "tab_roi_validation", "Agreement of the ROI masks with reference annotations of the diagnostic region. Coverage "
              "is the share of the reference that lies inside the ROI.",
              digits={"Images": 0, "Coverage (\\%)": 1, "Coverage, min (\\%)": 1, "Fully covered": 0, "Dice": 3},
              head=headings(v.columns, keep=("Modality", "ROI origin", "Reference")),
              cells={"ROI origin": lambda c: stack(c.split(", ", 1)[0] + ",", c.split(", ", 1)[1]) if ", " in c else _tex(c)})
    f = res("e0_prepare", "table_roi_review.csv")
    if os.path.exists(f):
        r = pd.read_csv(f)
        r = r.rename(columns={r.columns[0]: "Modality"}).drop(columns=["reviewers"], errors="ignore")
        r.columns = [c.capitalize() for c in r.columns]
        r["Modality"] = r.Modality.map(modality)
        # a column of zeros says nothing: no mask is pending once the review is complete (the CSV file keeps the column)
        table(r, "tab_roi_review", "Outcome of the clinical review of the ROI masks (number of images).", digits=0,
              tex_drop=("Pending",) if "Pending" in r.columns and not r.Pending.any() else ())


def tab_regeneration_learned(cfg):
    t = _pct(load("e6b_regeneration", "table_regeneration_learned.csv"), ["own", "accept", "tamper_alarm"])
    t = t[t.attack != "ae_untrained"] if (t.attack != "ae_untrained").any() else t
    t = t[["label", "psnr", "ssim", "nc", "ber_zero", "ber_roni", "own", "accept", "tamper_alarm"]]
    t.columns = ["Regeneration model", "PSNR (dB)", "SSIM", "NC", r"BER$_{\mathrm{Zero}}$", r"BER$_{\mathrm{RONI}}$", "Own. (\\%)",
                 "Auth. (\\%)", "Alarm (\\%)"]
    table(t, "tab_regeneration_learned", "Learned regeneration attacks with pre-trained generative models. PSNR and SSIM compare "
          "the regenerated image with the protected image. " + OWN_AUTH + " " + ALARM, digits={
              "PSNR (dB)": 2, "SSIM": 3, "NC": 4, r"BER$_{\mathrm{Zero}}$": 4, r"BER$_{\mathrm{RONI}}$": 4, "Own. (\\%)": 1,
              "Auth. (\\%)": 1, "Alarm (\\%)": 1})


def tab_mos(cfg):
    t = pd.read_csv(res("e1_fidelity", "table_mos.csv"))
    t = _pct(t.rename(columns={t.columns[0]: "modality"}), ["identified", "cannot_tell"])
    t = t[["modality", "observers", "images", "ratings", "mos_protected", "mos_original", "difference", "ci95_low", "ci95_high",
           "identified", "cannot_tell"]]
    t.columns = ["Modality", "Observers", "Images", "Ratings", "MOS protected", "MOS original", "Difference", "CI low", "CI high",
                 "Identified (\\%)", "Cannot tell (\\%)"]
    table(t, "tab_mos", "Subjective quality study: mean opinion scores of the protected and of the original images, mean paired "
          "difference with its 95\\% confidence interval, and share of trials in which the processed image was identified.",
          digits={"Observers": 0, "Images": 0, "Ratings": 0, "MOS protected": 2, "MOS original": 2, "Difference": 2, "CI low": 2,
                  "CI high": 2, "Identified (\\%)": 1, "Cannot tell (\\%)": 1})


# Tables and figures that depend on optional steps (dataset audit, learned regeneration on a GPU, observer
# study, control of the anchor clearance, held-out check of the X-ray ROI).  They are produced
# when their input exists and never count as missing.
OPTIONAL = [
    ("tab_dataset", tab_dataset, [("e0_prepare", "table_dataset_summary.csv")]),
    ("fig_dataset_examples", fig_dataset_examples, [("e0_prepare", "dataset_table.csv")]),
    ("tab_xray_heldout", tab_xray_heldout, [("e0_xray_heldout", "table_xray_heldout_summary.csv")]),
    ("tab_clearance_control", tab_clearance_control, [("e3_clearance_control", "table_clearance_control.csv")]),
    ("tab_regeneration_learned", tab_regeneration_learned, [("e6b_regeneration", "table_regeneration_learned.csv")]),
    ("tab_mos", tab_mos, [("e1_fidelity", "table_mos.csv")]),
]

REGISTRY = [
    ("fig_method", fig_method, []),
    ("fig_fidelity_examples", fig_fidelity_examples, []), ("tab_fidelity", tab_fidelity, ["e1_fidelity"]),
    ("fig_robustness_paths", fig_robustness_paths, ["e2_robustness"]), ("fig_acceptance", fig_acceptance, ["e2_robustness"]),
    ("tab_robustness", tab_robustness, ["e2_robustness"]),
    ("fig_decision", fig_decision, ["e2_robustness", "e3_decision"]), ("tab_decision", tab_decision, ["e2_robustness", "e3_decision"]),
    ("fig_ablation", fig_ablation, ["e4_ablation"]), ("tab_ablation", tab_ablation, ["e4_ablation"]),
    ("fig_sensitivity", fig_sensitivity, ["e5_sensitivity"]), ("tab_sensitivity", tab_sensitivity, ["e5_sensitivity"]),
    ("fig_security", fig_security, ["e6_security"]), ("fig_chaos", fig_chaos, []), ("tab_security", tab_security, ["e6_security"]),
    ("fig_integrity", fig_integrity, ["e7_integrity"]), ("fig_integrity_examples", fig_integrity_examples, []),
    ("tab_integrity", tab_integrity, ["e7_integrity"]),
    ("fig_baselines", fig_baselines, ["e8_baselines", "e2_robustness"]), ("tab_baselines", tab_baselines, ["e8_baselines"]),
    ("fig_watermarks", fig_watermarks, ["e9_scale"]), ("fig_timing", fig_timing, ["e9_scale"]),
    ("tab_scale", tab_scale, ["e9_scale"]), ("tab_runtime", tab_runtime, ["e9_scale"]),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--only", nargs="*", default=[])
    a = p.parse_args()
    cfg = C.load_config(a.config)
    os.makedirs(FIG, exist_ok=True)
    skipped = []
    for name, fn, needs in REGISTRY:
        if a.only and name not in a.only:
            continue
        miss = [e for e in needs if not os.path.exists(res(e, "config.json"))]
        if miss:
            skipped.append((name, "results of %s are missing" % ", ".join(miss)))
            continue
        try:
            fn(cfg)
            print("[make_figures] %s" % name, flush=True)
        except Exception as e:                                   # keep going: one missing column must not block the rest
            import traceback
            skipped.append((name, "%s: %s" % (type(e).__name__, e)))
            traceback.print_exc()
    for name, fn, files in OPTIONAL:
        if a.only and name not in a.only:
            continue
        miss = [os.path.join(*f) for f in files if not os.path.exists(res(*f))]
        if miss:
            print("[make_figures] optional %s not produced (%s not available)" % (name, ", ".join(miss)))
            continue
        try:
            fn(cfg)
            print("[make_figures] %s" % name, flush=True)
        except Exception as e:
            import traceback
            skipped.append((name, "%s: %s" % (type(e).__name__, e)))
            traceback.print_exc()
    for name, why in skipped:
        print("[make_figures] skipped %s (%s)" % (name, why))
    if not a.only:
        pd.DataFrame(INDEX).to_csv(os.path.join(FIG, "figures_index.csv"), index=False)
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
