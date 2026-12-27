# Reference results

`tables/` holds the 40 result tables of the article as CSV files, as written by
`experiments/make_figures.py`. They were produced with the code of this release in the reference
environment recorded in `environment.json` (16 CPU cores, Python 3.12, NumPy 2.2.6, OpenCV 5.0.0).

To compare a new run with the reported numbers, run the protocol on the image set described in
section 4 of the main README and compare `results/tables/<name>.csv` with `tables/<name>.csv`.
Run times (`tab_runtime`, the time column of `tab_chaotic_maps`) depend on the machine.

`figures/data/` holds the two data files of the ROC panel of `fig_decision`, as written by
`experiments/make_figures.py` to `results/figures/data/`: `fig_decision_markers.csv` (the three markers
of the inset and four further operating points, with the numbers of accepted genuine and non-genuine
trials) and `fig_decision_groups.csv` (the groups of trials between these operating points, with their
size and their mean scores per class).

Version 1.0.1 rebuilt `tables/tab_ablation.csv` (one label shortened, no number changed) and added
`figures/data/`, both from the per-trial results of the same run. No experiment was repeated.
