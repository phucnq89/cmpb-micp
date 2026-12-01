# Reference results

`tables/` holds the 40 result tables of the article as CSV files, as written by
`experiments/make_figures.py`. They were produced with the code of this release in the reference
environment recorded in `environment.json` (16 CPU cores, Python 3.12, NumPy 2.2.6, OpenCV 5.0.0).

To compare a new run with the reported numbers, run the protocol on the image set described in
section 4 of the main README and compare `results/tables/<name>.csv` with `tables/<name>.csv`.
Run times (`tab_runtime`, the time column of `tab_chaotic_maps`) depend on the machine.
