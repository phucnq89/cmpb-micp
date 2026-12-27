# hybrid ROI zero-watermarking and RONI embedding for medical image protection

Reference implementation and complete experimental protocol of the article

> Phuc Nguyen, Tan Hanh, Truong Duy Dinh and Trong Thua Huynh,
> "An Innovative Hybrid Framework for Robust Medical Image Protection Based on ROI Zero-Watermarking and RONI Embedding",
> submitted to *Computer Methods and Programs in Biomedicine*, 2026.

Every number, table and figure of the experimental section is produced by the scripts in
this repository. No result is typed in or synthesised: each value is measured by running the
pipeline (protect, attack, verify) and is written to `results/`.

Version 1.0.1 (section 11 lists the changes since version 1.0.0). The archived copy of each release is
deposited on Zenodo; its DOI is given in the article and on the release page of the repository.

## 1. What is implemented

```
protect(image, ROI mask, watermark W, keys)            ->  protected image + registration record
verify(suspicious image, record, W, keys)               ->  S_w, S_f, S_final, decisions, integrity report
```

Protection

1. **Anchors.** SIFT keypoints inside the ROI are ranked by response; the K = 9 best whose
   sampling disc (radius R = 6 sigma, clipped to 16..48 px) lies entirely inside the ROI are kept.
2. **Signatures.** Each anchor is sampled on a scale- and orientation-normalised log-polar grid
   (128 x 128, after Gaussian pre-smoothing sigma = 2.5 px). Its two-level Haar approximation
   (32 x 32) is transformed by a 2-D DCT; the 16 x 16 low-frequency block without the DC term is
   equalised by (1+u+v)^gamma (gamma = 1) and normalised. The signature B_i consists of the signs
   of n key-dependent random projections (n = number of watermark bits, key k_p).
3. **Zero-watermark (Path 1).** W is scrambled with a logistic-map permutation and XOR mask
   (key k_w). One share Z_i = B_i xor Pi_kw(W) per anchor is registered on the server. The image
   is not modified.
4. **Payload (Path 2).** A 28-bit digest per anchor (signs of keyed projections of the 8 x 8
   low-frequency block, key k_d) is scrambled (k_f), encoded with BCH(15,7,2) and repeated over
   all RONI slots with key-controlled interleaving. A slot is a pair of horizontally adjacent
   4 x 4 luminance blocks; one coded bit is embedded by QIM (step Delta = 40) on the normalised
   difference of the two block sums. Slots keep a 4 px guard band to the ROI, the change per pixel
   is bounded, all colour channels receive the same offset (chrominance is untouched) and no ROI
   pixel is altered.
5. **Record.** Shares Z, anchors, ROI mask, a registration template (400 ROI keypoints with SIFT
   descriptors) and the ROI integrity code (mean of every 8 x 8 ROI tile).

Verification

1. **Relocation.** The template is matched to the suspicious image (ratio test 0.8, RANSAC
   similarity transform). If no confident estimate is found the matching is repeated on two
   denoised copies. All estimates and the identity form a set of alignment hypotheses; the one
   with the highest inter-anchor vote consensus is selected.
2. **Path 1.** Every anchor yields one copy of the scrambled watermark (Z_i xor B'_i); the copies
   are fused by confidence-weighted majority voting, descrambled and compared with W:
   S_w = NC(W_hat, W), BER_Zero.
3. **Path 2.** The slots are read (soft values), combined, decoded (maximum-likelihood BCH) and
   descrambled; the recovered digest is compared with the digest recomputed from the ROI:
   S_f = 1 - BER_RONI.
4. **Decision.** Two nested levels (`scheme.decide`). Ownership level: S_w >= tau_w. Dual-path
   level: S_w >= tau_w and S_final = alpha S_w + (1 - alpha) S_f >= tau_final (alpha = 0.6,
   tau_final = 0.90, tau_w = 0.90, see E3).
5. **ROI integrity.** Tile means are compared with the integrity code under a robust noise model;
   a compact cluster of outlier tiles raises a tamper alarm and localises the modification.

All parameters live in `configs/default.yaml`; every experiment stores the configuration it used.

## 2. Repository layout

```
cmpb/                 library
  chaos.py            logistic-map keys, scrambling, comparison maps
  ecc.py              BCH(15,7), repetition, interleaving, soft decoding
  embed.py            RONI slots and differential block QIM
  features.py         anchors, log-polar signatures, digests
  register.py         post-attack relocation (alignment hypotheses)
  integrity.py        ROI integrity code
  scheme.py           protect() and verify()
  attacks.py          69 attack settings with their true geometry
  tamper.py           malicious ROI / RONI manipulations
  roi.py              deterministic ROI segmentation presets, mask perturbation
  dataset.py          provenance manifest, origin of the ROI masks
  metrics.py, imageio.py, config.py, regen.py
  baselines/          re-implemented baselines (DWT-DCT hash, VGG19-DCT hash, RONI-QIM)
experiments/          one script per experiment (E0 .. E9) and make_figures.py
configs/default.yaml  all parameters
data/                 manifest of the image set, origin of the ROI masks, watermarks (section 4)
reference_results/    the result tables of the article and the data of its ROC panel as CSV files (section 7)
tests/                unit tests on synthetic data and of the table writer
tools/                dataset preparation, checks of the image set and of the result tables
run_all.py            runs the whole protocol in order
```

## 3. Installation and quick check

Python 3.10 to 3.13. The core protocol needs NumPy, OpenCV, pandas, matplotlib and PyYAML only.

```
pip install -r requirements.txt -c constraints.txt   # constraints.txt pins the versions of the reference environment
python -m tests.test_core                # 11 unit tests on synthetic data, no image needed
python -m tests.test_labels              # 10 unit tests of the labels and of the table writer
```

The reported numbers come from one environment (Python 3.12, NumPy 2.2.6, OpenCV 5.0.0, pandas 2.3.3,
matplotlib 3.10.9 on Linux x86_64, see `reference_results/environment.json`). With other versions of
the same libraries a few robustness figures change in the third or fourth decimal.

Optional steps use PyTorch (`pip install -r requirements-gpu.txt -c constraints.txt`): the anatomical
ROI for chest radiographs (`experiments/e0_xray_roi.py`) and the learned regeneration attacks
(`experiments/e6b_regeneration.py`, on a GPU). The deep-feature baseline of E8 reads the torchvision
VGG19 ImageNet state dict with NumPy only. Store it as `weights/vgg19_imagenet.pth` or pass its
location with `--vgg`. Without the file that baseline is skipped.

## 4. Data

The experiments use 300 images, 50 per modality, taken from public collections. The images are
third-party material under different licences. They are therefore not part of this repository, and
neither are the ROI masks derived from them. The repository holds what is needed to identify and to
check them:

* `data/manifest.csv`: one row per image with the source collection, the name of the file inside the
  collection, the address and the licence of the source, the geometric preparation (centred square
  crop or square padding, then 512 x 512) and the SHA-1 checksum of the file that was imported (the
  file of the collection, or the PNG exported from it by `tools/prepare_sources.py`). The file has
  303 rows: the 300 images of the evaluation set and three images that were excluded during
  preparation (`Skin_2`, `Skin_4`, `Skin_42`).
* `data/checksums.csv`: SHA-256 checksum and size of every prepared image (`host/...`) and of every
  ROI mask (`masks/...`) used in the article.
* `data/mask_origins.csv`: how the ROI mask of every image was obtained (segmentation rule, annotation
  of the source collection or segmentation model) and the outcome of the clinical review.
* `data/watermarks/`: the binary watermarks (32 x 32, and `wm64_*.png` for the 64 x 64 test).

| Modality | Source collection | Images | Identified by file name | Licence stated by the source | Address |
|---|---|---|---|---|---|
| CT | Medical Segmentation Decathlon, Task10_Colon | 46 | 46 | CC BY-SA 4.0 | http://medicaldecathlon.com/ |
| CT | LITFL medical library | 4 | 0 | CC BY-NC-SA 4.0 | https://litfl.com/library/ |
| Colonoscopy | Kvasir-SEG | 45 | 45 | research and educational use (Simula terms) | https://datasets.simula.no/kvasir-seg/ |
| Colonoscopy | Kvasir | 5 | 0 | research and educational use (Simula terms) | https://datasets.simula.no/kvasir/ |
| MRI | Brain tumor dataset (Cheng), figshare 1512427 | 45 | 45 | CC BY 4.0 | https://doi.org/10.6084/m9.figshare.1512427 |
| MRI | Mendeley Data mk56jw9rns (version 1) | 5 | 0 | CC BY 4.0 | https://data.mendeley.com/datasets/mk56jw9rns/1 |
| Dermoscopy | ISIC 2018 Task 1 | 48 | 48 | CC-0 | https://challenge.isic-archive.com/data/ |
| Dermoscopy | ISIC Archive | 2 | 0 | CC BY 4.0 (BCN20000; doi:10.1038/s41597-024-03387-w) | https://www.isic-archive.com/ |
| Ultrasound | CAMUS | 45 | 45 | CC BY-NC-SA 4.0 | https://www.creatis.insa-lyon.fr/Challenge/camus/ |
| Ultrasound | Annotated heterogeneous ultrasound database | 5 | 5 | CC BY 4.0 | https://springernature.figshare.com/articles/dataset/An_annotated_heterogeneous_ultrasound_database/26889334 |
| Chest radiography | Montgomery County chest X-ray set (NLM) | 46 | 46 | NLM terms of use (ReadMe of the set) | https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html |
| Chest radiography | LITFL medical library | 4 | 0 | CC BY-NC-SA 4.0 | https://litfl.com/library/ |

280 of the 300 images are identified by the name of their file in the source collection (column
`original_file`). The other 20 images come from the initial version of the study and are identified
by their source collection and the checksum of the prepared image. The licences are quoted as they were recorded during
data preparation. Check the terms of every source before using its images.

Preparing the image set:

```
python tools/prepare_sources.py msd|figshare|camus|montgomery <source> <out>   collections that are not plain 2-D images
python -m experiments.e0_import --modality ... --source ... --n ...             import, square 512 x 512 PNG, manifest row
python -m experiments.e0_prepare [--quarantine]                                 ROI masks, audit, eligibility, hash screening
python -m experiments.e0_xray_roi [--apply]                                     anatomical ROI for chest radiographs (PyTorch)
python -m experiments.e0_duplicates                                             content check of image pairs
python -m experiments.e0_review [--apply FORM --reviewer ID]                    clinical review of the ROI masks
python tools/verify_dataset.py                                                  compares data/host and data/masks with data/checksums.csv
```

Host images are stored as `data/host/<Modality>/<name>.png`, ROI masks as `data/masks/<name>.png`.
The masks of the article were generated by `experiments/e0_prepare.py` and then reviewed by a
physician: 231 masks were accepted as generated, 61 were enlarged and 8 were redrawn. A set of
masks regenerated without that review differs for those images, and the numbers then differ
slightly from the reported ones. `tools/verify_dataset.py` reports which prepared images and masks
match `data/checksums.csv`. The checksums are taken over the PNG files, so a file with the same
pixels written by another PNG encoder is reported as different.

Every experiment stores a fingerprint of the dataset (images, masks, watermark assignment) with
its results and refuses to continue when the dataset changed; re-run with `--fresh` in that case.

## 5. Running

`python run_all.py --smoke` is a quick end-to-end check: it runs the whole protocol on one image per
modality with ten attack settings and writes to `results_smoke/`. It needs the image set of section 4.

```
python run_all.py                                        # complete protocol, resumable (weights/vgg19_imagenet.pth)
python run_all.py --design-limit 10                      # E4, E5, E9 on 10 images per modality, the rest on all images
python run_all.py --only e2_robustness e3_decision       # selected steps
python run_all.py --status                               # which steps are complete
python -m experiments.e2_robustness                      # a single experiment
python -m experiments.e2_robustness --tag d48 --set embed.delta=48    # variant, stored separately
python -m experiments.make_figures                       # figures and LaTeX tables only
```

Every experiment stores one CSV part per finished task (`results/<exp>/parts/`) and only runs
the missing tasks, so a run can be interrupted at any time. `--budget SECONDS` stops cleanly after
the given time. Stored parts are tied to the configuration: when the configuration changed, the
experiment refuses to mix results and asks for `--fresh`. Decision thresholds (alpha, tau, tau_w,
the consensus level and the alarm cluster size) are applied when the tables are built, so they
can be changed without re-running the experiments. The two test parameters of the ROI integrity
code (`integrity.k_sigma`, `integrity.t_abs`) act at run time in E1, E2, E6 and E6b: after a
change these four experiments stop and ask to be run again (E1, E2, E6 with `--fresh`; E6b with
`--reverify`, which keeps the regenerated images).

Parallelism: `--procs N` worker processes (default: usable cores minus one, at most one per GB of
memory, container limits respected; `CMPB_PROCS` overrides it). The complete protocol needed
roughly 16 CPU-minutes per image in the pilot run. `bash tools/server_check.sh` reports the
resources of a machine and an estimate of the running time.

Steps that use PyTorch (`pip install -r requirements-gpu.txt`): `e0_xray_roi --apply` (anatomical ROI, the
rule of the project for chest radiographs: run it after every import of X-ray images) and `e6b_regeneration` (learned regeneration attacks with pre-trained generative models, run on a GPU;
`run_all.py` includes it automatically when a CUDA device is available). `results/environment.json` records the hardware and
the package versions of the run.

## 6. Experiments

| Step | Script | Content |
|---|---|---|
| E0 | `e0_prepare.py` | ROI masks, dataset audit, eligibility, agreement with reference annotations |
| E1 | `e1_fidelity.py` | PSNR / SSIM, proof that the ROI is unchanged, colour fidelity, capacity, record size |
| E2 | `e2_robustness.py` | 69 attack settings: NC, BER of both paths, acceptance, relocation error and failure rate |
| E3 | `e3_decision.py` | genuine versus non-genuine trials, ROC curves, choice of alpha, tau, tau_w, operating points of the ownership level |
| E4 | `e4_ablation.py` | 16 variants, each removing or replacing one module (full attack suite, impostor trials) |
| E5 | `e5_sensitivity.py` | one-at-a-time sweeps of K, Delta, sigma, n_low, gamma, digest budget, template size; per modality |
| E6 | `e6_security.py` | key sensitivity and key space, wrong keys, leakage of the shares, ambiguity attack with re-embedding, regeneration surrogates, comparison of chaotic maps |
| E6b | `e6b_regeneration.py` | learned regeneration attacks: latent-diffusion autoencoders, learned codecs, diffusion regeneration (GPU) |
| E7 | `e7_integrity.py` | malicious ROI modifications (removal, insertion, copy-move, resize, splice), false alarms, ROC of the tamper score |
| E8 | `e8_baselines.py` | three re-implemented baselines on the same images, attacks and metrics; impostor trials |
| E9 | `e9_scale.py` | image resolution, watermark size and extracted watermarks, segmentation errors, ROI size, run time (measured with one process), memory, storage |
| - | `make_figures.py` | all figures (PDF, PNG, plotted numbers as CSV) and all tables (CSV, LaTeX) |

Two further scripts run no experiment. They copy evidence that was produced outside `results/`
into it, so that every number has a source file there, and `make_figures.py` turns their output
into tables: `e3_clearance_control.py` compares two stored runs that differ in `anchor.clearance`
(control of the anchor-clearance rule, with the criteria fixed before the trial), and
`e0_xray_heldout.py` stores the audit of the anatomical X-ray ROI rule on films that are not part
of the dataset (`tools/trial_import.sh`).

Attack suite (E2, E4, E7, E8): Gaussian, salt-and-pepper and speckle noise (six levels each),
JPEG (QF 90, 70, 50), median, average and Gaussian filtering (3 x 3, 5 x 5), rotation (+-5 .. +-30
degrees), scaling (0.5 .. 2.0), translation, cropping, clipping in X and Y, and ten compound
attacks. E5 and E9 use a representative subset of 27 settings (`attacks.CORE`).

## 7. From results to the article

`python -m experiments.make_figures` writes

* `results/figures/fig_*.pdf|png` and the plotted numbers in `results/figures/data/`,
* `results/tables/tab_*.csv|tex` (LaTeX snippets, revision colour already set).

| Manuscript element | Source |
|---|---|
| Method illustration (Section 3) | `fig_method` |
| Visual quality per modality, colour fidelity | `tab_fidelity`, `tab_colour`, `fig_fidelity_examples` |
| Robustness under conventional / geometric / compound attacks | `tab_robustness_*`, `fig_robustness_paths`, `fig_acceptance` |
| Relocation algorithm: failure rate | `tab_relocation` |
| Choice of alpha and of the thresholds, dual authentication | `tab_decision_classes`, `tab_alpha`, `fig_decision` |
| Module ablation | `tab_ablation`, `fig_ablation` |
| Parameter sensitivity | `tab_sensitivity`, `tab_sensitivity_modality`, `fig_sensitivity`, `fig_sensitivity_features` |
| Security analysis | `tab_key_space`, `tab_leakage`, `tab_overwrite`, `tab_regeneration`, `tab_chaotic_maps`, `fig_security`, `fig_chaos` |
| Malicious ROI modifications | `tab_integrity_*`, `fig_integrity`, `fig_integrity_examples` |
| Comparison with baselines | `tab_baselines`, `fig_baselines`, `fig_baselines_separation` |
| Watermark sizes, resolution, segmentation errors | `tab_scale_*`, `fig_watermarks` |
| Run time, memory, storage | `tab_runtime`, `tab_memory`, `tab_storage`, `fig_timing` |

`reference_results/tables/` holds the 40 result tables produced for the article as CSV files, as written by
`experiments/make_figures.py` in the run that produced the reported numbers. They allow a table
of a new run (`results/tables/*.csv`) to be compared with the reported one. Figures are not included,
because several of them show images of the source collections.

`reference_results/figures/data/` holds the two data files of the ROC panel of `fig_decision`, which
`experiments/make_figures.py` writes to `results/figures/data/`. `fig_decision_markers.csv` lists the three
markers of the inset of the panel and four further operating points, with the numbers of accepted genuine
and non-genuine trials. `fig_decision_groups.csv` lists the groups of trials between these operating points,
with their size and their mean scores per class. These groups explain why the ROC curves consist of a few
nearly straight segments.

## 8. Reproducibility

* Deterministic: the noise of every (image, attack) pair is drawn from a generator seeded by
  `seed`, the image name and the attack name; keys are derived from the pass-phrases in the
  configuration and the image name.
* The baselines are re-implementations of the feature construction of each category on a common
  platform; the deep-feature baseline uses the public ImageNet weights without fine-tuning.
* Run times (E9) depend on the machine; report them together with the hardware used.
* The pass-phrases `secret.kw` and `secret.kf` of `configs/default.yaml` are the experiment keys.
  They are needed to reproduce the results and are not credentials.
* Exact reproduction of the reported numbers needs the prepared images and the reviewed ROI masks
  (section 4) and the reference environment (section 3).

## 9. Known limits (measured, see the result tables)

* The embedded payload does not survive additive Gaussian noise of variance >= 0.01 at the
  default embedding strength; ownership verification through Path 1 is unaffected.
* The integrity code detects local changes of the tile means; very small modifications and
  modifications that preserve the local mean intensity can remain below its sensitivity.
* The default payload needs at least 540 RONI slots (about 17,000 RONI pixels outside the guard
  band); smaller RONIs raise a capacity error.

## 10. License and citation

The source code is released under the MIT License (`LICENSE`). The licence covers the content of
this repository. It does not cover the images of the source collections, which keep the licences
of their sources.

If you use this software, please cite the article above and the archived release (`CITATION.cff`).

## 11. Version history

* 1.0.1. `experiments/make_figures.py`: the ROC panel of `fig_decision` has an inset for false acceptance
  rates up to 0.125, with markers at the first operating point of each single path and at the end of the
  vertical segment of the fused curve. The function writes two data files, `fig_decision_markers.csv` and
  `fig_decision_groups.csv` (section 7). The label of one ablation variant is shortened to
  `Pixel-wise majority + median bits` in `tab_ablation` and `fig_ablation`. No experiment, parameter or
  reported number changed.
* 1.0.0. First release.
