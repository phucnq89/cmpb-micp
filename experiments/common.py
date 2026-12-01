"""Shared experiment infrastructure: dataset loading, resumable parallel execution, result I/O.

Every experiment is split into small tasks (usually one host image).  Each finished task
writes one CSV part; re-running a script only executes the missing parts, so long runs can
be interrupted and resumed (useful on Colab and on machines with execution-time limits).
"""
import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool, TimeoutError as MPTimeout

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cmpb import config as C, imageio, roi as R, scheme          # noqa: E402
from experiments._procs import default_procs, usable_cores, usable_memory_gb      # noqa: E402

# Quick end-to-end check: CMPB_SMOKE=1 (or `python run_all.py --smoke`) runs every experiment on
# one image per modality with a ten-setting attack suite and writes to results_smoke/, so that
# the installation can be verified in a few minutes without touching the real results.
SMOKE = os.environ.get("CMPB_SMOKE", "") == "1"
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results_smoke" if SMOKE else "results")


def eval_suite():
    """Attack suite of the main experiments (69 settings; 10 in smoke mode)."""
    from cmpb import attacks
    return attacks.mini_suite() if SMOKE else attacks.build_suite()


def core_suite():
    """Attack suite of the parameter and scale studies (27 settings; 10 in smoke mode)."""
    from cmpb import attacks
    return attacks.mini_suite() if SMOKE else attacks.core_suite()


def environment():
    """Software and hardware description stored with the results."""
    import platform
    import matplotlib
    import yaml
    info = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "cpu_usable": usable_cores(),
            "mem_usable_gb": round(usable_memory_gb(), 1), "numpy": np.__version__, "opencv": cv2.__version__,
            "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "pyyaml": yaml.__version__, "smoke": SMOKE,
            "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    try:
        import subprocess
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20)
        info["gpu"] = [g.strip() for g in q.stdout.strip().splitlines()] if q.returncode == 0 else []
    except Exception:
        info["gpu"] = []
    try:
        with open("/proc/cpuinfo") as f:
            models = [l.split(":", 1)[1].strip() for l in f if l.lower().startswith("model name")]
        info["cpu_model"] = models[0] if models else ""
        with open("/proc/meminfo") as f:
            info["mem_total_gb"] = round(int(f.readline().split()[1]) / 2.0 ** 20, 1)
    except OSError:
        pass
    return info


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--procs", type=int, default=default_procs(),
                   help="worker processes (default: usable cores minus one, at most one per GB of memory; or $CMPB_PROCS)")
    p.add_argument("--budget", type=float, default=1e9, help="stop launching work after this many seconds")
    p.add_argument("--limit", type=int, default=0, help="use only the first N images per modality (0 = all)")
    p.add_argument("--fresh", action="store_true", help="discard stored results of this experiment and start again")
    return p


def load_items(cfg, limit=0, host_dir=None):
    """List of dicts: name, modality, img, roi, wm, wm_name."""
    host_dir = host_dir or os.path.join(DATA, "host")
    if SMOKE and not limit:
        limit = 1
    wms = sorted(f for f in os.listdir(os.path.join(DATA, "watermarks"))
                 if f.endswith(".png") and not f.startswith(("wm64_", ".")))
    items, per_mod = [], {}
    for name, mod, path in imageio.list_dataset(host_dir):
        i = per_mod.get(mod, 0)
        per_mod[mod] = i + 1
        if limit and i >= limit:
            continue
        mask_path = os.path.join(DATA, "masks", name + ".png")
        wm_name = wms[i % len(wms)]
        items.append({"name": name, "modality": mod, "path": path, "mask_path": mask_path, "wm_name": wm_name,
                      "wm_path": os.path.join(DATA, "watermarks", wm_name)})
    return items


def materialise(item, cfg):
    """Load pixels lazily (inside worker processes)."""
    img = imageio.read_image(item["path"], int(cfg.image_size))
    roi = R.load_mask(item["mask_path"])
    if roi.shape != img.shape[:2]:
        roi = cv2.resize(roi.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    wm = imageio.read_watermark(item["wm_path"], int(cfg.wm_size))
    return img, roi, wm


_FP = {}


def _file_sha(path):
    import hashlib
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return "-"


def item_fingerprint(item):
    """Content fingerprint of one host image: image file, ROI mask file and assigned watermark."""
    if item["name"] not in _FP:
        import hashlib
        h = hashlib.sha1()
        for f in (item["path"], item["mask_path"], item["wm_path"]):
            h.update(_file_sha(f).encode())
        _FP[item["name"]] = h.hexdigest()[:16]
    return _FP[item["name"]]


def data_hash(cfg):
    """Hash of the complete dataset: names and content fingerprints of all host images."""
    import hashlib
    h = hashlib.sha1()
    for it in sorted(load_items(cfg), key=lambda d: d["name"]):
        h.update(("%s:%s;" % (it["name"], item_fingerprint(it))).encode())
    return h.hexdigest()[:10]


def impostor_indices(i, items, cfg):
    """Indices of the images presented as impostors to the record of image i.  Small datasets:
    all other images.  Larger datasets: dataset.max_impostors of them, half taken from the same
    modality (the anatomically closest candidates) and half from the other modalities, drawn
    with a fixed seed so that the selection is reproducible."""
    others = [j for j in range(len(items)) if j != i]
    cap = int((cfg.get("dataset", {}) or {}).get("max_impostors", 0) or 0)
    if cap <= 0 or len(others) <= cap:
        return others
    rng = np.random.default_rng([int(cfg.seed), 909, i])
    same = [j for j in others if items[j]["modality"] == items[i]["modality"]]
    rest = [j for j in others if items[j]["modality"] != items[i]["modality"]]
    if len(same) > cap // 2:
        same = [int(j) for j in rng.choice(same, cap // 2, replace=False)]
    rest = [int(j) for j in rng.choice(rest, min(cap - len(same), len(rest)), replace=False)]
    return sorted(same + rest)


def protect_cached(item, cfg):
    """(img, roi, wm, keys, protected, record) of one host image.  The result is cached on disk
    (system temporary directory, or $CMPB_CACHE), keyed by the configuration and by the content
    of the image, of its ROI mask and of its watermark, so experiments that need the protected
    version of many images do not regenerate them and a replaced image or mask is never served
    from an outdated cache entry."""
    import pickle
    import tempfile
    img, roi, wm = materialise(item, cfg)
    keys = keys_for(item, cfg)
    d = os.path.join(os.environ.get("CMPB_CACHE") or os.path.join(tempfile.gettempdir(), "cmpb_v1_cache"), C.cfg_hash(cfg))
    f = os.path.join(d, "%s-%s.pkl" % (item["name"], item_fingerprint(item)))
    try:
        with open(f, "rb") as fh:
            prot, rec = pickle.load(fh)
    except Exception:
        prot, rec = scheme.protect(img, roi, wm, keys, cfg)
        os.makedirs(d, exist_ok=True)
        tmp = "%s.%d.tmp" % (f, os.getpid())
        with open(tmp, "wb") as fh:
            pickle.dump((prot, rec), fh, protocol=4)
        os.replace(tmp, f)
    return img, roi, wm, keys, prot, rec


def roi_points(roi, n=200):
    """Regular sample of ROI pixel coordinates (x, y) used to measure the relocation error."""
    pts = np.argwhere(roi)[:, ::-1].astype(np.float64)
    return pts[:: max(1, len(pts) // n)]


def keys_for(item, cfg):
    """Keys of one image (scrambling keys are diversified with the image identifier)."""
    return scheme.make_keys(cfg, item["name"])


def same_content(cfg):
    """Unordered image pairs that depict the same content (not valid impostor pairs)."""
    return {frozenset(p) for p in (cfg.get("dataset", {}).get("same_content", []) or [])}


def overrides(pairs):
    """['a.b=1', ...] -> {'a.b': 1}"""
    import yaml
    return {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in pairs}


def out_dir(exp):
    d = os.path.join(RESULTS, exp)
    os.makedirs(os.path.join(d, "parts"), exist_ok=True)
    return d


def begin(exp, cfg, start_fresh=False, alarms=False, redo="--fresh"):
    """Prepare the result folder of an experiment.  Stored parts are only reused when they were
    produced with the same configuration (decision thresholds excepted) and with the same
    dataset (same images, masks and watermark assignment); otherwise the run stops and asks
    for --fresh, so that results of different configurations or datasets are never mixed.

    alarms=True is passed by the experiments whose stored rows carry the outcome of the ROI
    integrity test (E1, E2, E6, E6b).  That outcome depends on integrity.k_sigma and
    integrity.t_abs at run time and cannot be re-derived from the stored rows, so these
    experiments also refuse parts that were produced with other values of the two parameters,
    or that do not record them (parts written before this check existed)."""
    if start_fresh:
        fresh(exp)
    d = out_dir(exp)
    if alarms:
        k = os.path.join(d, "parts", "_integrity_params.txt")
        now = integrity_params(cfg)
        if os.path.exists(k):
            old = open(k).read().strip()
            if old != now:
                raise SystemExit("[%s] the alarm columns of the stored results were produced with other parameters of the "
                                 "integrity code (%s, now %s); re-run with %s" % (exp, old, now, redo))
        elif any(f.endswith(".csv") for f in os.listdir(os.path.join(d, "parts"))):
            raise SystemExit("[%s] the stored results do not record the parameters of the integrity code that produced "
                             "their alarm columns (now %s); re-run with %s" % (exp, now, redo))
        else:
            with open(k, "w") as fh:
                fh.write(now + "\n")
    f = os.path.join(d, "parts", "_config_hash.txt")
    h = C.core_hash(cfg)
    if os.path.exists(f):
        old = open(f).read().strip()
        if old != h:
            raise SystemExit("[%s] stored results were produced with another configuration (%s, now %s); "
                             "re-run with --fresh" % (exp, old, h))
    else:
        with open(f, "w") as fh:
            fh.write(h)
    g = os.path.join(d, "parts", "_data_hash.txt")
    dh = data_hash(cfg)
    if os.path.exists(g):
        old = open(g).read().strip()
        if old != dh:
            raise SystemExit("[%s] the dataset changed since the stored results were produced (an image, a ROI mask or "
                             "the list of images; %s, now %s); re-run with --fresh" % (exp, old, dh))
    else:
        with open(g, "w") as fh:
            fh.write(dh)
    return d


def fresh(exp, parts_only=False):
    """Discard the stored results of an experiment (used after the code or the configuration
    changed).  Where deleting is not permitted the folder is moved to <root>/_to_delete.
    parts_only=True discards the stored rows only and keeps every other file of the experiment
    (E6b: the regenerated images are kept and verified again)."""
    import shutil
    d = os.path.join(RESULTS, exp, "parts") if parts_only else os.path.join(RESULTS, exp)
    if not os.path.isdir(d):
        return
    try:
        shutil.rmtree(d)
    except OSError:
        dst = os.path.join(ROOT, "_to_delete", "%s%s-%d" % (exp, "-parts" if parts_only else "", int(time.time())))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.rename(d, dst)


def integrity_params(cfg):
    """The two run-time parameters of the ROI integrity test, as stored next to the parts."""
    return "k_sigma=%g t_abs=%g" % (float(cfg.integrity.k_sigma), float(cfg.integrity.t_abs))


ALARM_COLS = ("tamper_tiles", "tamper_cluster", "tamper_alarm")


def decide(df, cfg):
    """Copy of df with both decision levels (columns s_final, own, accept) evaluated from the
    stored scores s_w and s_f with the thresholds of cfg (scheme.decide: nested levels).  Every
    table and figure takes its decisions from here, so they follow the configured thresholds
    and never the values that were current when the rows were produced."""
    df = df.copy()
    df["s_final"], df["own"], df["accept"] = scheme.decide(df.s_w, df.s_f, cfg)
    return df


def refresh(df, cfg, alarms=True):
    """Merged rows of an experiment as they are written to <experiment>.csv.

    The columns own and accept (where the rows have them) are re-evaluated from the stored
    scores with the thresholds of cfg, and tamper_alarm from the stored tamper score and
    integrity.min_cluster.  alarms=False removes the columns of the ROI integrity test: it is
    passed by the experiments that do not analyse the integrity code (E4, E5, E9), whose parts
    may have been produced with other values of integrity.k_sigma and integrity.t_abs."""
    df = df.copy()
    if {"s_w", "s_f"} <= set(df.columns) and ({"own", "accept"} & set(df.columns)):
        ok = df.s_w.notna() & df.s_f.notna()
        _, own, acc = scheme.decide(df.s_w, df.s_f, cfg)
        for col, val in (("own", own), ("accept", acc)):
            if col in df.columns:
                df[col] = val.astype(object).where(ok)
    if not alarms:
        return df.drop(columns=[c for c in ALARM_COLS if c in df.columns])
    if {"tamper_cluster", "tamper_alarm"} <= set(df.columns):
        ok = df.tamper_cluster.notna()
        df["tamper_alarm"] = (df.tamper_cluster >= int(cfg.integrity.min_cluster)).astype(object).where(ok)
    return df


def _init_worker():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)


def run_tasks(exp, tasks, worker, procs=4, budget=1e9, finalise=None):
    """tasks: list of (task_id, payload).  worker(payload) -> list of row dicts.
    Finished tasks are stored as CSV parts; only missing parts are executed.  finalise(df) is
    applied to the merged rows before they are written to <experiment>.csv (see refresh()).
    Returns (number of tasks still missing, merged DataFrame or None)."""
    d = out_dir(exp)
    part = lambda tid: os.path.join(d, "parts", tid + ".csv")
    todo = [(tid, pl) for tid, pl in tasks if not os.path.exists(part(tid))]
    t0 = time.time()
    done, failed = 0, 0
    if todo:
        jobs = [(worker, tid, pl) for tid, pl in todo]
        pool = None
        if procs <= 1:
            _init_worker()
            it = (_call(j) for j in jobs)
        else:
            pool = Pool(procs, initializer=_init_worker)
            it = pool.imap_unordered(_call, jobs)
        try:
            for _ in range(len(jobs)):
                left = budget - (time.time() - t0)
                if left <= 0:
                    break
                try:
                    tid, rows, err = it.next(timeout=max(1.0, left)) if pool else next(it)
                except MPTimeout:
                    break
                if err is not None:
                    failed += 1
                    print("[%s] task %s failed:\n%s" % (exp, tid, err), flush=True)
                    continue
                pd.DataFrame(rows).to_csv(part(tid) + ".tmp", index=False)
                os.replace(part(tid) + ".tmp", part(tid))
                done += 1
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
    missing = [tid for tid, _ in tasks if not os.path.exists(part(tid))]
    print("[%s] %d task(s) finished in %.0fs%s; %d/%d parts present" % (
        exp, done, time.time() - t0, (", %d failed" % failed) if failed else "", len(tasks) - len(missing), len(tasks)), flush=True)
    if missing:
        return len(missing), None
    df = pd.concat([pd.read_csv(part(tid)) for tid, _ in tasks], ignore_index=True)
    if finalise is not None:
        df = finalise(df)
    df.to_csv(os.path.join(d, exp + ".csv"), index=False)
    return 0, df


def _call(args):
    worker, tid, payload = args
    try:
        return tid, worker(payload), None
    except Exception:
        return tid, None, traceback.format_exc()


def save_json(exp, name, obj):
    with open(os.path.join(out_dir(exp), name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def public(d):
    """Drop array-valued / private entries of a verify() result."""
    return {k: v for k, v in d.items() if not k.startswith("_")}
