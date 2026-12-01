"""E6b - learned regeneration attacks on a GPU (optional).

The security experiment E6 emulates regeneration with classical processing chains.  This
experiment uses generative models: the protected image is re-synthesised by pre-trained
autoencoders of latent diffusion models, by learned image codecs and, when a diffusion model
is supplied, by latent diffusion regeneration (see cmpb/regen.py).  Such models remove
signals outside the learned image manifold while keeping the image visually unchanged, which
is the working principle of generative concealed attacks.  The framework is then verified on
the regenerated image.

Stage 1 (GPU, one process)   protected image -> regenerated image, stored as PNG
Stage 2 (CPU, parallel)      verification of every regenerated image

    python -m experiments.e6b_regeneration --self-test          installation check without downloads
    python -m experiments.e6b_regeneration                      both stages, all available models
    python -m experiments.e6b_regeneration --attacks vae_sd codec_bmshj_q3
    python -m experiments.e6b_regeneration --diffusion-model <Hugging Face id or folder>
    python -m experiments.e6b_regeneration --stage verify --procs 16
    python -m experiments.e6b_regeneration --stage verify --reverify    verify the stored images again

Models that cannot be loaded are reported in attacks.json and skipped.  Both stages are
resumable.  The stored rows carry the outcome of the ROI integrity test at run time: after a
change of integrity.k_sigma or integrity.t_abs the regenerated images are kept and verified
again with --reverify (stage 2 only, no GPU needed).  Both decision levels are evaluated from
the stored scores when the table is built, so they follow the configured thresholds.

Outputs (results/e6b_regeneration/):
    attacked/<attack>/<name>.png      regenerated images
    attacks.json                      models, versions, device, availability
    e6b_regeneration.csv              one row per (image, attack)
    table_regeneration_learned.csv    per attack: distortion, scores of both paths, acceptance
"""
import hashlib
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd

from experiments import common as X
from cmpb import config as C, imageio, metrics, regen, scheme

EXP = "e6b_regeneration"
KEEP = ("nc", "ber_zero", "ber_roni", "s_w", "s_f", "s_final", "own", "accept", "consensus", "payload_quality",
        "reg_status", "tamper_alarm", "tamper_cluster")


def _png(d, attack, name):
    return os.path.join(d, "attacked", attack, name + ".png")


def regenerate(cfg, items, names, device, diffusion_model):
    info = regen.torch_info()
    d = X.out_dir(EXP)
    if info is None:
        print("[%s] PyTorch is not installed: stage 1 skipped (pip install torch diffusers compressai)" % EXP)
        return {}
    if device == "auto":
        device = "cuda" if info["cuda"] else "cpu"
    status = {}
    for name in names:
        t0 = time.time()
        todo = [it for it in items if not os.path.exists(_png(d, name, it["name"]))]
        if not todo:
            status[name] = {"status": "ok", "images": len(items), "note": "already generated"}
            continue
        try:
            fn = regen.build(name, device, diffusion_model, int(cfg.seed))
        except Exception as e:                                  # package or weights not available
            status[name] = {"status": "unavailable", "note": "%s: %s" % (type(e).__name__, str(e)[:300])}
            print("[%s] %-16s unavailable (%s)" % (EXP, name, status[name]["note"][:120]), flush=True)
            continue
        os.makedirs(os.path.join(d, "attacked", name), exist_ok=True)
        for it in todo:
            prot = X.protect_cached(it, cfg)[4]
            out = regen.apply(fn, prot)
            tmp = _png(d, name, it["name"]) + ".tmp.png"
            imageio.write_image(tmp, out)
            os.replace(tmp, _png(d, name, it["name"]))
        del fn
        status[name] = {"status": "ok", "images": len(items), "seconds": round(time.time() - t0, 1)}
        print("[%s] %-16s %d image(s) in %.0f s on %s" % (EXP, name, len(todo), time.time() - t0, device), flush=True)
    meta = {"device": device, "versions": info, "diffusion_model": diffusion_model, "labels": regen.labels(), "attacks": status}
    old = os.path.join(d, "attacks.json")
    if os.path.exists(old):                                     # keep the entries of attacks generated in earlier runs
        before = json.load(open(old))
        prev = before.get("attacks", {})
        reused = [n for n, s in status.items() if s.get("note") == "already generated" and prev.get(n, {}).get("status") == "ok"]
        meta["attacks"] = dict(prev, **{n: s for n, s in status.items() if n not in reused})
        if status and len(reused) == len(status):               # nothing was generated now: the record of the generation stays
            meta = dict(before, labels=regen.labels(), attacks=meta["attacks"])
    with open(old, "w") as f:
        json.dump(meta, f, indent=2)
    return status


def worker(payload):
    i, items, cfg, names = payload
    item = items[i]
    img, roi, wm, keys, prot, rec = X.protect_cached(item, cfg)
    d = X.out_dir(EXP)
    rows = []
    for name in names:
        att = imageio.load_raw(_png(d, name, item["name"]))
        if prot.ndim == 2 and att.ndim == 3:
            att = imageio.luma_u8(att)
        out = scheme.verify(att, rec, wm, keys, cfg)
        rows.append(dict({"name": item["name"], "modality": item["modality"], "attack": name,
                          "psnr": metrics.psnr(prot, att), "ssim": metrics.ssim(imageio.luma_u8(prot), imageio.luma_u8(att)),
                          "psnr_roi": metrics.psnr(prot, att, roi)}, **{k: out[k] for k in KEEP}))
    return rows


def summarise(df, cfg, d):
    lab = regen.labels()
    num = ["psnr", "ssim", "psnr_roi", "nc", "ber_zero", "ber_roni", "s_final", "own", "accept", "consensus", "tamper_alarm"]
    df = X.decide(df, cfg)                                      # both decision levels from the stored scores
    df = df.assign(own=df.own.astype(float), accept=df.accept.astype(float),
                   tamper_alarm=(df.tamper_cluster >= int(cfg.integrity.min_cluster)).astype(float))
    t = df.groupby("attack", sort=False)[num].mean()
    t.insert(0, "label", [lab.get(a, a) for a in t.index])
    t.insert(1, "images", df.groupby("attack", sort=False).size())
    t["nc_min"] = df.groupby("attack", sort=False).nc.min()
    t.round(4).to_csv(os.path.join(d, "table_regeneration_learned.csv"))
    return t


def main():
    p = X.parser(__doc__)
    p.add_argument("--stage", choices=("both", "regenerate", "verify"), default="both")
    p.add_argument("--attacks", nargs="*", default=[], help="subset of: " + " ".join(regen.DEFAULT))
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--diffusion-model", default="", help="Hugging Face id or local folder of a latent diffusion model")
    p.add_argument("--self-test", action="store_true",
                   help="check the installation with an untrained autoencoder (no download; the numbers are meaningless)")
    p.add_argument("--reverify", action="store_true",
                   help="discard the stored verification rows and verify the stored regenerated images again "
                        "(after a change of integrity.k_sigma or integrity.t_abs); the images are kept")
    a = p.parse_args()
    cfg = C.load_config(a.config)
    items = X.load_items(cfg, a.limit)
    if a.reverify and not a.fresh:
        X.fresh(EXP, parts_only=True)
    d = X.begin(EXP, cfg, a.fresh, alarms=True, redo="--reverify")
    if a.self_test:
        names = ["ae_untrained"]
    else:
        names = a.attacks or [n for n in regen.DEFAULT if a.diffusion_model or n not in regen.DIFFUSION]
        unknown = [n for n in names if n not in regen.DEFAULT]
        if unknown:
            p.error("unknown attack(s): %s" % " ".join(unknown))
    if a.stage in ("both", "regenerate"):
        regenerate(cfg, items, names, a.device, a.diffusion_model)
    if a.stage == "regenerate":
        return 0
    if a.stage == "both":
        # Stage 2 uses a pool of worker processes.  It is started in a fresh interpreter, because
        # worker processes forked from a process that has initialised PyTorch can block.
        cmd = [sys.executable, "-m", "experiments." + EXP, "--stage", "verify", "--procs", str(a.procs),
               "--budget", "%.0f" % a.budget, "--limit", str(a.limit)]
        cmd += (["--config", a.config] if a.config else []) + (["--self-test"] if a.self_test else [])
        cmd += (["--attacks"] + a.attacks) if a.attacks else []
        return subprocess.call(cmd, cwd=X.ROOT, env=dict(os.environ))
    have = [n for n in (names if a.attacks or a.self_test else regen.DEFAULT + ["ae_untrained"])
            if all(os.path.exists(_png(d, n, it["name"])) for it in items)]
    if not a.self_test:
        have = [n for n in have if n != "ae_untrained"]
    if not have:
        print("[%s] no regenerated images: run stage 1 on a machine with PyTorch first" % EXP)
        return 1
    tag = hashlib.sha1(" ".join(have).encode()).hexdigest()[:6]
    missing, df = X.run_tasks(EXP, [("%s__%s" % (it["name"], tag), (i, items, cfg, have)) for i, it in enumerate(items)],
                              worker, a.procs, a.budget, finalise=lambda t: X.refresh(t, cfg))
    if df is None:
        return missing
    t = summarise(df, cfg, d)
    X.save_json(EXP, "config.json", cfg)
    pd.set_option("display.width", 220)
    print(t.drop(columns=["label"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
