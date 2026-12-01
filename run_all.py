"""Run the complete experimental protocol (E0 ... E9 and the figures) in order.

Every experiment is resumable: it stores one result file per finished task and only executes
the missing ones.  `python run_all.py` can therefore be interrupted and started again at any
time, and `--budget SECONDS` limits the running time of one invocation.

    python run_all.py --smoke                         quick end-to-end check (results_smoke/, a few minutes)
    python run_all.py --vgg weights/vgg19_imagenet.pth    full protocol (results/)
    python run_all.py --only e2_robustness e3_decision    selected steps
    python run_all.py --status                        show what is complete
    python run_all.py --fresh                         discard stored results first
    python run_all.py --design-limit 10               ablation, sensitivity and scale studies (E4, E5, E9) on the
                                                      first 10 images of every modality; all other steps on all images

Step names: e0_prepare e1_fidelity e2_robustness e3_decision e4_ablation e5_sensitivity
            e6_security e6b_regeneration e7_integrity e8_baselines e9_timing e9_scale make_figures
(e9_timing measures the running time with a single process before e9_scale uses all cores.)

e6b_regeneration (learned regeneration attacks) needs PyTorch.  It runs automatically when a
CUDA device is available and is skipped otherwise; --gpu-steps on / off overrides this.  The
dataset must be final before the run: e0_prepare stops the run when an image cannot be
protected, and every experiment refuses to mix results of different versions of the dataset.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from experiments._procs import default_procs                    # noqa: E402  (no heavy imports)
STEPS = [("e0_prepare", "e0_prepare", []), ("e1_fidelity", "e1_fidelity", []), ("e2_robustness", "e2_robustness", []),
         ("e3_decision", "e3_decision", []), ("e4_ablation", "e4_ablation", []), ("e5_sensitivity", "e5_sensitivity", []),
         ("e6_security", "e6_security", []), ("e6b_regeneration", "e6b_regeneration", []),
         ("e7_integrity", "e7_integrity", []), ("e8_baselines", "e8_baselines", []),
         ("e9_timing", "e9_scale", ["--part", "timing"]), ("e9_scale", "e9_scale", []), ("make_figures", "make_figures", [])]
NO_OPTIONS = ("e0_prepare", "make_figures")
DESIGN = ("e4_ablation", "e5_sensitivity", "e9_timing", "e9_scale")      # steps affected by --design-limit
OPTIONAL = ("e6b_regeneration",)


def gpu_ready(env, smoke):
    """PyTorch with a CUDA device (in smoke mode PyTorch alone suffices for the self-test)."""
    code = "import torch, sys; sys.exit(0 if (torch.cuda.is_available() or %r) else 3)" % bool(smoke)
    return subprocess.call([sys.executable, "-c", code], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def complete(step, results):
    if step == "e0_prepare":
        return os.path.exists(os.path.join(results, "e0_prepare", "dataset_table.csv"))
    if step == "make_figures":
        return os.path.exists(os.path.join(results, "figures", "figures_index.csv"))
    if step == "e9_timing":
        d = os.path.join(results, "e9_scale", "parts")
        return os.path.isdir(d) and any(f.startswith("timing=") for f in os.listdir(d))
    return os.path.exists(os.path.join(results, step, "config.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--budget", type=float, default=1e9, help="time budget of this invocation (seconds)")
    p.add_argument("--procs", type=int, default=default_procs(), help="worker processes (default: see experiments/_procs.py)")
    p.add_argument("--only", nargs="*", default=[], help="run only these steps")
    p.add_argument("--fresh", action="store_true", help="discard the stored results of the selected steps first")
    p.add_argument("--smoke", action="store_true", help="quick check: 1 image per modality, 10 attacks, results_smoke/")
    p.add_argument("--status", action="store_true")
    p.add_argument("--vgg", default=os.path.join(ROOT, "weights", "vgg19_imagenet.pth"))
    p.add_argument("--design-limit", type=int, default=0,
                   help="images per modality used by E4, E5 and E9 (0 = all images)")
    p.add_argument("--gpu-steps", choices=("auto", "on", "off"), default="auto",
                   help="learned regeneration (E6b): auto = only when a CUDA device is available")
    p.add_argument("--diffusion-model", default="", help="passed to e6b_regeneration")
    a = p.parse_args()
    env = dict(os.environ)
    if a.smoke:
        env["CMPB_SMOKE"] = "1"
    results = os.path.join(ROOT, "results_smoke" if env.get("CMPB_SMOKE") == "1" else "results")
    if a.status:
        for label, _, _ in STEPS:
            state = "complete" if complete(label, results) else ("pending (optional)" if label in OPTIONAL else "pending")
            print("%-16s %s" % (label, state))
        return 0
    steps = [s for s in STEPS if not a.only or s[0] in a.only or s[1] in a.only]
    subprocess.call([sys.executable, "-c",
                     "import json, os; from experiments import common as X; os.makedirs(X.RESULTS, exist_ok=True); "
                     "json.dump(X.environment(), open(os.path.join(X.RESULTS, 'environment.json'), 'w'), indent=2)"],
                    cwd=ROOT, env=env)
    t0 = time.time()
    freshed = set()
    for label, module, extra in steps:
        left = a.budget - (time.time() - t0)
        if left < 10:
            print("[run_all] budget exhausted before %s" % label)
            return 1
        cmd = [sys.executable, "-m", "experiments." + module] + extra
        if label == "e6b_regeneration":
            smoke = env.get("CMPB_SMOKE") == "1"
            if a.gpu_steps == "off" or (a.gpu_steps == "auto" and not a.only and not gpu_ready(env, smoke)) \
                    or (a.gpu_steps == "auto" and a.only and label not in a.only):
                print("[run_all] e6b_regeneration skipped (no CUDA device or --gpu-steps off)", flush=True)
                continue
            cmd += ["--self-test"] if smoke else ((["--diffusion-model", a.diffusion_model]) if a.diffusion_model else [])
        if a.design_limit and label in DESIGN:
            cmd += ["--limit", str(a.design_limit)]
        if label not in NO_OPTIONS:
            cmd += ["--budget", "%.0f" % max(5.0, left - 8.0), "--procs", "1" if label == "e9_timing" else str(a.procs)]
            if a.fresh and module not in freshed:
                cmd.append("--fresh")
                freshed.add(module)
        if label == "e8_baselines":
            cmd += ["--vgg", a.vgg]
        print("[run_all] %s  (%s)" % (" ".join(cmd[2:]), time.strftime("%H:%M:%S")), flush=True)
        t1 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        print("[run_all] %s finished in %.0f s with exit code %d" % (label, time.time() - t1, rc), flush=True)
        if rc != 0 and label in OPTIONAL:
            print("[run_all] optional step %s did not complete; continuing" % label)
            continue
        if rc != 0 and label != "make_figures":
            print("[run_all] %s is not complete; run the same command again to continue" % label)
            return 1
    print("[run_all] all selected steps complete (%.0f s); results in %s" % (time.time() - t0, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
