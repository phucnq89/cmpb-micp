"""Learned regeneration attacks (optional; needs PyTorch, runs on a GPU or slowly on a CPU).

A regeneration attack does not process the image with a hand-designed filter: it passes the
protected image through a generative model that re-synthesises it from a compact latent
representation.  The output looks like the input, but every pixel has been generated anew,
which removes signals that are not part of the learned image manifold.  Three families of
publicly available, pre-trained models are supported:

    vae_*    variational autoencoders of latent diffusion models (encode, decode)
    codec_*  learned image compression networks at several rate points (CompressAI)
    diff_*   latent diffusion regeneration: encode, add noise up to a strength, denoise

Every attack is a function  uint8 RGB (H, W, 3) -> uint8 RGB (H, W, 3).  A model that cannot
be loaded (package or weights not available) is reported and skipped; nothing else depends
on this module.
"""
import numpy as np

VAES = {"vae_sd": ("stabilityai/sd-vae-ft-mse", "Latent-diffusion autoencoder (KL-f8, SD)"),
        "vae_sdxl": ("stabilityai/sdxl-vae", "Latent-diffusion autoencoder (KL-f8, SDXL)")}
CODECS = {"codec_bmshj_q1": ("bmshj2018_factorized", 1, "Learned codec, factorized prior, quality 1"),
          "codec_bmshj_q3": ("bmshj2018_factorized", 3, "Learned codec, factorized prior, quality 3"),
          "codec_bmshj_q6": ("bmshj2018_factorized", 6, "Learned codec, factorized prior, quality 6"),
          "codec_cheng_q1": ("cheng2020_anchor", 1, "Learned codec, Cheng2020 anchor, quality 1"),
          "codec_cheng_q3": ("cheng2020_anchor", 3, "Learned codec, Cheng2020 anchor, quality 3"),
          "codec_cheng_q6": ("cheng2020_anchor", 6, "Learned codec, Cheng2020 anchor, quality 6")}
DIFFUSION = {"diff_s0.10": (0.10, "Latent diffusion regeneration, strength 0.10"),
             "diff_s0.20": (0.20, "Latent diffusion regeneration, strength 0.20"),
             "diff_s0.30": (0.30, "Latent diffusion regeneration, strength 0.30")}
DEFAULT = list(VAES) + list(CODECS) + list(DIFFUSION)


def labels():
    out = {k: v[1] for k, v in VAES.items()}
    out.update({k: v[2] for k, v in CODECS.items()})
    out.update({k: v[1] for k, v in DIFFUSION.items()})
    out["ae_untrained"] = "Untrained autoencoder (installation check only)"
    return out


def torch_info():
    """Versions and device, or None when PyTorch is not installed."""
    try:
        import torch
    except ImportError:
        return None
    info = {"torch": torch.__version__, "cuda": bool(torch.cuda.is_available())}
    if info["cuda"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2.0 ** 30, 1)
    for pkg in ("diffusers", "compressai"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    return info


def _to_tensor(torch, rgb, device, lo_hi):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float().to(device) / 255.0
    return x * 2.0 - 1.0 if lo_hi == "sym" else x


def _to_uint8(torch, y, lo_hi):
    y = (y.float().clamp(-1, 1) + 1.0) * 127.5 if lo_hi == "sym" else y.float().clamp(0, 1) * 255.0
    return y.round().byte()[0].permute(1, 2, 0).cpu().numpy()


def _pad(torch, x, mult):
    h, w = x.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, h, w


def build(name, device="cuda", diffusion_model="", seed=2026):
    """Return the attack function of one model.  Raises with a readable message when the
    model cannot be provided."""
    import torch
    if name in VAES or name == "ae_untrained":
        from diffusers import AutoencoderKL
        if name == "ae_untrained":
            torch.manual_seed(seed)
            vae = AutoencoderKL(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2,
                                up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4, norm_num_groups=8)
        else:
            vae = AutoencoderKL.from_pretrained(VAES[name][0])
        vae = vae.to(device).eval()

        def run(rgb):
            with torch.no_grad():
                x, h, w = _pad(torch, _to_tensor(torch, rgb, device, "sym"), 8)
                y = vae.decode(vae.encode(x).latent_dist.mode()).sample[..., :h, :w]
            return _to_uint8(torch, y, "sym")
        return run
    if name in CODECS:
        from compressai import zoo
        arch, q, _ = CODECS[name]
        net = getattr(zoo, arch)(quality=q, pretrained=True).to(device).eval()

        def run(rgb):
            with torch.no_grad():
                x, h, w = _pad(torch, _to_tensor(torch, rgb, device, "unit"), 64)
                y = net(x)["x_hat"][..., :h, :w]
            return _to_uint8(torch, y, "unit")
        return run
    if name in DIFFUSION:
        if not diffusion_model:
            raise RuntimeError("no diffusion model given (--diffusion-model <Hugging Face id or local folder>)")
        from diffusers import AutoPipelineForImage2Image
        from PIL import Image
        strength = DIFFUSION[name][0]
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        pipe = AutoPipelineForImage2Image.from_pretrained(diffusion_model, torch_dtype=dtype, safety_checker=None,
                                                          requires_safety_checker=False).to(device)
        pipe.set_progress_bar_config(disable=True)

        def run(rgb):
            g = torch.Generator(device="cpu").manual_seed(seed)
            out = pipe(prompt="", image=Image.fromarray(rgb), strength=strength, guidance_scale=1.0,
                       num_inference_steps=50, generator=g, output_type="np").images[0]
            out = (np.clip(out, 0, 1) * 255.0).round().astype(np.uint8)
            if out.shape[:2] != rgb.shape[:2]:
                import cv2
                out = cv2.resize(out, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            return out
        return run
    raise KeyError("unknown regeneration attack: %s" % name)


def apply(fn, img):
    """Apply an RGB attack to a host image; greyscale images are replicated to three channels
    and averaged back, so that the output has the format of the input."""
    if img.ndim == 2:
        out = fn(np.repeat(img[..., None], 3, axis=2)).astype(np.float32).mean(axis=2)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return fn(img)
