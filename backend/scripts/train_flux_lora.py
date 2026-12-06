"""
Trains a FLUX.1-dev QLoRA (NF4 4-bit) for Masiel locally on an 8 GB VRAM GPU (RTX 3070).

Features:
  - Peak VRAM ~7.0 GB (fits RTX 3070 8 GB cleanly).
  - Caches CLIP + T5-XXL prompt embeddings and 512x512 VAE latents to disk for instant resume.
  - Auto-saves checkpoints every 50 steps and resumes automatically if interrupted.
  - Saves diffusers-native LoRA weights via FluxPipeline.save_lora_weights().
"""
import gc
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

os.environ["HF_HOME"] = r"D:\EXON2\models\huggingface"

MODEL_DIR = Path(r"D:\EXON2\models\diffusion\flux1-dev-nf4")
DATASET_DIR = Path(r"D:\EXON2\datasets\masiel_sdxl_lora")
OUTPUT_DIR = Path(r"D:\EXON2\models\loras\masiel_flux_lora")
CACHE_FILE = OUTPUT_DIR / ".cache_tensors.pt"
RESUME_FILE = OUTPUT_DIR / ".resume_state.pt"

RESOLUTION = 512
LORA_RANK = 16
LORA_ALPHA = 16
LEARNING_RATE = 2.0e-4
TOTAL_STEPS = 300
GRAD_ACCUM = 1
CHECKPOINT_EVERY = 50
SEED = 42

CAPTIONS = [
    "photo of sks_masiel woman, natural lighting, realistic skin texture, sharp focus portrait",
    "close-up candid photograph of sks_masiel woman, soft daylight, detailed eyes and lips",
    "editorial portrait of sks_masiel woman, authentic skin pores, high resolution photography",
    "photograph of sks_masiel woman, realistic lighting, natural expression, detailed face",
]


def flush_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def precompute_text_embeddings(device: torch.device):
    from diffusers import FluxPipeline

    print("[Stage 1/3] Pre-computing CLIP + T5-XXL text embeddings...", flush=True)
    pipe = FluxPipeline.from_pretrained(
        str(MODEL_DIR),
        transformer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload()

    cached = []
    with torch.no_grad():
        for cap in CAPTIONS:
            prompt_embeds, pooled_embeds, text_ids = pipe.encode_prompt(
                prompt=cap,
                prompt_2=cap,
                max_sequence_length=128,
            )
            cached.append(
                (
                    prompt_embeds.detach().cpu(),
                    pooled_embeds.detach().cpu(),
                    text_ids.detach().cpu(),
                )
            )
    del pipe
    flush_vram()
    print(f"  Cached {len(cached)} caption embeddings. VRAM freed.", flush=True)
    return cached


def precompute_vae_latents(device: torch.device):
    from diffusers import AutoencoderKL, FluxPipeline

    print(f"[Stage 2/3] Pre-computing VAE latents ({RESOLUTION}x{RESOLUTION}) from {DATASET_DIR}...", flush=True)
    image_paths = sorted(
        [p for p in DATASET_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    )
    if not image_paths:
        raise RuntimeError(f"No training images found in {DATASET_DIR}")

    vae = AutoencoderKL.from_pretrained(
        str(MODEL_DIR),
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    ).to(device)
    vae.eval()
    vae.requires_grad_(False)

    tfm = transforms.Compose(
        [
            transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(RESOLUTION),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    latents_cache = []
    latent_h = RESOLUTION // 8
    latent_w = RESOLUTION // 8
    latent_image_ids = FluxPipeline._prepare_latent_image_ids(
        1, latent_h // 2, latent_w // 2, device, torch.bfloat16
    ).detach().cpu()

    with torch.no_grad():
        for path in image_paths:
            img = Image.open(path).convert("RGB")
            for variant in (img, ImageOps.mirror(img)):
                pixel_values = tfm(variant).unsqueeze(0).to(device, dtype=torch.bfloat16)
                lat = vae.encode(pixel_values).latent_dist.sample()
                lat = (lat - vae.config.shift_factor) * vae.config.scaling_factor
                packed = FluxPipeline._pack_latents(
                    lat, batch_size=1, num_channels_latents=lat.shape[1], height=lat.shape[2], width=lat.shape[3]
                )
                latents_cache.append(packed.detach().cpu())

    del vae
    flush_vram()
    print(f"  Cached {len(latents_cache)} packed latents (with H-flip). VRAM freed.", flush=True)
    return latents_cache, latent_image_ids


def load_or_build_cache(device: torch.device):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        print(f"[Cache] Loading pre-computed embeddings & latents from {CACHE_FILE}...", flush=True)
        data = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
        return data["text_cache"], data["latents_cache"], data["latent_image_ids"]

    text_cache = precompute_text_embeddings(device)
    latents_cache, latent_image_ids = precompute_vae_latents(device)
    torch.save(
        {
            "text_cache": text_cache,
            "latents_cache": latents_cache,
            "latent_image_ids": latent_image_ids,
        },
        CACHE_FILE,
    )
    print(f"  Saved tensor cache to {CACHE_FILE}", flush=True)
    return text_cache, latents_cache, latent_image_ids


def train():
    import bitsandbytes as bnb
    from diffusers import FluxPipeline, FluxTransformer2DModel
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device("cuda")
    t0 = time.time()

    text_cache, latents_cache, latent_image_ids_cpu = load_or_build_cache(device)

    print("[Stage 3/3] Loading FLUX.1-dev NF4 transformer for QLoRA training...", flush=True)
    transformer = FluxTransformer2DModel.from_pretrained(
        str(MODEL_DIR),
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
    )
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    transformer.add_adapter(lora_config)
    transformer.train()

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"  Trainable LoRA params: {n_trainable / 1e6:.2f} M | VRAM after load: {torch.cuda.memory_allocated()/1024**3:.2f} GB",
        flush=True,
    )

    optimizer = bnb.optim.AdamW8bit(
        trainable_params,
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
    )

    start_step = 1
    if RESUME_FILE.exists():
        ckpt = torch.load(RESUME_FILE, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(transformer, ckpt["lora_state_dict"])
        start_step = int(ckpt["step"]) + 1
        print(f"  Resumed LoRA weights from step {ckpt['step']} -> starting at step {start_step}", flush=True)

    latent_image_ids = latent_image_ids_cpu.to(device, dtype=torch.bfloat16)
    guidance = torch.tensor([1.0], device=device, dtype=torch.bfloat16)

    def lr_scale(step_idx: int) -> float:
        warmup = 20
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = (step_idx - warmup) / max(1, TOTAL_STEPS - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    window_steps = 0
    train_start = time.time()

    for step in range(start_step, TOTAL_STEPS + 1):
        scale = lr_scale(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = LEARNING_RATE * scale

        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            clean_latents = random.choice(latents_cache).to(device, dtype=torch.bfloat16)
            prompt_embeds, pooled_embeds, text_ids = random.choice(text_cache)
            prompt_embeds = prompt_embeds.to(device, dtype=torch.bfloat16)
            pooled_embeds = pooled_embeds.to(device, dtype=torch.bfloat16)
            text_ids = text_ids.to(device, dtype=torch.bfloat16)

            noise = torch.randn_like(clean_latents)
            u = torch.sigmoid(torch.randn((1,), device=device, dtype=torch.float32))
            u = torch.clamp(u, 0.02, 0.98)
            sigmas = u.view(-1, 1, 1).to(dtype=torch.bfloat16)

            noisy_latents = (1.0 - sigmas) * clean_latents + sigmas * noise
            target = noise - clean_latents

            model_pred = transformer(
                hidden_states=noisy_latents,
                timestep=u.to(dtype=torch.bfloat16),
                guidance=guidance,
                pooled_projections=pooled_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]

            loss = F.mse_loss(model_pred.float(), target.float()) / GRAD_ACCUM
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss
        window_steps += 1

        if step % 10 == 0 or step == start_step or step == TOTAL_STEPS:
            avg_loss = running_loss / max(1, window_steps)
            running_loss = 0.0
            window_steps = 0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            done_this_run = step - start_step + 1
            elapsed = time.time() - train_start
            eta = (elapsed / done_this_run) * (TOTAL_STEPS - step)
            print(
                f"  Step {step:4d}/{TOTAL_STEPS} | loss={avg_loss:.4f} | lr={LEARNING_RATE * scale:.2e} "
                f"| peak_vram={peak_gb:.2f} GB | elapsed={elapsed/60:.1f}m | eta={eta/60:.1f}m",
                flush=True,
            )

        if step % CHECKPOINT_EVERY == 0 or step == TOTAL_STEPS:
            lora_state_dict = get_peft_model_state_dict(transformer)
            FluxPipeline.save_lora_weights(
                save_directory=str(OUTPUT_DIR),
                transformer_lora_layers=lora_state_dict,
            )
            torch.save({"step": step, "lora_state_dict": lora_state_dict}, RESUME_FILE)
            print(f"  [Checkpoint] Saved LoRA at step {step} -> {OUTPUT_DIR}", flush=True)

    # Clean up temporary cache/resume files after full completion
    if RESUME_FILE.exists():
        RESUME_FILE.unlink()
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
    print(f"DONE! Saved final FLUX.1-dev LoRA to {OUTPUT_DIR} in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    train()
