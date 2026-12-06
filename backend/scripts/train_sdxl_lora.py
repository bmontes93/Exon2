"""Memory-optimized SDXL LoRA Trainer for NVIDIA RTX 3070 (8 GB VRAM).

Strategy for 8 GB VRAM (zero OOM):
1. Pre-encode all 768x768 images with SDXL VAE (fp32) -> cache latents in RAM -> free VAE.
2. Pre-encode all captions with CLIP-L & OpenCLIP-G -> cache embeds in RAM -> free encoders.
3. Load ONLY SDXL UNet (fp16) + PEFT LoRA (rank=16, fp32 trainable params) + gradient checkpointing.
4. Train with Min-SNR weighting (gamma=5.0) & cosine LR, then export standard Diffusers LoRA weights.
"""
import gc
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

os.environ["HF_HOME"] = "D:/EXON2/models/huggingface"
os.environ["TORCH_HOME"] = "D:/EXON2/models/torch"

from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer


BASE_MODEL_DIR = Path("D:/EXON2/models/diffusion/sdxl-base-1.0")
DATASET_DIR = Path("D:/EXON2/datasets/masiel_sdxl_lora")
OUTPUT_DIR = Path("D:/EXON2/models/loras/masiel_sdxl_lora")

IMAGE_SIZE = 768
LORA_RANK = 24
LORA_ALPHA = 24
TOTAL_STEPS = 1000
GRAD_ACCUM = 2
LEARNING_RATE = 1e-4
SNR_GAMMA = 5.0


def compute_snr_weights(noise_scheduler, timesteps: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(timesteps.device)
    sqrt_alphas = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alphas / sqrt_one_minus) ** 2
    mse_loss_weights = torch.stack([snr, gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0]
    return mse_loss_weights / (snr + 1e-8)


def main():
    print("=" * 76)
    print("  EXON-FACE :: ENTRENAMIENTO LORA SDXL MULTI-ANGULO (RTX 3070 8GB)")
    print("=" * 76)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("[!] CUDA no disponible.")
        return

    print(f"[*] GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")

    img_paths = sorted(DATASET_DIR.glob("*.png"))
    if not img_paths:
        print(f"[!] No se encontraron imágenes PNG en {DATASET_DIR}")
        return
    print(f"[*] Imágenes curadas encontradas: {len(img_paths)}")

    # ------------------------------------------------------------------
    # PHASE A1: Pre-encode all image latents with SDXL VAE (fp32 -> fp16)
    # ------------------------------------------------------------------
    print("\n[*] 1/4 Pre-codificando latentes con SDXL VAE...")
    vae = AutoencoderKL.from_pretrained(str(BASE_MODEL_DIR), subfolder="vae", torch_dtype=torch.float32).to(device)
    vae.requires_grad_(False)
    vae.eval()

    tfm = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    cached_samples = []
    with torch.no_grad():
        for p in img_paths:
            pil = Image.open(p).convert("RGB")
            txt_p = p.with_suffix(".txt")
            caption = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else "photorealistic portrait of ohwx woman"

            # Original + horizontal flip (doubles multi-angle coverage cleanly!)
            for is_flip in (False, True):
                img_v = pil.transpose(Image.FLIP_LEFT_RIGHT) if is_flip else pil
                cap_v = caption
                if is_flip:
                    if "facing left" in cap_v:
                        cap_v = cap_v.replace("facing left", "facing right")
                    elif "facing right" in cap_v:
                        cap_v = cap_v.replace("facing right", "facing left")

                px = tfm(img_v).unsqueeze(0).to(device=device, dtype=torch.float32)
                latent = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
                cached_samples.append((latent.squeeze(0).to(dtype=torch.float16, device="cpu"), cap_v))

    del vae
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[OK] {len(cached_samples)} latentes cacheados en RAM (original + flip). VAE liberado de VRAM.")

    # ------------------------------------------------------------------
    # PHASE A2: Pre-encode unique captions with CLIP-L & OpenCLIP-G
    # ------------------------------------------------------------------
    print("\n[*] 2/4 Pre-codificando prompts con CLIP-L y OpenCLIP-G...")
    tok1 = CLIPTokenizer.from_pretrained(str(BASE_MODEL_DIR), subfolder="tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(str(BASE_MODEL_DIR), subfolder="tokenizer_2")
    te1 = CLIPTextModel.from_pretrained(str(BASE_MODEL_DIR), subfolder="text_encoder", torch_dtype=torch.float16).to(device)
    te2 = CLIPTextModelWithProjection.from_pretrained(str(BASE_MODEL_DIR), subfolder="text_encoder_2", torch_dtype=torch.float16).to(device)
    te1.eval()
    te2.eval()

    unique_captions = sorted(set(c for _, c in cached_samples))
    caption_cache = {}
    with torch.no_grad():
        for cap in unique_captions:
            i1 = tok1(cap, padding="max_length", max_length=tok1.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
            i2 = tok2(cap, padding="max_length", max_length=tok2.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
            o1 = te1(i1, output_hidden_states=True).hidden_states[-2]
            o2_all = te2(i2, output_hidden_states=True)
            o2 = o2_all.hidden_states[-2]
            pooled = o2_all[0]
            prompt_embeds = torch.cat([o1, o2], dim=-1).squeeze(0).to("cpu")
            caption_cache[cap] = (prompt_embeds, pooled.squeeze(0).to("cpu"))

    del te1, te2, tok1, tok2
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[OK] {len(caption_cache)} prompts cacheados en RAM. Text Encoders liberados de VRAM.")

    # ------------------------------------------------------------------
    # PHASE B: Load ONLY SDXL UNet + PEFT LoRA on RTX 3070 (8 GB)
    # ------------------------------------------------------------------
    print(f"\n[*] 3/4 Cargando SDXL UNet (fp16) e inyectando LoRA (rank={LORA_RANK})...")
    noise_scheduler = DDPMScheduler.from_pretrained(str(BASE_MODEL_DIR), subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(
        str(BASE_MODEL_DIR), subfolder="unet", torch_dtype=torch.float16
    ).to(device)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        lora_dropout=0.05,
        bias="none",
    )
    unet = get_peft_model(unet, lora_config)
    # Keep trainable LoRA weights in fp32 for numerically stable AdamW updates
    trainable_params = []
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            trainable_params.append(p)
    unet.print_trainable_parameters()

    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")

    add_time_ids = torch.tensor(
        [[IMAGE_SIZE, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE]],
        device=device,
        dtype=torch.float16,
    )

    print(f"\n[*] 4/4 Entrenando SDXL LoRA ({TOTAL_STEPS} pasos, grad_accum={GRAD_ACCUM})...")
    unet.train()
    t0 = time.time()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, TOTAL_STEPS + 1):
        latent_cpu, cap = random.choice(cached_samples)
        prompt_cpu, pooled_cpu = caption_cache[cap]

        latents = latent_cpu.unsqueeze(0).to(device=device, dtype=torch.float16)
        prompt_embeds = prompt_cpu.unsqueeze(0).to(device=device, dtype=torch.float16)
        pooled_embeds = pooled_cpu.unsqueeze(0).to(device=device, dtype=torch.float16)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": add_time_ids},
            ).sample

            raw_loss = F.mse_loss(model_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            snr_w = compute_snr_weights(noise_scheduler, timesteps, gamma=SNR_GAMMA)
            loss = (raw_loss * snr_w).mean() / GRAD_ACCUM

        scaler.scale(loss).backward()
        running_loss += float(loss.item()) * GRAD_ACCUM

        if step % GRAD_ACCUM == 0:
            # Cosine LR decay with 20-step warmup
            progress = step / TOTAL_STEPS
            if step < 20:
                lr_scale = step / 20.0
            else:
                lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (progress - 20 / TOTAL_STEPS) / (1.0 - 20 / TOTAL_STEPS)))
            for pg in optimizer.param_groups:
                pg["lr"] = LEARNING_RATE * lr_scale

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % 50 == 0 or step == TOTAL_STEPS:
            avg_loss = running_loss / 50.0 if step % 50 == 0 else running_loss / max(1, step % 50)
            elapsed = time.time() - t0
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"    Step {step:4d}/{TOTAL_STEPS} | Loss: {avg_loss:.4f} | Elapsed: {elapsed:5.1f}s | Peak VRAM: {vram_gb:.2f} GB", flush=True)
            running_loss = 0.0

        if step == 500:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            raw_mid = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            mid_state = {k.replace("base_model.model.", ""): v for k, v in raw_mid.items()}
            StableDiffusionXLPipeline.save_lora_weights(
                save_directory=str(OUTPUT_DIR),
                unet_lora_layers=mid_state,
                safe_serialization=True,
            )
            print(f"    [Checkpoint 500] Guardado intermedio en {OUTPUT_DIR}", flush=True)

    # Export in standard Diffusers LoRA safetensors format (strip PEFT base_model.model. wrapper)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_lora_state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    unet_lora_state = {
        k.replace("base_model.model.", ""): v for k, v in raw_lora_state.items()
    }
    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(OUTPUT_DIR),
        unet_lora_layers=unet_lora_state,
        safe_serialization=True,
    )
    print(f"\n[OK] LoRA SDXL de Masiel guardado exitosamente en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
