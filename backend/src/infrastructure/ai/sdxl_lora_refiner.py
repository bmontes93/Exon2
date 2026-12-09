"""SDXL Base 1.0 + Subject LoRA Face Refiner (100% local on RTX 3070 8 GB, ~15-20s/photo)."""
import gc
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.infrastructure.config import get_models_dir

logger = logging.getLogger(__name__)


class SdxlLoraRefinerAdapter:
    """
    Refines a canonical 512x512 aligned face crop (upscaled to 768x768 to match LoRA training
    resolution) using SDXL Base 1.0 + subject LoRA (e.g. masiel_sdxl_lora).

    Fits comfortably in 8 GB VRAM (~5.5-6.2 GB peak) with model_cpu_offload + VAE slicing.
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        loras_root: Optional[str] = None,
    ):
        models_root = get_models_dir()
        self._model_dir = Path(model_dir) if model_dir else (models_root / "diffusion" / "sdxl-base-1.0")
        self._realvis_ckpt = self._model_dir.parent / "RealVisXL_V5.0" / "RealVisXL_V5.0_fp16.safetensors"
        self._fp16_vae_dir = self._model_dir.parent / "sdxl-vae-fp16-fix"
        self._loras_root = Path(loras_root) if loras_root else (models_root / "loras")
        self._pipe = None
        self._loaded_lora_subject: Optional[str] = None

    def is_available(self) -> bool:
        return self._realvis_ckpt.exists() or (self._model_dir / "model_index.json").exists()

    def get_lora_path(self, subject_id: str) -> Optional[Path]:
        cand = self._loras_root / f"{subject_id}_sdxl_lora"
        if (cand / "pytorch_lora_weights.safetensors").exists():
            return cand
        return None

    def _ensure_pipeline(self, subject_id: str) -> None:
        import torch
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            EulerAncestralDiscreteScheduler,
            StableDiffusionXLImg2ImgPipeline,
        )

        os.environ.setdefault("HF_HOME", str(get_models_dir() / "huggingface"))

        if self._pipe is None:
            if not self.is_available():
                raise RuntimeError(f"SDXL checkpoint not found at {self._realvis_ckpt} or {self._model_dir}.")

            vae = None
            if (self._fp16_vae_dir / "config.json").exists():
                vae = AutoencoderKL.from_pretrained(str(self._fp16_vae_dir), torch_dtype=torch.float16)

            if self._realvis_ckpt.exists():
                logger.info("Loading RealVisXL V5.0 (fp16) + fp16-fix VAE for photorealistic LoRA refinement...")
                pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
                    str(self._realvis_ckpt),
                    vae=vae,
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                )
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    use_karras_sigmas=True,
                    algorithm_type="sde-dpmsolver++",
                )
            else:
                logger.info("Loading SDXL Base 1.0 Img2Img pipeline for local LoRA refinement...")
                pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                    str(self._model_dir),
                    vae=vae,
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                    variant="fp16" if (self._model_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists() else None,
                )
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

            pipe.enable_model_cpu_offload()
            if hasattr(pipe, "vae") and pipe.vae is not None:
                if hasattr(pipe.vae, "enable_slicing"):
                    pipe.vae.enable_slicing()
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
            self._pipe = pipe
            self._loaded_lora_subject = None

        lora_dir = self.get_lora_path(subject_id)
        if lora_dir is not None and self._loaded_lora_subject != subject_id:
            if self._loaded_lora_subject is not None:
                try:
                    self._pipe.unload_lora_weights()
                except Exception:
                    pass
            logger.info("Loading SDXL LoRA for subject '%s' from %s", subject_id, lora_dir)
            self._pipe.load_lora_weights(str(lora_dir))
            self._loaded_lora_subject = subject_id
        elif lora_dir is None and self._loaded_lora_subject is not None:
            try:
                self._pipe.unload_lora_weights()
            except Exception:
                pass
            self._loaded_lora_subject = None

    def refine_aligned_512(
        self,
        aligned_bgr_512: np.ndarray,
        subject_id: str = "masiel",
        denoise_strength: float = 0.26,
        lora_scale: float = 0.90,
        num_inference_steps: int = 20,
        guidance_scale: float = 5.5,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """
        Refines a canonical 512x512 aligned face crop at 768x768 with SDXL + Subject LoRA.
        Returns (refined_512_bgr, lora_applied).
        """
        import torch

        if not self.is_available():
            logger.warning("SDXL Base 1.0 not installed; returning 512x512 crop unchanged.")
            return aligned_bgr_512, False

        self._ensure_pipeline(subject_id)
        lora_applied = self._loaded_lora_subject == subject_id

        crop_rgb = cv2.cvtColor(aligned_bgr_512, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb).resize((768, 768), Image.Resampling.LANCZOS)

        trigger = "ohwx woman" if lora_applied else "woman"
        prompt = (
            f"raw unedited candid close-up photograph of {trigger}, visible natural skin pores, "
            "subtle skin texture and imperfections, soft natural light, 50mm lens, authentic DSLR photo"
        )
        negative_prompt = (
            "smooth skin, plastic, waxy, airbrushed, flawless skin, glossy, beauty filter, "
            "cartoon, anime, 3d render, cgi, blurry, deformed eyes, distorted mouth, oversaturated, heavy makeup"
        )

        strength = float(np.clip(denoise_strength, 0.18, 0.65))
        steps = int(max(12, min(40, num_inference_steps)))
        # Ensure at least 4 actual denoising steps when strength is low
        if int(steps * strength) < 5:
            steps = int(np.ceil(5.0 / strength))

        generator = torch.Generator(device="cpu").manual_seed(seed)
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "image": crop_pil,
            "strength": strength,
            "num_inference_steps": steps,
            "guidance_scale": float(guidance_scale),
            "generator": generator,
        }
        if lora_applied:
            kwargs["cross_attention_kwargs"] = {"scale": float(np.clip(lora_scale, 0.0, 1.3))}

        with torch.inference_mode():
            out_pil = self._pipe(**kwargs).images[0]

        out_rgb = np.array(out_pil.resize((512, 512), Image.Resampling.LANCZOS))
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        # Blend 75% SDXL+LoRA photorealism with 25% HyperSwap 256 micro-sharpness
        # to retain high biometric similarity while keeping natural LoRA skin & lighting
        blended = np.clip(
            out_bgr.astype(np.float32) * 0.75 + aligned_bgr_512.astype(np.float32) * 0.25,
            0,
            255,
        ).astype(np.uint8)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return blended, lora_applied
