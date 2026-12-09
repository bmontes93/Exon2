"""FLUX.1-dev NF4 + Subject LoRA Face Inpainting Refiner for 8 GB VRAM GPUs."""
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


class FluxLoraRefinerAdapter:
    """
    Refines a face-swapped crop using FLUX.1-dev (4-bit NF4) + Subject QLoRA inpainting.

    Designed for 8 GB VRAM (RTX 3070) + 32 GB RAM:
      - Lazy-loads FluxInpaintPipeline with enable_model_cpu_offload() + VAE slicing/tiling.
      - Operates on a 512x512 face-context crop with a soft feathered inpainting mask.
      - Automatically loads D:\\EXON2\\models\\loras\\{subject_id}_flux_lora if present.
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        loras_root: Optional[str] = None,
    ):
        models_root = get_models_dir()
        self._model_dir = Path(model_dir) if model_dir else (models_root / "diffusion" / "flux1-dev-nf4")
        self._loras_root = Path(loras_root) if loras_root else (models_root / "loras")
        self._pipe = None
        self._loaded_lora_subject: Optional[str] = None

    def is_available(self) -> bool:
        return (self._model_dir / "model_index.json").exists() and (
            self._model_dir / "transformer" / "diffusion_pytorch_model.safetensors"
        ).exists()

    def get_lora_path(self, subject_id: str) -> Optional[Path]:
        cand = self._loras_root / f"{subject_id}_flux_lora"
        if (cand / "pytorch_lora_weights.safetensors").exists():
            return cand
        return None

    def _ensure_pipeline(self, subject_id: str) -> None:
        import torch
        from diffusers import FluxInpaintPipeline

        os.environ.setdefault("HF_HOME", str(get_models_dir() / "huggingface"))

        if self._pipe is None:
            if not self.is_available():
                raise RuntimeError(
                    f"FLUX.1-dev NF4 weights not found at {self._model_dir}. "
                    "Run backend/scripts/download_flux_nf4.py first."
                )
            logger.info("Loading FLUX.1-dev NF4 FluxInpaintPipeline (sequential_cpu_offload)...")
            pipe = FluxInpaintPipeline.from_pretrained(
                str(self._model_dir),
                torch_dtype=torch.bfloat16,
            )
            pipe.enable_sequential_cpu_offload()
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
            logger.info("Loading FLUX LoRA weights for subject '%s' from %s", subject_id, lora_dir)
            self._pipe.load_lora_weights(str(lora_dir))
            self._loaded_lora_subject = subject_id
        elif lora_dir is None and self._loaded_lora_subject is not None:
            try:
                self._pipe.unload_lora_weights()
            except Exception:
                pass
            self._loaded_lora_subject = None

    def refine_face_region(
        self,
        swapped_bgr: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        subject_id: str = "masiel",
        denoise_strength: float = 0.42,
        lora_scale: float = 0.90,
        num_inference_steps: int = 18,
        guidance_scale: float = 3.5,
        resolution: int = 512,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """
        Refines the face region of `swapped_bgr` with FLUX.1-dev NF4 + subject LoRA.
        Returns (refined_full_bgr, lora_applied).
        """
        import torch

        if not self.is_available():
            logger.warning("FLUX.1-dev NF4 not installed; returning input unchanged.")
            return swapped_bgr, False

        self._ensure_pipeline(subject_id)
        lora_applied = self._loaded_lora_subject == subject_id

        h_img, w_img = swapped_bgr.shape[:2]
        x1, y1, x2, y2 = face_bbox
        fw = max(1, x2 - x1)
        fh = max(1, y2 - y1)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Square context crop (~1.85x face size) so FLUX sees surrounding lighting & hair
        side = int(max(fw, fh) * 1.85)
        side = max(128, min(side, min(w_img, h_img)))
        half = side // 2
        cx1 = int(round(cx)) - half
        cy1 = int(round(cy)) - half
        cx1 = max(0, min(cx1, w_img - side))
        cy1 = max(0, min(cy1, h_img - side))
        cx2 = cx1 + side
        cy2 = cy1 + side

        crop_bgr = swapped_bgr[cy1:cy2, cx1:cx2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb).resize((resolution, resolution), Image.Resampling.LANCZOS)

        # Build soft elliptical inpaint mask centered on the face inside the crop
        mask_np = np.zeros((resolution, resolution), dtype=np.uint8)
        rel_cx = int(((cx - cx1) / side) * resolution)
        rel_cy = int(((cy - cy1) / side) * resolution)
        rx = max(32, int((fw / side) * resolution * 0.54))
        ry = max(32, int((fh / side) * resolution * 0.58))
        cv2.ellipse(mask_np, (rel_cx, rel_cy), (rx, ry), 0, 0, 360, 255, -1)
        mask_soft = cv2.GaussianBlur(mask_np, (0, 0), sigmaX=max(10, resolution // 28))
        mask_pil = Image.fromarray(mask_soft, mode="L")

        trigger = "ohwx woman" if lora_applied else "woman"
        prompt = (
            f"photorealistic close-up portrait of {trigger}, authentic skin pores, "
            "natural lighting, exact same pose and expression, raw photo, sharp focus"
        )

        generator = torch.Generator(device="cpu").manual_seed(seed)
        kwargs = {
            "prompt": prompt,
            "image": crop_pil,
            "mask_image": mask_pil,
            "height": resolution,
            "width": resolution,
            "strength": float(np.clip(denoise_strength, 0.15, 0.75)),
            "num_inference_steps": int(max(8, min(32, num_inference_steps))),
            "guidance_scale": float(guidance_scale),
            "max_sequence_length": 128,
            "generator": generator,
        }
        if lora_applied:
            kwargs["joint_attention_kwargs"] = {"scale": float(np.clip(lora_scale, 0.0, 1.3))}

        with torch.inference_mode():
            out_pil = self._pipe(**kwargs).images[0]

        out_rgb = np.array(out_pil.resize((side, side), Image.Resampling.LANCZOS))
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        # Smoothly blend refined face crop back into full image
        blend_mask = cv2.resize(mask_soft, (side, side), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        blend_mask = np.clip(blend_mask, 0.0, 1.0)[..., None]

        result = swapped_bgr.copy()
        blended_crop = (
            out_bgr.astype(np.float32) * blend_mask
            + crop_bgr.astype(np.float32) * (1.0 - blend_mask)
        )
        result[cy1:cy2, cx1:cx2] = np.clip(blended_crop, 0, 255).astype(np.uint8)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return result, lora_applied

    def refine_aligned_512(
        self,
        aligned_bgr_512: np.ndarray,
        subject_id: str = "masiel",
        denoise_strength: float = 0.42,
        lora_scale: float = 0.90,
        num_inference_steps: int = 18,
        guidance_scale: float = 3.5,
        seed: int = 42,
    ) -> Tuple[np.ndarray, bool]:
        """
        Refines a canonical 512x512 aligned face crop directly with FLUX.1-dev NF4 + Subject QLoRA.
        Ideal for running inside ExecuteFaceSynthesisUseCase before BiSeNet + XSeg + Wavelet blending.
        """
        import torch

        if not self.is_available():
            logger.warning("FLUX.1-dev NF4 not installed; returning 512x512 crop unchanged.")
            return aligned_bgr_512, False

        self._ensure_pipeline(subject_id)
        lora_applied = self._loaded_lora_subject == subject_id

        crop_rgb = cv2.cvtColor(aligned_bgr_512, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb).resize((512, 512), Image.Resampling.LANCZOS)

        # Soft face-centered inpaint mask preserving border context of the 512x512 aligned crop
        mask_np = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(mask_np, (256, 268), (185, 210), 0, 0, 360, 255, -1)
        mask_soft = cv2.GaussianBlur(mask_np, (0, 0), sigmaX=22)
        mask_pil = Image.fromarray(mask_soft, mode="L")

        trigger = f"sks_{subject_id}" if lora_applied else "woman"
        prompt = (
            f"close-up candid photograph of {trigger} woman, authentic skin pores, "
            "natural lighting, exact same pose and expression, photorealistic, sharp focus"
        )

        generator = torch.Generator(device="cpu").manual_seed(seed)
        kwargs = {
            "prompt": prompt,
            "image": crop_pil,
            "mask_image": mask_pil,
            "height": 512,
            "width": 512,
            "strength": float(np.clip(denoise_strength, 0.15, 0.75)),
            "num_inference_steps": int(max(8, min(32, num_inference_steps))),
            "guidance_scale": float(guidance_scale),
            "max_sequence_length": 128,
            "generator": generator,
        }
        if lora_applied:
            kwargs["joint_attention_kwargs"] = {"scale": float(np.clip(lora_scale, 0.0, 1.3))}

        with torch.inference_mode():
            out_pil = self._pipe(**kwargs).images[0]

        out_rgb = np.array(out_pil.resize((512, 512), Image.Resampling.LANCZOS))
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return out_bgr, lora_applied
