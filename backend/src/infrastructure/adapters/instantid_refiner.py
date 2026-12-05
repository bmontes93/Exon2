"""Automatic Extreme-Angle 3D Face Refiner using SDXL-Lightning + InstantID Img2Img."""
from pathlib import Path
from typing import List, Optional
import numpy as np

from src.domain.entities import HeadPose3D


def _draw_instantid_kps(size: int, kps_512: np.ndarray) -> "PIL.Image.Image":
    """Draws the standard 5-point InstantID ControlNet keypoint map scaled to `size x size`."""
    import cv2
    from PIL import Image

    scale = float(size) / 512.0
    kps = np.asarray(kps_512, dtype=np.float32) * scale
    color_list = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    limb_seq = [[0, 2], [1, 2], [3, 2], [4, 2]]

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    stickwidth = max(2, int(4 * scale))

    for idx, (i, j) in enumerate(limb_seq):
        if i < len(kps) and j < len(kps):
            pt1 = (int(kps[i][0]), int(kps[i][1]))
            pt2 = (int(kps[j][0]), int(kps[j][1]))
            cv2.line(canvas, pt1, pt2, color_list[idx % len(color_list)], stickwidth)

    radius = max(4, int(8 * scale))
    for idx, pt in enumerate(kps[:5]):
        cv2.circle(canvas, (int(pt[0]), int(pt[1])), radius, color_list[idx % len(color_list)], -1)

    return Image.fromarray(canvas)


class InstantIDExtremeAngleRefiner:
    """
    Automatically refines 3D facial geometry (nose bridge, far eye, cheek/jaw contour)
    for extreme head poses (|yaw| > 45 deg or |pitch| > 25 deg) where 128x128 5-point
    swappers lose 3D consistency.

    Uses SDXL-Lightning (4-step UNet) + InstantID Img2Img in fp16 with CPU offload so it
    fits comfortably inside 8 GB VRAM (RTX 3070).
    """

    def __init__(
        self,
        model_cache_dir: Optional[str] = "D:/EXON2/models",
        yaw_threshold: float = 45.0,
        pitch_threshold: float = 25.0,
    ):
        self.model_cache_dir = Path(model_cache_dir) if model_cache_dir else None
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self._pipe = None
        self._load_attempted = False

    def should_refine(self, pose: HeadPose3D) -> bool:
        """Returns True automatically when head pose exceeds 5-point swapper geometry limits."""
        return abs(pose.yaw) > self.yaw_threshold or abs(pose.pitch) > self.pitch_threshold

    def compute_adaptive_strength(self, pose: HeadPose3D) -> float:
        """Scales Img2Img denoising strength smoothly based on pose extremity [0.30, 0.48]."""
        yaw_excess = max(0.0, (abs(pose.yaw) - self.yaw_threshold) / 40.0)
        pitch_excess = max(0.0, (abs(pose.pitch) - self.pitch_threshold) / 35.0)
        severity = float(np.clip(max(yaw_excess, pitch_excess), 0.0, 1.0))
        return round(0.30 + 0.18 * severity, 3)

    def _models_available(self) -> bool:
        if not self.model_cache_dir:
            return False
        diff_dir = self.model_cache_dir / "diffusion"
        return (
            (diff_dir / "sdxl-base-1.0").exists()
            and (diff_dir / "InstantID" / "ControlNetModel").exists()
            and (diff_dir / "InstantID" / "ip-adapter.bin").exists()
        )

    def _get_pipeline(self):
        if self._pipe is not None or self._load_attempted:
            return self._pipe

        self._load_attempted = True
        if not self._models_available():
            return None

        try:
            import sys
            import torch
            from diffusers import ControlNetModel, EulerDiscreteScheduler
            from safetensors.torch import load_file

            instantid_dir = str(Path(__file__).resolve().parent / "instantid")
            if instantid_dir not in sys.path:
                sys.path.insert(0, instantid_dir)

            from pipeline_stable_diffusion_xl_instantid_img2img import (
                StableDiffusionXLInstantIDImg2ImgPipeline,
            )

            diff_dir = self.model_cache_dir / "diffusion"
            controlnet = ControlNetModel.from_pretrained(
                str(diff_dir / "InstantID" / "ControlNetModel"),
                torch_dtype=torch.float16,
            )
            pipe = StableDiffusionXLInstantIDImg2ImgPipeline.from_pretrained(
                str(diff_dir / "sdxl-base-1.0"),
                controlnet=controlnet,
                torch_dtype=torch.float16,
            )

            # Load SDXL-Lightning 4-step UNet if present for fast 4-6 step refinement
            lightning_unet = diff_dir / "SDXL-Lightning" / "sdxl_lightning_4step_unet.safetensors"
            if lightning_unet.exists():
                pipe.unet.load_state_dict(load_file(str(lightning_unet), device="cpu"))
                pipe.scheduler = EulerDiscreteScheduler.from_config(
                    pipe.scheduler.config, timestep_spacing="trailing"
                )
                self._is_lightning = True
            else:
                pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
                self._is_lightning = False

            # Auto-load & fuse trained SDXL LoRA BEFORE InstantID attaches custom IP attention processors
            sdxl_lora_dir = self.model_cache_dir / "loras" / "masiel_sdxl_lora"
            self._has_sdxl_lora = False
            if sdxl_lora_dir.exists() and (sdxl_lora_dir / "pytorch_lora_weights.safetensors").exists():
                try:
                    pipe.load_lora_weights(str(sdxl_lora_dir))
                    pipe.fuse_lora(lora_scale=0.65)
                    pipe.unload_lora_weights()
                    self._has_sdxl_lora = True
                    print("[OK] SDXL LoRA cargado y fusionado en InstantIDExtremeAngleRefiner")
                except Exception as lora_err:
                    print(f"[!] Warning: Could not load SDXL LoRA: {lora_err}")

            pipe.load_ip_adapter_instantid(str(diff_dir / "InstantID" / "ip-adapter.bin"))

            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            if torch.cuda.is_available():
                pipe.enable_sequential_cpu_offload()
            self._pipe = pipe
        except Exception as e:
            print(f"[!] Warning: Could not initialize InstantID extreme-angle refiner: {e}")
            self._pipe = None

        return self._pipe

    def refine_aligned_face(
        self,
        aligned_swapped_bgr: np.ndarray,
        aligned_kps_512: np.ndarray,
        identity_embedding: List[float],
        target_pose: HeadPose3D,
        identity_weight: float = 1.0,
    ) -> np.ndarray:
        """
        Refines a 512x512 aligned face crop in extreme angles using InstantID Img2Img.
        Returns original crop unchanged if models are unavailable or pose is not extreme.
        """
        if aligned_swapped_bgr is None or aligned_swapped_bgr.size == 0:
            return aligned_swapped_bgr

        pipe = self._get_pipeline()
        if pipe is None:
            return aligned_swapped_bgr

        try:
            import cv2
            import torch
            from PIL import Image

            work_size = 512
            strength = self.compute_adaptive_strength(target_pose)
            init_rgb = cv2.cvtColor(aligned_swapped_bgr, cv2.COLOR_BGR2RGB)
            init_pil = Image.fromarray(init_rgb).resize((work_size, work_size), Image.LANCZOS)
            control_pil = _draw_instantid_kps(work_size, aligned_kps_512)

            ip_scale = float(np.clip(0.65 * identity_weight, 0.35, 0.90))
            pipe.set_ip_adapter_scale(ip_scale)

            steps = 8 if getattr(self, "_is_lightning", False) else 20
            guidance = 1.5 if getattr(self, "_is_lightning", False) else 4.5

            subject_token = "ohwx woman, " if getattr(self, "_has_sdxl_lora", False) else ""
            prompt = (
                f"photorealistic close-up portrait of {subject_token}natural skin pores, accurate facial anatomy, "
                "sharp eyes, consistent lighting, raw photography, 8k"
            )
            negative_prompt = (
                "blurry, deformed, distorted eyes, plastic skin, cartoon, painting, extra features, artifacts"
            )

            face_emb = np.asarray(identity_embedding, dtype=np.float32)
            gen_device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=gen_device).manual_seed(42)

            result_pil = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=init_pil,
                control_image=control_pil,
                image_embeds=face_emb,
                strength=strength,
                controlnet_conditioning_scale=0.75,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            ).images[0]

            out_rgb = np.array(result_pil.resize((512, 512), Image.LANCZOS))
            out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            return out_bgr
        except Exception as e:
            print(f"[!] Warning: InstantID extreme-angle refinement failed, using base swap: {e}")
            return aligned_swapped_bgr
