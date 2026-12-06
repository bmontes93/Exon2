"""Face Enhancer & Super-Resolution Adapter using GPEN / CodeFormer ONNX."""
from typing import Optional
from pathlib import Path
import numpy as np

from src.application.ports.face_enhancer import IFaceEnhancer
from src.domain.exceptions import DomainValidationError


class CodeFormerEnhancerAdapter(IFaceEnhancer):
    """
    Implements face super-resolution & restoration using GPEN / CodeFormer ONNX.
    """

    def __init__(self, model_cache_dir: Optional[str] = "D:/EXON2/models"):
        self.model_cache_dir = Path(model_cache_dir) if model_cache_dir else None
        self._gpen_1024_session = None
        self._gpen_512_session = None

    def _load_onnx(self, path: Path):
        if not (path.exists() and path.stat().st_size > 10_000_000):
            return None
        try:
            try:
                import torch  # Ensure CUDA/cuDNN DLLs are loaded for ONNX Runtime GPU
            except ImportError:
                pass
            import onnxruntime as ort
            return ort.InferenceSession(
                str(path),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        except Exception:
            return None

    def _get_gpen_session(self, prefer_512: bool = False):
        if not self.model_cache_dir:
            return None, 512

        if prefer_512:
            if self._gpen_512_session is None:
                self._gpen_512_session = self._load_onnx(
                    self.model_cache_dir / "codeformer" / "GPEN-BFR-512.onnx"
                )
            if self._gpen_512_session is not None:
                return self._gpen_512_session, 512

        if self._gpen_1024_session is None:
            self._gpen_1024_session = self._load_onnx(
                self.model_cache_dir / "codeformer" / "gpen_bfr_1024.onnx"
            )
        if self._gpen_1024_session is not None:
            return self._gpen_1024_session, 1024

        if self._gpen_512_session is None:
            self._gpen_512_session = self._load_onnx(
                self.model_cache_dir / "codeformer" / "GPEN-BFR-512.onnx"
            )
        if self._gpen_512_session is not None:
            return self._gpen_512_session, 512
        return None, 512

    def enhance_face(
        self,
        face_crop: np.ndarray,
        fidelity: float = 0.75,
        fidelity_weight: Optional[float] = None,
        source_face_px: Optional[int] = None,
    ) -> np.ndarray:
        """Restores and sharpens facial features with size-adaptive neural super-resolution.

        For small faces in wide/full-body shots (source_face_px < 240), uses GPEN-512 with
        reduced weight so it does not over-smooth skin or hallucinate mismatched eye irises.
        """
        eff_fidelity = fidelity_weight if fidelity_weight is not None else fidelity
        if not (0.0 <= eff_fidelity <= 1.0):
            raise DomainValidationError(
                f"Fidelity weight must be between 0.0 and 1.0, got {eff_fidelity}"
            )

        if face_crop is None or face_crop.size == 0:
            return face_crop

        is_small_face = source_face_px is not None and source_face_px < 240
        session, gsize = self._get_gpen_session(prefer_512=is_small_face)
        if session is not None:
            try:
                import cv2
                orig_h, orig_w = face_crop.shape[:2]
                resized = cv2.resize(face_crop, (gsize, gsize), interpolation=cv2.INTER_LANCZOS4)

                # Convert BGR (OpenCV) -> RGB and normalize to [-1, 1] for GPEN
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                blob = (rgb.astype(np.float32) / 127.5) - 1.0
                blob = np.transpose(blob, (2, 0, 1))
                blob = np.expand_dims(blob, axis=0)

                inputs = {session.get_inputs()[0].name: blob}
                out = session.run(None, inputs)[0]

                # Out format: [1, 3, gsize, gsize] RGB float in [-1, 1] -> convert back to BGR
                out_img = np.squeeze(out, axis=0)
                out_img = np.transpose(out_img, (1, 2, 0))
                out_rgb = np.clip((out_img + 1.0) * 127.5, 0, 255).astype(np.uint8)
                out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

                enhanced = cv2.resize(out_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

                # Higher fidelity preserves more original detail; lower fidelity applies stronger GPEN restoration
                gpen_weight = float(np.clip(0.90 - 0.55 * eff_fidelity, 0.25, 0.95))
                if is_small_face:
                    # Gently attenuate GPEN on small wide-shot faces to preserve eye color & natural texture
                    size_scale = float(np.clip(source_face_px / 240.0, 0.35, 1.0))
                    gpen_weight *= size_scale

                result = cv2.addWeighted(
                    enhanced, gpen_weight,
                    face_crop, (1.0 - gpen_weight),
                    0,
                )
                return result
            except Exception as e:
                print(f"[!] GPEN enhancement error: {e}")

        # Fallback unsharp mask
        crop_float = face_crop.astype(np.float32)
        h, w = face_crop.shape[:2]
        center_h, center_w = h // 2, w // 2
        
        sharpness_boost = 1.0 + (1.0 - eff_fidelity) * 0.3
        enhanced = crop_float * sharpness_boost
        enhanced[center_h-10:center_h+10, center_w-10:center_w+10] *= 1.05
        return np.clip(enhanced, 0, 255).astype(np.uint8)
