"""XSeg v3 Dedicated Face Occluder Adapter (protects hair strands, hands, glasses, objects)."""
from pathlib import Path
from typing import Optional
import numpy as np


class XSegOccluderAdapter:
    """
    Runs FaceFusion's XSeg v3 ONNX occluder on a face crop (e.g. 512x512 aligned target)
    and returns a float32 mask in [0, 1] where 1.0 = unoccluded face skin/features and
    0.0 = occluded region (hair strands crossing face, hands, glasses, microphones, etc.).
    """

    def __init__(self, model_cache_dir: Optional[str] = "D:/EXON2/models"):
        self.model_cache_dir = Path(model_cache_dir) if model_cache_dir else None
        self._session = None
        self._input_name = None

    def _find_model_path(self) -> Optional[Path]:
        if not self.model_cache_dir:
            return None
        occ_dir = self.model_cache_dir / "occluder"
        for fname in ("xseg_3.onnx", "xseg_2.onnx", "xseg_1.onnx"):
            candidate = occ_dir / fname
            if candidate.exists() and candidate.stat().st_size > 1_000_000:
                return candidate
        return None

    def _get_session(self):
        if self._session is None:
            model_path = self._find_model_path()
            if model_path is not None:
                try:
                    try:
                        import torch  # Ensure CUDA/cuDNN DLLs are preloaded on Windows
                    except ImportError:
                        pass
                    import onnxruntime as ort

                    sess = ort.InferenceSession(
                        str(model_path),
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    self._input_name = sess.get_inputs()[0].name
                    self._session = sess
                except Exception as e:
                    print(f"[!] Warning: Could not load XSeg Occluder ONNX: {e}")
        return self._session

    def predict_occlusion_mask(self, aligned_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Returns an HxW float32 mask in [0, 1] (1=face, 0=occluded by hair/hand/object),
        or None if XSeg model is not available.
        """
        if aligned_bgr is None or aligned_bgr.size == 0:
            return None

        session = self._get_session()
        if session is None:
            return None

        try:
            import cv2

            h, w = aligned_bgr.shape[:2]
            inp_img = cv2.resize(aligned_bgr, (256, 256), interpolation=cv2.INTER_AREA)
            inp_tensor = np.expand_dims(inp_img.astype(np.float32) / 255.0, axis=0)

            out = session.run(None, {self._input_name: inp_tensor})[0]
            raw_mask = np.squeeze(out).clip(0.0, 1.0).astype(np.float32)
            resized = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            # Standard FaceFusion sharpening of XSeg mask edges
            blurred = cv2.GaussianBlur(resized.clip(0.0, 1.0), (0, 0), 3.0)
            sharp_mask = (np.clip(blurred, 0.5, 1.0) - 0.5) * 2.0
            return np.clip(sharp_mask, 0.0, 1.0).astype(np.float32)
        except Exception as e:
            print(f"[!] XSeg occlusion prediction failed: {e}")
            return None
