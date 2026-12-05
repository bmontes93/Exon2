"""BiSeNet Face Parsing and Occlusion Segmentation Adapter."""
from typing import Optional
import numpy as np

from src.application.ports.face_parser import IFaceParser


def _smooth_feather(mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """Applies a box/gaussian feathering on a 2D float mask."""
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(mask, sigma=float(radius))
    except ImportError:
        # Pure numpy 2D moving average feather
        if radius <= 0:
            return mask
        k_size = radius * 2 + 1
        pad_mask = np.pad(mask, radius, mode="edge")
        feathered = np.zeros_like(mask)
        # Fast integral image / sliding sum
        for y in range(mask.shape[0]):
            for x in range(mask.shape[1]):
                feathered[y, x] = np.mean(pad_mask[y:y+k_size, x:x+k_size])
        return feathered


class BiSeNetParserAdapter(IFaceParser):
    """
    Implements facial parsing using BiSeNet semantic segmentation (PyTorch .pth or ONNX).
    Separates facial skin, brows, eyes, nose, and lips from hair, eyewear, hats, hands, and background.
    """

    # CelebAMask-HQ 19-class indices:
    # 0:bg, 1:skin, 2:l_brow, 3:r_brow, 4:l_eye, 5:r_eye, 6:glasses,
    # 7:l_ear, 8:r_ear, 9:ear_r, 10:nose, 11:inner_mouth, 12:u_lip, 13:l_lip,
    # 14:neck, 15:neck_l, 16:cloth, 17:hair, 18:hat
    FACE_CLASSES = [1, 2, 3, 4, 5, 10, 11, 12, 13]
    OCCLUSION_CLASSES = [6, 17, 18]  # glasses, hair, hat

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self._session = None
        self._torch_model = None
        self._torch_device = None

    def _load_model_if_available(self) -> None:
        if not self.model_path:
            return
        from pathlib import Path
        p = Path(self.model_path)
        if not p.exists():
            return

        if p.suffix.lower() == ".pth":
            if self._torch_model is None:
                try:
                    import torch
                    from src.infrastructure.adapters.bisenet_model import BiSeNet

                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model = BiSeNet(n_classes=19)
                    state_dict = torch.load(str(p), map_location=device, weights_only=False)
                    model.load_state_dict(state_dict, strict=True)
                    model.to(device).eval()
                    self._torch_model = model
                    self._torch_device = device
                except Exception as e:
                    print(f"[!] Warning: Could not load PyTorch BiSeNet ({self.model_path}): {e}")
        else:
            if self._session is None:
                try:
                    import onnxruntime as ort
                    self._session = ort.InferenceSession(
                        str(p), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                    )
                except Exception as e:
                    print(f"[!] Warning: Could not load ONNX BiSeNet ({self.model_path}): {e}")

    def parse_classes(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Returns the HxW integer class map (0..18) if BiSeNet is loaded, else None."""
        self._load_model_if_available()
        h, w = image_bgr.shape[:2]

        if self._torch_model is not None:
            import cv2
            import torch

            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
            img_f = resized.astype(np.float32) / 255.0
            # Standard ImageNet normalization expected by face-parsing.PyTorch
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img_norm = (img_f - mean) / std
            tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1))).unsqueeze(0).to(self._torch_device)
            with torch.no_grad():
                out = self._torch_model(tensor)
                parsed = out.squeeze(0).argmax(0).cpu().numpy().astype(np.uint8)
            return cv2.resize(parsed, (w, h), interpolation=cv2.INTER_NEAREST)

        if self._session is not None:
            import cv2

            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
            tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
            tensor = np.expand_dims(tensor, axis=0)
            input_name = self._session.get_inputs()[0].name
            out = self._session.run(None, {input_name: tensor})[0]
            parsed = np.argmax(out[0], axis=0).astype(np.uint8)
            return cv2.resize(parsed, (w, h), interpolation=cv2.INTER_NEAREST)

        return None

    def generate_face_mask(self, image: np.ndarray, feather_radius: int = 5) -> np.ndarray:
        """Generates an anatomically shaped feathered face mask."""
        if image is None or image.size == 0:
            return np.zeros((1, 1), dtype=np.float32)

        h, w = image.shape[:2]
        parsed = self.parse_classes(image)

        if parsed is not None:
            raw_mask = np.isin(parsed, self.FACE_CLASSES).astype(np.float32)
            # Explicitly zero out glasses, hair, and hat classes
            occlusions = np.isin(parsed, self.OCCLUSION_CLASSES)
            raw_mask[occlusions] = 0.0
        else:
            # High-fidelity radial-elliptical fallback mask
            y, x = np.ogrid[:h, :w]
            cy, cx = h * 0.5, w * 0.5
            ry, rx = h * 0.42, w * 0.38
            dist = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            raw_mask = np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32)
            raw_mask = np.power(raw_mask, 0.7)

        feathered = _smooth_feather(raw_mask, radius=feather_radius)
        return np.clip(feathered, 0.0, 1.0).astype(np.float32)

    def exclude_occlusions(self, base_mask: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Identifies and subtracts occlusions (glasses, hair, hat, hands) from the face mask."""
        if base_mask is None or image is None:
            return base_mask

        parsed = self.parse_classes(image)
        if parsed is not None:
            occlusions = np.isin(parsed, self.OCCLUSION_CLASSES).astype(np.float32)
            if occlusions.shape != base_mask.shape:
                import cv2
                occlusions = cv2.resize(occlusions, (base_mask.shape[1], base_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            occlusions_soft = _smooth_feather(occlusions, radius=3)
            return np.clip(base_mask * (1.0 - occlusions_soft), 0.0, 1.0).astype(np.float32)

        # Fallback gradient heuristic when model is not loaded
        gray = (0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2])
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        occlusion_candidates = (np.abs(gray - mean_intensity) > 1.8 * std_intensity).astype(np.float32)
        cleaned_mask = base_mask * (1.0 - 0.7 * occlusion_candidates)
        return np.clip(cleaned_mask, 0.0, 1.0).astype(np.float32)
