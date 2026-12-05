"""LivePortrait Expression Restorer Adapter (copies exact mouth & eye gestures onto swapped face)."""
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

# Official FaceFusion LivePortrait expression bounds (21 3D motion keypoints)
_EXPRESSION_MIN = np.array(
    [
        [
            [-2.88067125e-02, -8.12731311e-02, -1.70541159e-03],
            [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
            [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04],
            [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
            [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04],
            [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
            [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06],
            [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
            [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05],
            [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
            [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02],
            [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
            [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05],
            [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
            [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05],
            [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
            [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04],
            [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
            [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04],
            [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
            [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02],
        ]
    ],
    dtype=np.float32,
)

_EXPRESSION_MAX = np.array(
    [
        [
            [4.46682945e-02, 7.08772913e-02, 4.08344204e-04],
            [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
            [3.02363783e-02, 4.45043296e-02, 1.28298725e-05],
            [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
            [4.45670523e-02, 3.97259220e-02, 7.10966764e-04],
            [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
            [1.61131397e-02, 2.92906128e-02, 3.44733417e-06],
            [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
            [2.85718683e-03, 8.32320191e-03, 2.39314613e-04],
            [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
            [4.90833223e-02, 3.43903080e-02, 3.22353356e-02],
            [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
            [8.75749043e-04, 6.82212645e-03, 2.76097053e-05],
            [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
            [2.01714113e-02, 4.90544215e-02, 2.34028921e-05],
            [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
            [2.22457591e-02, 1.21796541e-02, 1.56396593e-04],
            [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
            [1.83460284e-02, 1.61141958e-02, 2.87440169e-04],
            [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
            [2.17450950e-02, 8.66811201e-02, 3.34241726e-02],
        ]
    ],
    dtype=np.float32,
)

# FaceFusion arcface_128 template (scaled to 512x512)
_ARCFACE_128_512 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
) * 512.0


def _euler_to_rotation_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Computes XYZ Euler rotation matrix in degrees (matches scipy Rotation.from_euler('xyz'))."""
    rx, ry, rz = np.radians([float(pitch_deg), float(yaw_deg), float(roll_deg)])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


class LivePortraitExpressionRestorer:
    """
    Transfers exact mouth (pout, lip bite, smile, parted lips) and eye expressions from
    the original target photo onto the swapped face while preserving the source identity.
    """

    def __init__(self, model_cache_dir: Optional[str] = "D:/EXON2/models"):
        self.model_cache_dir = Path(model_cache_dir) if model_cache_dir else None
        self._feat_sess = None
        self._motion_sess = None
        self._gen_sess = None
        self._load_attempted = False

    def _models_available(self) -> bool:
        if not self.model_cache_dir:
            return False
        lp_dir = self.model_cache_dir / "live_portrait"
        return all(
            (lp_dir / f).exists() and (lp_dir / f).stat().st_size > 1_000_000
            for f in (
                "live_portrait_feature_extractor.onnx",
                "live_portrait_motion_extractor.onnx",
                "live_portrait_generator.onnx",
            )
        )

    def _ensure_sessions(self) -> bool:
        if self._gen_sess is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True

        if not self._models_available():
            return False

        try:
            try:
                import torch  # Ensure CUDA/cuDNN DLLs are preloaded on Windows
            except ImportError:
                pass
            import onnxruntime as ort

            lp_dir = self.model_cache_dir / "live_portrait"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._feat_sess = ort.InferenceSession(
                str(lp_dir / "live_portrait_feature_extractor.onnx"), providers=providers
            )
            self._motion_sess = ort.InferenceSession(
                str(lp_dir / "live_portrait_motion_extractor.onnx"), providers=providers
            )
            self._gen_sess = ort.InferenceSession(
                str(lp_dir / "live_portrait_generator.onnx"), providers=providers
            )
            return True
        except Exception as e:
            print(f"[!] Warning: Could not load LivePortrait ONNX sessions: {e}")
            return False

    def _prepare_256_tensor(self, crop_512_bgr: np.ndarray) -> np.ndarray:
        import cv2

        resized = cv2.resize(crop_512_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        return np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0).astype(np.float32)

    def restore_expression(
        self,
        target_aligned_512: np.ndarray,
        swapped_aligned_512: np.ndarray,
        factor: float = 0.80,
        areas: Tuple[str, ...] = ("upper-face", "lower-face"),
    ) -> np.ndarray:
        """
        Transfers facial expression (mouth + eyes) from `target_aligned_512` onto
        `swapped_aligned_512`. `factor` in [0.0, 1.0] controls expression strength.
        """
        if factor <= 0.01 or target_aligned_512 is None or swapped_aligned_512 is None:
            return swapped_aligned_512

        if not self._ensure_sessions():
            return swapped_aligned_512

        try:
            import cv2

            eff_factor = float(np.interp(float(np.clip(factor, 0.0, 1.0)), [0.0, 1.0], [0.0, 1.15]))
            target_t = self._prepare_256_tensor(target_aligned_512)
            swapped_t = self._prepare_256_tensor(swapped_aligned_512)

            feature_volume = self._feat_sess.run(None, {"input": swapped_t})[0]
            target_expr = self._motion_sess.run(None, {"input": target_t})[5].copy()
            pitch, yaw, roll, scale, translation, swapped_expr, motion_points = self._motion_sess.run(
                None, {"input": swapped_t}
            )

            # Restrict which facial regions copy expression from target
            if "upper-face" not in areas:
                target_expr[:, [1, 2, 6, 10, 11, 12, 13, 15, 16]] = swapped_expr[
                    :, [1, 2, 6, 10, 11, 12, 13, 15, 16]
                ]
            if "lower-face" not in areas:
                target_expr[:, [3, 7, 14, 17, 18, 19, 20]] = swapped_expr[
                    :, [3, 7, 14, 17, 18, 19, 20]
                ]
            # Anchor identity-defining keypoints
            target_expr[:, [0, 4, 5, 8, 9]] = swapped_expr[:, [0, 4, 5, 8, 9]]

            blended_expr = target_expr * eff_factor + swapped_expr * (1.0 - eff_factor)
            blended_expr = np.clip(blended_expr, _EXPRESSION_MIN, _EXPRESSION_MAX)

            rot = _euler_to_rotation_matrix(
                float(np.squeeze(pitch)), float(np.squeeze(yaw)), float(np.squeeze(roll))
            )
            target_mp = scale * (motion_points @ rot.T + blended_expr) + translation
            swapped_mp = scale * (motion_points @ rot.T + swapped_expr) + translation

            out = self._gen_sess.run(
                None,
                {
                    "feature_volume": feature_volume,
                    "source": target_mp.astype(np.float32),
                    "target": swapped_mp.astype(np.float32),
                },
            )[0][0]

            out_rgb = np.clip(np.transpose(out, (1, 2, 0)), 0.0, 1.0) * 255.0
            out_bgr = out_rgb.astype(np.uint8)[:, :, ::-1]
            if out_bgr.shape[:2] != swapped_aligned_512.shape[:2]:
                out_bgr = cv2.resize(
                    out_bgr,
                    (swapped_aligned_512.shape[1], swapped_aligned_512.shape[0]),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            return out_bgr
        except Exception as e:
            print(f"[!] LivePortrait expression restore failed: {e}")
            return swapped_aligned_512
