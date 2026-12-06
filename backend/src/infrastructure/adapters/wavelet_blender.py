"""Wavelet Frequency Blending and CIELAB Color Matcher Adapter."""
from typing import Tuple
import numpy as np

from src.application.ports.image_blender import IImageBlender


def _gaussian_blur_2d(channel: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Applies Gaussian smoothing on a 2D float array using SciPy or NumPy separable 1D kernels."""
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(channel, sigma=sigma)
    except ImportError:
        # 1D separable binomial kernel approximation
        kernel_radius = int(max(1, sigma * 2))
        x = np.arange(-kernel_radius, kernel_radius + 1)
        kernel_1d = np.exp(-0.5 * (x / sigma) ** 2)
        kernel_1d /= kernel_1d.sum()

        # Apply along rows then columns
        blurred = np.apply_along_axis(lambda m: np.convolve(m, kernel_1d, mode="same"), axis=1, arr=channel)
        blurred = np.apply_along_axis(lambda m: np.convolve(m, kernel_1d, mode="same"), axis=0, arr=blurred)
        return blurred


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Converts RGB uint8 to CIE-LAB float32 representation."""
    try:
        import cv2
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    except ImportError:
        # Pure numpy simplified linear color space transformation
        # R, G, B in [0, 1]
        r = rgb[:, :, 0].astype(np.float32) / 255.0
        g = rgb[:, :, 1].astype(np.float32) / 255.0
        b = rgb[:, :, 2].astype(np.float32) / 255.0

        # Approximate L, A, B channels
        l_chan = 0.299 * r + 0.587 * g + 0.114 * b
        a_chan = (r - g) * 0.5 + 0.5
        b_chan = (0.5 * (r + g) - b) * 0.5 + 0.5
        return np.stack([l_chan * 100.0, (a_chan - 0.5) * 200.0, (b_chan - 0.5) * 200.0], axis=-1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Converts CIE-LAB float32 back to RGB uint8."""
    try:
        import cv2
        lab_uint8 = np.clip(lab, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab_uint8, cv2.COLOR_LAB2RGB)
    except ImportError:
        l_chan = lab[:, :, 0] / 100.0
        a_chan = lab[:, :, 1] / 200.0
        b_chan = lab[:, :, 2] / 200.0

        r = l_chan + a_chan
        g = l_chan - a_chan * 0.5
        b = l_chan - b_chan

        rgb = np.stack([r, g, b], axis=-1) * 255.0
        return np.clip(rgb, 0, 255).astype(np.uint8)


class WaveletBlenderAdapter(IImageBlender):
    """
    Implements multi-frequency Wavelet / Fourier decomposition and CIELAB color transfer.
    Preserves micro-details (skin pores, film grain, wrinkles) and matches tonal distributions.
    """

    def match_color_cielab(
        self,
        source_rgb: np.ndarray,
        target_rgb: np.ndarray,
        mask: np.ndarray = None,
        is_bgr: bool = False,
    ) -> np.ndarray:
        """Transfers the mean and standard deviation color distribution from target to source.
        When a mask is provided, statistics are computed exclusively on facial pixels (mask > 0.3)
        so background/hair/neon lighting does not bias skin tone matching.
        """
        if source_rgb is None or target_rgb is None:
            return source_rgb

        if is_bgr:
            import cv2
            src_lab = cv2.cvtColor(source_rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
            tgt_lab = cv2.cvtColor(target_rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
        else:
            src_lab = _rgb_to_lab(source_rgb)
            tgt_lab = _rgb_to_lab(target_rgb)

        valid_pixels = None
        if mask is not None:
            mask_2d = mask[:, :, 0] if mask.ndim == 3 else mask
            valid_pixels = mask_2d > 0.3
            if int(np.sum(valid_pixels)) < 64:
                valid_pixels = None

        matched_lab = np.zeros_like(src_lab)

        for c in range(3):
            if valid_pixels is not None:
                src_vals = src_lab[:, :, c][valid_pixels]
                tgt_vals = tgt_lab[:, :, c][valid_pixels]
            else:
                src_vals = src_lab[:, :, c]
                tgt_vals = tgt_lab[:, :, c]

            src_mean, src_std = float(np.mean(src_vals)), float(np.std(src_vals))
            tgt_mean, tgt_std = float(np.mean(tgt_vals)), float(np.std(tgt_vals))

            src_std = max(1e-4, src_std)
            # Clamp scale to avoid blowing out highlights/shadows on extreme side-lit profiles
            scale = float(np.clip(tgt_std / src_std, 0.5, 1.8))
            matched_lab[:, :, c] = (src_lab[:, :, c] - src_mean) * scale + tgt_mean

        if is_bgr:
            import cv2
            return cv2.cvtColor(np.clip(matched_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        return _lab_to_rgb(matched_lab)

    def decompose_frequencies(
        self, image: np.ndarray, sigma: float = 2.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decomposes an RGB image into:
        - Low Frequency: Smooth macro structure and lighting
        - High Frequency: Residual micro texture, grain, and sharp edges
        """
        img_float = image.astype(np.float32)
        low_freq = np.zeros_like(img_float)

        for c in range(3):
            low_freq[:, :, c] = _gaussian_blur_2d(img_float[:, :, c], sigma=sigma)

        high_freq = img_float - low_freq
        return np.clip(low_freq, 0, 255).astype(np.uint8), high_freq

    def blend_frequencies(
        self,
        synthesized_rgb: np.ndarray,
        original_target_rgb: np.ndarray,
        mask: np.ndarray,
        high_pass_gain: float = 1.0,
        is_bgr: bool = False,
    ) -> np.ndarray:
        """
        Blends low frequencies of synthesized face with high frequencies of original target.
        Applies high-pass gain slider for adjustable texture sharpness.
        """
        # Ensure mask is broadcastable [H, W, 1]
        if len(mask.shape) == 2:
            mask_3d = np.expand_dims(mask.astype(np.float32), axis=-1)
        else:
            mask_3d = mask.astype(np.float32)

        # 1. Color match the synthesized face to target tone (computed strictly inside face mask)
        color_matched_synth = self.match_color_cielab(
            synthesized_rgb, original_target_rgb, mask=mask, is_bgr=is_bgr
        )

        # 2. Decompose both images
        low_synth, high_synth = self.decompose_frequencies(color_matched_synth, sigma=2.5)
        low_orig, high_orig = self.decompose_frequencies(original_target_rgb, sigma=2.5)

        # 3. Blend Low Frequencies (Smooth transition of identity)
        blended_low = (1.0 - mask_3d) * low_orig.astype(np.float32) + mask_3d * low_synth.astype(np.float32)

        # 4. Blend High Frequencies (Combine synthesized details with original skin grain / pores)
        if high_pass_gain <= 1.0:
            # Blend between pure synthesized detail (0.0) and original texture (1.0)
            target_high_boosted = high_synth * (1.0 - high_pass_gain) + high_orig * high_pass_gain
        else:
            target_high_boosted = high_orig * high_pass_gain
        blended_high = (1.0 - mask_3d) * high_orig + mask_3d * target_high_boosted

        # 5. Composite back
        blended_float = blended_low + blended_high

        # 6. Sensor Grain Matching: measure fine high-ISO camera grain in original target
        #    and match it onto the synthesized face so phone/evening shots don't look airbrushed.
        try:
            mask_2d = mask_3d[:, :, 0]
            face_region = mask_2d > 0.35
            if int(np.sum(face_region)) >= 128:
                orig_f = original_target_rgb.astype(np.float32)
                orig_lum = 0.299 * orig_f[:, :, 0] + 0.587 * orig_f[:, :, 1] + 0.114 * orig_f[:, :, 2]
                out_lum = 0.299 * blended_float[:, :, 0] + 0.587 * blended_float[:, :, 1] + 0.114 * blended_float[:, :, 2]

                orig_grain = orig_lum - _gaussian_blur_2d(orig_lum, sigma=1.0)
                out_grain = out_lum - _gaussian_blur_2d(out_lum, sigma=1.0)

                sigma_orig = float(np.std(orig_grain[face_region]))
                sigma_out = float(np.std(out_grain[face_region]))

                if sigma_orig > sigma_out * 1.08:
                    delta_sigma = float(np.sqrt(max(0.0, sigma_orig ** 2 - sigma_out ** 2)))
                    delta_sigma = float(np.clip(delta_sigma * 0.75, 0.0, 9.0))
                    if delta_sigma > 0.35:
                        rng = np.random.default_rng(seed=42)
                        h_g, w_g = orig_lum.shape
                        # Mostly luminance grain + slight chroma grain (authentic CMOS sensor look)
                        luma_noise = rng.normal(0.0, delta_sigma, (h_g, w_g, 1)).astype(np.float32)
                        chroma_noise = rng.normal(0.0, delta_sigma * 0.25, (h_g, w_g, 3)).astype(np.float32)
                        blended_float = blended_float + (luma_noise + chroma_noise) * mask_3d
        except Exception:
            pass

        final_composite = np.clip(blended_float, 0, 255).astype(np.uint8)
        return final_composite
