"""Unit tests for the Diffusers / Neural Face Synthesis Renderer Adapter."""
import pytest
import numpy as np

from src.domain.entities import HeadPose3D
from src.domain.exceptions import DomainValidationError
from src.infrastructure.adapters.diffusers_renderer import DiffusersRendererAdapter
from src.infrastructure.adapters.instantid_refiner import InstantIDExtremeAngleRefiner


class TestDiffusersRendererAdapter:
    def test_render_face_swap_standard_output(self):
        renderer = DiffusersRendererAdapter()
        target_crop = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
        identity_emb = [0.1] * 512
        pose = HeadPose3D(yaw=10.0, pitch=5.0, roll=0.0)

        rendered = renderer.render_face_swap(
            target_crop=target_crop,
            identity_embedding=identity_emb,
            target_pose=pose,
            identity_weight=1.0,
        )

        assert isinstance(rendered, np.ndarray)
        assert rendered.shape == target_crop.shape
        assert rendered.dtype == np.uint8

    def test_render_face_swap_invalid_embedding_raises_error(self):
        renderer = DiffusersRendererAdapter()
        target_crop = np.zeros((64, 64, 3), dtype=np.uint8)
        invalid_emb = [0.1] * 128  # Must be 512-dim

        with pytest.raises(DomainValidationError):
            renderer.render_face_swap(
                target_crop=target_crop,
                identity_embedding=invalid_emb,
                target_pose=HeadPose3D(yaw=0.0, pitch=0.0, roll=0.0),
                identity_weight=1.0,
            )

    def test_identity_weight_effect_on_synthesis(self):
        renderer = DiffusersRendererAdapter()
        target_crop = np.ones((64, 64, 3), dtype=np.uint8) * 100
        identity_emb = [1.0] + [0.0] * 511
        pose = HeadPose3D(yaw=0.0, pitch=0.0, roll=0.0)

        out_w0 = renderer.render_face_swap(
            target_crop=target_crop,
            identity_embedding=identity_emb,
            target_pose=pose,
            identity_weight=0.0,
        )

        out_w1 = renderer.render_face_swap(
            target_crop=target_crop,
            identity_embedding=identity_emb,
            target_pose=pose,
            identity_weight=1.5,
        )

        # Output with weight 0 should be identical/closer to target crop than weight 1.5
        diff_0 = np.mean(np.abs(out_w0.astype(np.float32) - target_crop.astype(np.float32)))
        diff_1 = np.mean(np.abs(out_w1.astype(np.float32) - target_crop.astype(np.float32)))
        assert diff_0 <= diff_1


class TestInstantIDExtremeAngleRefiner:
    def test_automatic_extreme_angle_routing_and_strength(self, tmp_path):
        refiner = InstantIDExtremeAngleRefiner(model_cache_dir=str(tmp_path / "no_models"))
        assert refiner.should_refine(HeadPose3D(yaw=10.0, pitch=5.0, roll=0.0)) is False
        assert refiner.should_refine(HeadPose3D(yaw=50.0, pitch=-20.0, roll=0.0)) is False
        assert refiner.should_refine(HeadPose3D(yaw=70.0, pitch=0.0, roll=0.0)) is True
        assert refiner.should_refine(HeadPose3D(yaw=-72.0, pitch=0.0, roll=0.0)) is True
        assert refiner.should_refine(HeadPose3D(yaw=0.0, pitch=40.0, roll=0.0)) is True

        s_mild = refiner.compute_adaptive_strength(HeadPose3D(yaw=70.0, pitch=0.0, roll=0.0))
        s_extreme = refiner.compute_adaptive_strength(HeadPose3D(yaw=88.0, pitch=0.0, roll=0.0))
        assert 0.30 <= s_mild < s_extreme <= 0.48

        # Graceful pass-through when diffusion models are absent
        crop = np.zeros((512, 512, 3), dtype=np.uint8)
        out = refiner.refine_aligned_face(crop, np.zeros((5, 2)), [0.1] * 512, HeadPose3D(70.0, 0.0, 0.0))
        assert np.array_equal(out, crop)
