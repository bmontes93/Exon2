"""Use Case: Execute Dual-Mode High-Fidelity Face Synthesis."""
import time
from typing import Callable, Optional
import numpy as np

from src.domain.entities import RenderJob, RenderParams, IdentityProfile
from src.domain.enums import AngleQuadrant, RenderMode, JobStatus
from src.domain.exceptions import FaceNotFoundException, DomainValidationError
from src.application.ports.face_detector import IFaceDetector
from src.application.ports.identity_extractor import IIdentityExtractor
from src.application.ports.neural_renderer import INeuralRenderer
from src.application.ports.face_parser import IFaceParser
from src.application.ports.image_blender import IImageBlender
from src.application.ports.face_enhancer import IFaceEnhancer
from src.infrastructure.memory.vram_orchestrator import VRAMOrchestrator
from src.infrastructure.storage.local_storage_adapter import LocalStorageAdapter
from src.infrastructure.storage.sqlite_metadata_repo import SQLiteMetadataRepo


class ExecuteFaceSynthesisUseCase:
    """
    Orchestrates the end-to-end neural face synthesis pipeline:
    1. Target 3D Pose and Landmark Detection
    2. Multi-Angle Identity Vector Matching
    3. Neural Generative Face Synthesis (VRAM guarded)
    4. Occlusion Masking & Segmentation
    5. Wavelet Frequency Texture Transfer (Anti-Plastic Skin)
    6. Facial Restoration (CodeFormer / GPEN)
    7. Full Image Re-compositing and Persistence
    """

    def __init__(
        self,
        storage_adapter: LocalStorageAdapter,
        metadata_repo: SQLiteMetadataRepo,
        face_detector: IFaceDetector,
        identity_extractor: IIdentityExtractor,
        neural_renderer: INeuralRenderer,
        face_parser: IFaceParser,
        image_blender: IImageBlender,
        face_enhancer: IFaceEnhancer,
        vram_orchestrator: VRAMOrchestrator,
        extreme_angle_refiner=None,
    ):
        self.storage_adapter = storage_adapter
        self.metadata_repo = metadata_repo
        self.face_detector = face_detector
        self.identity_extractor = identity_extractor
        self.neural_renderer = neural_renderer
        self.face_parser = face_parser
        self.image_blender = image_blender
        self.face_enhancer = face_enhancer
        self.vram = vram_orchestrator
        self.extreme_angle_refiner = extreme_angle_refiner

    async def execute(
        self,
        job_id: str,
        subject_id: str,
        target_image_np: np.ndarray,
        mode: RenderMode = RenderMode.EXPRESS,
        params: Optional[RenderParams] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> RenderJob:
        """Executes the dual synthesis pipeline asynchronously."""
        if params is None:
            params = RenderParams()

        # 1. Fetch Subject Identity Profile
        profile = self.metadata_repo.get_subject_profile(subject_id)
        if not profile:
            raise DomainValidationError(f"Subject '{subject_id}' not found in catalog")

        # 2. Initialize RenderJob record
        job = RenderJob(
            job_id=job_id,
            subject_id=subject_id,
            target_image_path=f"target_{job_id}.png",
            mode=mode,
            params=params,
        )
        self.metadata_repo.save_render_job(job)

        def _report_progress(step: str, progress: float):
            job.update_progress(step, progress)
            self.metadata_repo.update_render_job(job)
            if progress_callback:
                progress_callback(step, progress)

        try:
            # 3. Step 1: 3D Face Detection and Pose Estimation
            _report_progress("3D_DETECTION", 0.15)
            async with self.vram.acquire_slot("3D_DETECTION", estimated_mb=1200):
                target_crop = self.face_detector.detect_primary_face(target_image_np)

            x1, y1, x2, y2 = target_crop.bbox
            target_roi = target_image_np[y1:y2, x1:x2].copy()
            target_pose = target_crop.pose

            # 4. Step 2: Continuous 3D Multi-Angle Identity Vector Matching
            _report_progress("IDENTITY_MATCHING", 0.30)
            if params.source_quadrant is not None:
                identity_emb = profile.get_closest_embedding(params.source_quadrant)
            else:
                identity_emb = profile.get_interpolated_embedding(target_pose)

            # 5. Step 3: Neural Generative Synthesis (InSwapper / HyperSwap Full Canvas)
            _report_progress("DIFFUSION_SYNTHESIS", 0.50)
            async with self.vram.acquire_slot("DIFFUSION_SYNTHESIS", estimated_mb=5800):
                try:
                    swapped_full = self.neural_renderer.render_face_swap(
                        target_crop=target_roi,
                        identity_embedding=identity_emb,
                        target_pose=target_pose,
                        identity_weight=params.identity_weight,
                        full_image=target_image_np,
                        landmarks=target_crop.landmarks,
                        bbox=target_crop.bbox,
                        target_embedding=target_crop.embedding,
                    )
                except TypeError:
                    swapped_full = self.neural_renderer.render_face_swap(
                        target_crop=target_roi,
                        identity_embedding=identity_emb,
                        target_pose=target_pose,
                        identity_weight=params.identity_weight,
                        full_image=target_image_np,
                        landmarks=target_crop.landmarks,
                        bbox=target_crop.bbox,
                    )

            # 6. Step 4: Canonical 5-Point Umeyama Alignment & GPEN-512 Super-Resolution
            _report_progress("FACE_RESTORATION", 0.72)
            async with self.vram.acquire_slot("FACE_RESTORATION", estimated_mb=2100):
                import cv2
                import math
                from insightface.utils import face_align

                kps_arr = np.array(target_crop.landmarks, dtype=np.float32)
                aligned_swapped, M = face_align.norm_crop2(swapped_full, kps_arr, 512)
                aligned_target, _ = face_align.norm_crop2(target_image_np, kps_arr, 512)

                # Automatic Extreme-Angle Router: when |yaw| > 45 deg or |pitch| > 25 deg,
                # refine 3D profile geometry with InstantID + SDXL-Lightning before GPEN.
                if (
                    self.extreme_angle_refiner is not None
                    and self.extreme_angle_refiner.should_refine(target_pose)
                ):
                    _report_progress("EXTREME_ANGLE_3D_REFINEMENT", 0.65)
                    kps_homo = np.hstack([kps_arr, np.ones((kps_arr.shape[0], 1), dtype=np.float32)])
                    aligned_kps_512 = (M @ kps_homo.T).T
                    aligned_swapped = self.extreme_angle_refiner.refine_aligned_face(
                        aligned_swapped_bgr=aligned_swapped,
                        aligned_kps_512=aligned_kps_512,
                        identity_embedding=identity_emb,
                        target_pose=target_pose,
                        identity_weight=params.identity_weight,
                    )

                enhanced_aligned = self.face_enhancer.enhance_face(
                    aligned_swapped, fidelity=params.codeformer_fidelity
                )

            # 7. Step 5: BiSeNet Semantic Masking, Wavelet Color/Texture Transfer & Inverse Warp
            _report_progress("OCCLUSION_MASKING", 0.88)
            async with self.vram.acquire_slot("OCCLUSION_MASKING", estimated_mb=1000):
                h_img, w_img = target_image_np.shape[:2]
                IM = cv2.invertAffineTransform(M)

                # 7a. Build angle-aware anatomical mask in canonical 512x512 space
                if target_crop.landmark_2d_106 is not None:
                    lmk_homo = np.hstack([
                        np.array(target_crop.landmark_2d_106, dtype=np.float32),
                        np.ones((106, 1), dtype=np.float32),
                    ])
                    lmk_512 = (M @ lmk_homo.T).T

                    jaw_512 = lmk_512[0:33]
                    brow_l_512 = lmk_512[43:52]
                    brow_r_512 = lmk_512[97:106]
                    all_brows_512 = np.vstack([brow_l_512, brow_r_512])

                    # Proportional forehead offset (adapts to pitch & shrinks smoothly in profiles)
                    face_h_512 = float(np.max(jaw_512[:, 1]) - np.min(all_brows_512[:, 1]))
                    yaw_factor = max(0.35, math.cos(math.radians(abs(target_pose.yaw))))
                    forehead_offset = float(np.clip(face_h_512 * 0.24 * yaw_factor, 22.0, 68.0))

                    forehead_512 = all_brows_512.copy()
                    forehead_512[:, 1] -= forehead_offset

                    face_pts_512 = np.vstack([jaw_512, all_brows_512, forehead_512])
                    hull_512 = cv2.convexHull(face_pts_512.astype(np.int32))

                    anatomical_mask = np.zeros((512, 512), dtype=np.float32)
                    cv2.fillConvexPoly(anatomical_mask, hull_512, 1.0)
                    anatomical_mask = cv2.erode(anatomical_mask, np.ones((7, 7), np.uint8))
                    anatomical_mask = cv2.GaussianBlur(anatomical_mask, (27, 27), 9)
                else:
                    anatomical_mask = np.zeros((512, 512), dtype=np.float32)
                    cv2.ellipse(anatomical_mask, (256, 290), (130, 170), 0, 0, 360, 1.0, -1)
                    anatomical_mask = cv2.GaussianBlur(anatomical_mask, (41, 41), 15)

                # 7b. Combine with BiSeNet semantic face parsing on original aligned target
                #     This accurately clips profiles against background & excludes hair/glasses/hat.
                mask_512 = anatomical_mask
                if params.occlusion_masking and self.face_parser is not None:
                    parsed_mask = self.face_parser.generate_face_mask(aligned_target, feather_radius=7)
                    if parsed_mask.shape == (512, 512) and float(np.max(parsed_mask)) > 0.2:
                        # Intersect semantic face silhouette with anatomical bounds
                        mask_512 = np.clip(anatomical_mask * parsed_mask, 0.0, 1.0)
                        mask_512 = self.face_parser.exclude_occlusions(mask_512, aligned_target)
                        mask_512 = cv2.GaussianBlur(mask_512, (21, 21), 7)

                # 7c. Wavelet frequency texture transfer + Masked CIELAB color matching
                if self.image_blender is not None:
                    try:
                        # In STUDIO_PRO or EXPRESS, color-match strictly inside mask and preserve micro-texture
                        high_pass = float(np.clip(params.wavelet_high_pass * 0.35, 0.0, 1.0))
                        blended_aligned = self.image_blender.blend_frequencies(
                            synthesized_rgb=enhanced_aligned,
                            original_target_rgb=aligned_target,
                            mask=mask_512,
                            high_pass_gain=high_pass,
                            is_bgr=True,
                        )
                    except TypeError:
                        blended_aligned = self.image_blender.blend_frequencies(
                            synthesized_rgb=enhanced_aligned,
                            original_target_rgb=aligned_target,
                            mask=mask_512,
                            high_pass_gain=params.wavelet_high_pass,
                        )
                else:
                    blended_aligned = enhanced_aligned

                # 7d. Inverse affine warp & composite directly onto ORIGINAL target_image_np
                #     (eliminates InSwapper square-box border bleed and preserves occlusions/profile edges)
                restored_full = cv2.warpAffine(
                    blended_aligned, IM, (w_img, h_img), borderMode=cv2.BORDER_REPLICATE
                )
                warp_mask = cv2.warpAffine(mask_512, IM, (w_img, h_img))
                warp_mask = np.clip(warp_mask, 0.0, 1.0)
                warp_mask_3c = np.dstack([warp_mask] * 3)

                final_composite = (
                    restored_full.astype(np.float32) * warp_mask_3c
                    + target_image_np.astype(np.float32) * (1.0 - warp_mask_3c)
                ).astype(np.uint8)

            # 8. Step 6: High-Fidelity Inner Teeth Preservation (Only if mouth is open)
            if target_crop.landmark_2d_106 is not None:
                import cv2
                lmk = np.array(target_crop.landmark_2d_106, dtype=np.float32)
                mouth_height = np.linalg.norm(lmk[62] - lmk[60])
                if mouth_height > 2.5:
                    inner_indices = [65, 66, 62, 70, 61, 57, 60, 54]
                    inner_pts = np.array([lmk[i] for i in inner_indices], dtype=np.int32)
                    teeth_mask = np.zeros((h_img, w_img), dtype=np.float32)
                    cv2.fillPoly(teeth_mask, [inner_pts], 1.0)
                    teeth_mask = cv2.erode(teeth_mask, np.ones((3, 3), np.uint8))
                    teeth_mask = cv2.GaussianBlur(teeth_mask, (7, 7), 2)
                    teeth_mask_3c = np.dstack([teeth_mask] * 3)

                    final_composite = (
                        target_image_np.astype(np.float32) * teeth_mask_3c
                        + final_composite.astype(np.float32) * (1.0 - teeth_mask_3c)
                    ).astype(np.uint8)


            # 10. Step 8: Persist final output
            output_filename = f"render_{job_id}.png"
            try:
                import cv2
                success, encoded_img = cv2.imencode(".png", final_composite)
                if success:
                    png_bytes = encoded_img.tobytes()
                else:
                    raise ValueError()
            except Exception:
                from PIL import Image
                import io
                buf = io.BytesIO()
                Image.fromarray(final_composite).save(buf, format="PNG")
                png_bytes = buf.getvalue()

            output_path = self.storage_adapter.save_output_image(output_filename, png_bytes)

            job.complete(output_path=str(output_path))
            self.metadata_repo.update_render_job(job)
            if progress_callback:
                progress_callback("COMPLETED", 1.0)
            return job

        except Exception as e:
            job.fail(str(e))
            self.metadata_repo.update_render_job(job)
            raise e
