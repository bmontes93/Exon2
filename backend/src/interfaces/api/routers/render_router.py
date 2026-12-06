"""Face synthesis render execution and telemetry streaming router."""
import uuid
from typing import Optional
import numpy as np
from fastapi import APIRouter, File, Form, UploadFile, Request, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse

from src.domain.entities import RenderParams
from src.domain.enums import AngleQuadrant, RenderMode, JobStatus
from src.application.use_cases.execute_face_synthesis import ExecuteFaceSynthesisUseCase
from src.interfaces.schemas.render_schemas import (
    DetectFacesResponse,
    DetectedFaceDTO,
    RenderJobResponse,
    RenderParamsDTO,
)
from src.interfaces.api.sse_manager import TelemetryEvent
from src.interfaces.api.routers.system_router import mark_job_started, mark_job_finished

router = APIRouter(prefix="/render", tags=["Render"])


@router.post("/detect-faces", response_model=DetectFacesResponse)
async def detect_target_faces(
    request: Request,
    target_image: UploadFile = File(...),
):
    """Detects all faces in an uploaded image and returns base64 thumbnails + 3D poses for selection."""
    import asyncio
    import base64
    import cv2

    container = request.app.state.container
    raw_bytes = await target_image.read()
    nparr = np.frombuffer(raw_bytes, np.uint8)
    img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_np is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    h_img, w_img = img_np.shape[:2]
    all_faces = await asyncio.to_thread(
        container.face_detector.detect_all_faces, img_np, 0.50
    )
    all_faces.sort(
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        reverse=True,
    )

    dtos = []
    for idx, f in enumerate(all_faces):
        x1, y1, x2, y2 = f.bbox
        pad_x = int((x2 - x1) * 0.2)
        pad_y = int((y2 - y1) * 0.2)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        crop = img_np[cy1:cy2, cx1:cx2]
        thumb = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
        dtos.append(
            DetectedFaceDTO(
                index=idx,
                bbox=[x1, y1, x2, y2],
                confidence=round(float(f.confidence), 3),
                yaw=f.pose.yaw,
                pitch=f.pose.pitch,
                roll=f.pose.roll,
                quadrant=f.pose.quadrant.value,
                thumbnail_b64=f"data:image/jpeg;base64,{b64}",
            )
        )

    return DetectFacesResponse(faces=dtos, image_width=w_img, image_height=h_img)


def _decode_custom_mask(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decodes an RGBA PNG drawn by MaskDrawingCanvas into a [0, 1] float32 exclusion mask."""
    if not raw_bytes:
        return None
    try:
        import cv2

        nparr = np.frombuffer(raw_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 3 and img.shape[2] == 4:
            # Alpha channel marks painted strokes (transparent = 0, painted = >0)
            mask = (img[:, :, 3].astype(np.float32) / 255.0)
            return np.clip(mask * 1.6, 0.0, 1.0)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return np.clip(gray.astype(np.float32) / 255.0, 0.0, 1.0)
    except Exception:
        return None


@router.post("/execute", response_model=RenderJobResponse)
async def execute_render(
    request: Request,
    background_tasks: BackgroundTasks,
    subject_id: str = Form(...),
    mode: RenderMode = Form(RenderMode.EXPRESS),
    identity_weight: float = Form(1.0),
    wavelet_high_pass: float = Form(1.0),
    codeformer_fidelity: float = Form(0.75),
    occlusion_masking: bool = Form(True),
    source_quadrant: Optional[str] = Form(None),
    expression_restore_factor: float = Form(0.75),
    target_face_index: int = Form(0),
    client_job_id: Optional[str] = Form(None),
    custom_mask_image: Optional[UploadFile] = File(None),
    target_image: UploadFile = File(...),
):
    """Initiates an asynchronous face swap render job with live SSE progress."""
    import asyncio

    container = request.app.state.container
    raw_bytes = await target_image.read()
    custom_mask_np = _decode_custom_mask(await custom_mask_image.read()) if custom_mask_image else None

    try:
        import cv2
        nparr = np.frombuffer(raw_bytes, np.uint8)
        target_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if target_np is None:
            raise ValueError()
    except Exception:
        target_np = np.zeros((150, 150, 3), dtype=np.uint8)
        target_np[::10, :, :] = 255
        target_np[:, ::10, :] = 255

    job_id = client_job_id or f"job_{uuid.uuid4().hex[:10]}"

    parsed_quadrant = AngleQuadrant(source_quadrant) if source_quadrant else None
    params = RenderParams(
        identity_weight=identity_weight,
        wavelet_high_pass=wavelet_high_pass,
        codeformer_fidelity=codeformer_fidelity,
        occlusion_masking=occlusion_masking,
        source_quadrant=parsed_quadrant,
        expression_restore_factor=expression_restore_factor,
        target_face_index=target_face_index,
    )

    use_case = ExecuteFaceSynthesisUseCase(
        storage_adapter=container.storage_adapter,
        metadata_repo=container.metadata_repo,
        face_detector=container.face_detector,
        identity_extractor=container.identity_extractor,
        neural_renderer=container.neural_renderer,
        face_parser=container.face_parser,
        image_blender=container.image_blender,
        face_enhancer=container.face_enhancer,
        vram_orchestrator=container.vram_orchestrator,
        extreme_angle_refiner=getattr(container, "extreme_angle_refiner", None),
        xseg_occluder=getattr(container, "xseg_occluder", None),
        expression_restorer=getattr(container, "expression_restorer", None),
    )

    main_loop = asyncio.get_running_loop()

    async def _progress_callback(step: str, prog: float):
        vram_stats = container.vram_orchestrator.get_vram_stats()
        await container.sse_manager.publish(
            job_id,
            TelemetryEvent(
                step_name=step,
                progress=prog,
                vram_allocated_mb=vram_stats.allocated_mb,
                message=f"Processing {step}",
            ),
        )

    def _emit_progress(step: str, prog: float):
        try:
            asyncio.run_coroutine_threadsafe(_progress_callback(step, prog), main_loop)
        except Exception:
            pass

    mark_job_started()
    try:
        job = await asyncio.to_thread(
            lambda: asyncio.run(
                use_case.execute(
                    job_id=job_id,
                    subject_id=subject_id,
                    target_image_np=target_np,
                    mode=mode,
                    params=params,
                    progress_callback=_emit_progress,
                    custom_exclusion_mask=custom_mask_np,
                )
            )
        )
    finally:
        mark_job_finished()

    return RenderJobResponse(
        job_id=job.job_id,
        subject_id=job.subject_id,
        target_image_path=job.target_image_path,
        mode=job.mode,
        params=RenderParamsDTO(
            identity_weight=job.params.identity_weight,
            wavelet_high_pass=job.params.wavelet_high_pass,
            codeformer_fidelity=job.params.codeformer_fidelity,
            occlusion_masking=job.params.occlusion_masking,
            source_quadrant=job.params.source_quadrant,
            expression_restore_factor=job.params.expression_restore_factor,
            target_face_index=job.params.target_face_index,
        ),
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        output_path=job.output_path,
        error_message=job.error_message,
        metrics=job.metrics,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.post("/hyperswap", response_model=RenderJobResponse)
async def execute_hyperswap_render(
    request: Request,
    background_tasks: BackgroundTasks,
    subject_id: str = Form(...),
    identity_weight: float = Form(1.0),
    wavelet_high_pass: float = Form(0.9),
    codeformer_fidelity: float = Form(0.78),
    occlusion_masking: bool = Form(True),
    source_quadrant: Optional[str] = Form(None),
    expression_restore_factor: float = Form(0.75),
    target_face_index: int = Form(0),
    client_job_id: Optional[str] = Form(None),
    custom_mask_image: Optional[UploadFile] = File(None),
    target_image: UploadFile = File(...),
):
    """Isolated endpoint for HyperSwap 256 (v3) face synthesis with live SSE progress."""
    import asyncio

    container = request.app.state.container
    raw_bytes = await target_image.read()
    custom_mask_np = _decode_custom_mask(await custom_mask_image.read()) if custom_mask_image else None

    try:
        import cv2
        nparr = np.frombuffer(raw_bytes, np.uint8)
        target_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if target_np is None:
            raise ValueError()
    except Exception:
        target_np = np.zeros((150, 150, 3), dtype=np.uint8)
        target_np[::10, :, :] = 255
        target_np[:, ::10, :] = 255

    job_id = client_job_id or f"hs256_{uuid.uuid4().hex[:10]}"
    parsed_quadrant = AngleQuadrant(source_quadrant) if source_quadrant else None
    params = RenderParams(
        identity_weight=identity_weight,
        wavelet_high_pass=wavelet_high_pass,
        codeformer_fidelity=codeformer_fidelity,
        occlusion_masking=occlusion_masking,
        source_quadrant=parsed_quadrant,
        expression_restore_factor=expression_restore_factor,
        target_face_index=target_face_index,
    )

    use_case = ExecuteFaceSynthesisUseCase(
        storage_adapter=container.storage_adapter,
        metadata_repo=container.metadata_repo,
        face_detector=container.face_detector,
        identity_extractor=container.identity_extractor,
        neural_renderer=container.hyperswap_renderer,
        face_parser=container.face_parser,
        image_blender=container.image_blender,
        face_enhancer=container.face_enhancer,
        vram_orchestrator=container.vram_orchestrator,
        extreme_angle_refiner=getattr(container, "extreme_angle_refiner", None),
        xseg_occluder=getattr(container, "xseg_occluder", None),
        expression_restorer=getattr(container, "expression_restorer", None),
    )

    main_loop = asyncio.get_running_loop()

    async def _progress_callback(step: str, prog: float):
        vram_stats = container.vram_orchestrator.get_vram_stats()
        await container.sse_manager.publish(
            job_id,
            TelemetryEvent(
                step_name=step,
                progress=prog,
                vram_allocated_mb=vram_stats.allocated_mb,
                message=f"HyperSwap 256 · {step}",
            ),
        )

    def _emit_progress(step: str, prog: float):
        try:
            asyncio.run_coroutine_threadsafe(_progress_callback(step, prog), main_loop)
        except Exception:
            pass

    mark_job_started()
    try:
        job = await asyncio.to_thread(
            lambda: asyncio.run(
                use_case.execute(
                    job_id=job_id,
                    subject_id=subject_id,
                    target_image_np=target_np,
                    mode=RenderMode.STUDIO_PRO,
                    params=params,
                    progress_callback=_emit_progress,
                    custom_exclusion_mask=custom_mask_np,
                )
            )
        )
    finally:
        mark_job_finished()

    return RenderJobResponse(
        job_id=job.job_id,
        subject_id=job.subject_id,
        target_image_path=job.target_image_path,
        mode=job.mode,
        params=RenderParamsDTO(
            identity_weight=job.params.identity_weight,
            wavelet_high_pass=job.params.wavelet_high_pass,
            codeformer_fidelity=job.params.codeformer_fidelity,
            occlusion_masking=job.params.occlusion_masking,
            source_quadrant=job.params.source_quadrant,
            expression_restore_factor=job.params.expression_restore_factor,
            target_face_index=job.params.target_face_index,
        ),
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        output_path=job.output_path,
        error_message=job.error_message,
        metrics=job.metrics,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/flux/status")
async def get_flux_status(request: Request, subject_id: str = "masiel"):
    """Checks whether local SDXL LoRA and FLUX.1-dev NF4 refiners + subject LoRAs are installed."""
    container = request.app.state.container
    flux_ref = getattr(container, "flux_refiner", None)
    sdxl_ref = getattr(container, "sdxl_lora_refiner", None)
    return {
        "sdxl_available": sdxl_ref.is_available() if sdxl_ref else False,
        "sdxl_lora_available": (sdxl_ref.get_lora_path(subject_id) is not None) if sdxl_ref else False,
        "flux_available": flux_ref.is_available() if flux_ref else False,
        "lora_available": (flux_ref.get_lora_path(subject_id) is not None) if flux_ref else False,
        "subject_id": subject_id,
    }


@router.post("/flux", response_model=RenderJobResponse)
async def execute_flux_render(
    request: Request,
    subject_id: str = Form(...),
    engine: str = Form("sdxl_lora"),
    identity_weight: float = Form(1.0),
    wavelet_high_pass: float = Form(0.90),
    codeformer_fidelity: float = Form(0.78),
    occlusion_masking: bool = Form(True),
    source_quadrant: Optional[str] = Form(None),
    expression_restore_factor: float = Form(0.75),
    target_face_index: int = Form(0),
    flux_denoise: float = Form(0.34),
    lora_scale: float = Form(0.88),
    flux_steps: int = Form(24),
    client_job_id: Optional[str] = Form(None),
    custom_mask_image: Optional[UploadFile] = File(None),
    target_image: UploadFile = File(...),
):
    """
    Isolated 2-Pass FLUX.1-dev NF4 + Subject LoRA synthesis endpoint:
      Pass 1: HyperSwap 256 + LivePortrait locks pose, mouth gesture, and GPEN-512 base.
      Pass 2: FLUX.1-dev NF4 + Subject QLoRA inpaints the canonical 512x512 face before
              BiSeNet + XSeg + Custom Mask + Wavelet CIELAB compositing.
    """
    import asyncio
    import cv2

    container = request.app.state.container
    raw_bytes = await target_image.read()
    nparr = np.frombuffer(raw_bytes, np.uint8)
    target_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if target_np is None:
        raise HTTPException(status_code=400, detail="Invalid target image file")

    custom_mask_np = None
    if custom_mask_image is not None:
        custom_mask_np = _decode_custom_mask(await custom_mask_image.read())

    job_id = (client_job_id or "").strip() or f"flux_{uuid.uuid4().hex[:10]}"

    parsed_quadrant = None
    if source_quadrant:
        try:
            parsed_quadrant = AngleQuadrant(source_quadrant)
        except ValueError:
            parsed_quadrant = None

    params = RenderParams(
        identity_weight=identity_weight,
        wavelet_high_pass=wavelet_high_pass,
        codeformer_fidelity=codeformer_fidelity,
        occlusion_masking=occlusion_masking,
        source_quadrant=parsed_quadrant,
        expression_restore_factor=expression_restore_factor,
        target_face_index=target_face_index,
    )

    use_case = ExecuteFaceSynthesisUseCase(
        storage_adapter=container.storage_adapter,
        metadata_repo=container.metadata_repo,
        face_detector=container.face_detector,
        identity_extractor=container.identity_extractor,
        neural_renderer=container.hyperswap_renderer,
        face_parser=container.face_parser,
        image_blender=container.image_blender,
        face_enhancer=container.face_enhancer,
        vram_orchestrator=container.vram_orchestrator,
        extreme_angle_refiner=None,
        xseg_occluder=getattr(container, "xseg_occluder", None),
        expression_restorer=getattr(container, "expression_restorer", None),
    )

    main_loop = asyncio.get_running_loop()

    async def _progress_callback(step: str, prog: float):
        vram_stats = container.vram_orchestrator.get_vram_stats()
        await container.sse_manager.publish(
            job_id,
            TelemetryEvent(
                step_name=step,
                progress=prog,
                vram_allocated_mb=vram_stats.allocated_mb,
                message=f"FLUX + LoRA · {step}",
            ),
        )

    def _emit_progress(step: str, prog: float):
        try:
            asyncio.run_coroutine_threadsafe(_progress_callback(step, prog), main_loop)
        except Exception:
            pass

    flux_refiner = getattr(container, "flux_refiner", None)
    sdxl_lora_refiner = getattr(container, "sdxl_lora_refiner", None)

    def _lora_refiner_hook(aligned_512: np.ndarray):
        if engine == "flux" and flux_refiner is not None and flux_refiner.is_available():
            return flux_refiner.refine_aligned_512(
                aligned_bgr_512=aligned_512,
                subject_id=subject_id,
                denoise_strength=flux_denoise,
                lora_scale=lora_scale,
                num_inference_steps=flux_steps,
            )
        if sdxl_lora_refiner is not None and sdxl_lora_refiner.is_available():
            return sdxl_lora_refiner.refine_aligned_512(
                aligned_bgr_512=aligned_512,
                subject_id=subject_id,
                denoise_strength=flux_denoise,
                lora_scale=lora_scale,
                num_inference_steps=flux_steps,
            )
        return aligned_512, False

    mark_job_started()
    try:
        job = await asyncio.to_thread(
            lambda: asyncio.run(
                use_case.execute(
                    job_id=job_id,
                    subject_id=subject_id,
                    target_image_np=target_np,
                    mode=RenderMode.STUDIO_PRO,
                    params=params,
                    progress_callback=_emit_progress,
                    custom_exclusion_mask=custom_mask_np,
                    aligned_post_refiner=_lora_refiner_hook,
                )
            )
        )
    finally:
        mark_job_finished()

    return RenderJobResponse(
        job_id=job.job_id,
        subject_id=job.subject_id,
        target_image_path=job.target_image_path,
        mode=job.mode,
        params=RenderParamsDTO(
            identity_weight=job.params.identity_weight,
            wavelet_high_pass=job.params.wavelet_high_pass,
            codeformer_fidelity=job.params.codeformer_fidelity,
            occlusion_masking=job.params.occlusion_masking,
            source_quadrant=job.params.source_quadrant,
            expression_restore_factor=job.params.expression_restore_factor,
            target_face_index=job.params.target_face_index,
        ),
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        output_path=job.output_path,
        error_message=job.error_message,
        metrics=job.metrics,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/job/{job_id}", response_model=RenderJobResponse)
async def get_job_status(job_id: str, request: Request):
    """Queries the current status and output of a render job."""
    container = request.app.state.container
    job = container.metadata_repo.get_render_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    return RenderJobResponse(
        job_id=job.job_id,
        subject_id=job.subject_id,
        target_image_path=job.target_image_path,
        mode=job.mode,
        params=RenderParamsDTO(
            identity_weight=job.params.identity_weight,
            wavelet_high_pass=job.params.wavelet_high_pass,
            codeformer_fidelity=job.params.codeformer_fidelity,
            occlusion_masking=job.params.occlusion_masking,
            source_quadrant=job.params.source_quadrant,
        ),
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        output_path=job.output_path,
        error_message=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/stream/{job_id}")
async def stream_job_telemetry(job_id: str, request: Request):
    """Server-Sent Events endpoint for real-time progress and VRAM telemetry."""
    container = request.app.state.container
    return StreamingResponse(
        container.sse_manager.event_generator(job_id),
        media_type="text/event-stream",
    )
