"""System status, session heartbeat, and storage paths configuration router."""
import time
from fastapi import APIRouter, Depends, Request
from src.interfaces.schemas.system_schemas import (
    SystemStatusResponse,
    PathConfigUpdateRequest,
    DiskUsageDTO,
    VRAMUsageDTO,
)

router = APIRouter(prefix="/system", tags=["System"])

_SESSION_STATE = {
    "connected": False,
    "last_heartbeat": 0.0,
    "tab_closed_at": 0.0,
    "active_jobs": 0,
}


def mark_job_started() -> None:
    _SESSION_STATE["active_jobs"] += 1


def mark_job_finished() -> None:
    _SESSION_STATE["active_jobs"] = max(0, _SESSION_STATE["active_jobs"] - 1)


@router.post("/heartbeat")
async def session_heartbeat():
    """Called periodically by any open EXON-FACE browser tab."""
    _SESSION_STATE["connected"] = True
    _SESSION_STATE["last_heartbeat"] = time.time()
    _SESSION_STATE["tab_closed_at"] = 0.0
    return {"ok": True}


@router.post("/tab-closed")
async def session_tab_closed():
    """Called via navigator.sendBeacon when an EXON-FACE tab is closed or navigated away."""
    _SESSION_STATE["tab_closed_at"] = time.time()
    return {"ok": True}


@router.get("/session-state")
async def get_session_state():
    """Polled by exon_launcher.pyw to auto-shutdown backend/frontend when all tabs close."""
    now = time.time()
    last_hb = _SESSION_STATE["last_heartbeat"]
    closed_at = _SESSION_STATE["tab_closed_at"]
    return {
        "connected": _SESSION_STATE["connected"],
        "busy": _SESSION_STATE["active_jobs"] > 0,
        "seconds_since_heartbeat": round(now - last_hb, 2) if last_hb > 0 else None,
        "tab_closed": closed_at > 0 and closed_at >= last_hb,
        "seconds_since_close": round(now - closed_at, 2) if closed_at > 0 else None,
    }


@router.get("/status", response_model=SystemStatusResponse)
async def get_system_status(request: Request):
    """Retrieves hardware and storage diagnostics."""
    container = request.app.state.container
    storage = container.storage_adapter
    vram = container.vram_orchestrator

    disk_info = storage.get_disk_metrics()
    vram_stats = vram.get_vram_stats()

    return SystemStatusResponse(
        status="ONLINE",
        vram=VRAMUsageDTO(
            total_mb=vram_stats.total_mb,
            allocated_mb=vram_stats.allocated_mb,
            reserved_mb=vram_stats.reserved_mb,
            free_mb=vram_stats.free_mb,
        ),
        disk=DiskUsageDTO(
            total_gb=disk_info["total_gb"],
            used_gb=disk_info["used_gb"],
            free_gb=disk_info["free_gb"],
        ),
        models_dir=str(storage.models_dir),
        datasets_dir=str(storage.datasets_dir),
        outputs_dir=str(storage.outputs_dir),
    )


@router.post("/config/paths", response_model=SystemStatusResponse)
async def update_system_paths(payload: PathConfigUpdateRequest, request: Request):
    """Dynamically updates storage root directories."""
    container = request.app.state.container
    storage = container.storage_adapter

    storage.update_paths(
        models_dir=payload.models_dir,
        datasets_dir=payload.datasets_dir,
        outputs_dir=payload.outputs_dir,
    )
    return await get_system_status(request)
