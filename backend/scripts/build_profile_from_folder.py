"""Build a continuous 3D multi-angle biometric profile from any folder of photos + videos (+ HEIC)."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Preload PyTorch CUDA/cuDNN DLLs so ONNX Runtime runs on RTX 3070 GPU
try:
    import torch  # noqa: F401
except ImportError:
    pass

from insightface.app import FaceAnalysis
from src.domain.entities import HeadPose3D, IdentityProfile, PoseEmbeddingSample
from src.domain.enums import AngleQuadrant
from src.infrastructure.storage.sqlite_metadata_repo import SQLiteMetadataRepo

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HEIC_EXTS = {".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def load_image_bgr(path: Path):
    """Loads standard images (unicode-safe on Windows) and HEIC if pillow-heif is available."""
    ext = path.suffix.lower()
    if ext in HEIC_EXTS:
        try:
            import pillow_heif
            from PIL import Image

            pillow_heif.register_heif_opener()
            pil_img = Image.open(str(path)).convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def laplacian_sharpness(img_bgr: np.ndarray) -> float:
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def process_frame(app, img_bgr, min_conf: float, min_sharpness: float):
    """Detects primary face, validates quality, and returns (pose, emb, weight, flipped_tuple)."""
    if img_bgr is None or img_bgr.size == 0:
        return None

    h, w = img_bgr.shape[:2]
    # Resize huge images (>1600px) slightly for fast, consistent SCRFD detection
    max_side = max(h, w)
    work = img_bgr
    if max_side > 1600:
        scale = 1600.0 / max_side
        work = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    faces = app.get(work)
    if not faces:
        return None

    # Pick largest face
    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    face = faces[0]
    det_score = float(getattr(face, "det_score", 0.0))
    if det_score < min_conf:
        return None

    wh, ww = work.shape[:2]
    bx1 = max(0, int(face.bbox[0]))
    by1 = max(0, int(face.bbox[1]))
    bx2 = min(ww, int(face.bbox[2]))
    by2 = min(wh, int(face.bbox[3]))
    if bx2 - bx1 < 40 or by2 - by1 < 40:
        return None

    roi = work[by1:by2, bx1:bx2]
    sharpness = laplacian_sharpness(roi)
    if sharpness < min_sharpness:
        return None

    raw_pose = getattr(face, "pose", None)
    if raw_pose is not None and len(raw_pose) >= 3:
        pitch = float(np.clip(raw_pose[0], -89.9, 89.9))
        yaw = float(np.clip(raw_pose[1], -89.9, 89.9))
        roll = float(np.clip(raw_pose[2], -89.9, 89.9))
    else:
        pitch, yaw, roll = 0.0, 0.0, 0.0

    pose = HeadPose3D(yaw=round(yaw, 2), pitch=round(pitch, 2), roll=round(roll, 2))
    emb = face.normed_embedding.astype(np.float32)
    area = max(1, (bx2 - bx1) * (by2 - by1))
    weight = float(det_score) * float(np.sqrt(area)) * min(2.0, sharpness / 150.0)

    # Horizontal flip augmentation for non-frontal faces (|yaw| >= 12 deg)
    mirrored = None
    if abs(pose.yaw) >= 12.0:
        flipped = np.ascontiguousarray(work[:, ::-1, :])
        f_faces = app.get(flipped)
        if f_faces:
            f_faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
            if float(getattr(f_faces[0], "det_score", 0.0)) >= min_conf:
                m_pose = HeadPose3D(
                    yaw=round(-pose.yaw, 2),
                    pitch=pose.pitch,
                    roll=round(-pose.roll, 2),
                )
                mirrored = (m_pose, f_faces[0].normed_embedding.astype(np.float32), weight * 0.85)

    return pose, emb, weight, mirrored


def main():
    parser = argparse.ArgumentParser(description="Build 3D multi-angle profile from a media folder.")
    parser.add_argument("--source", required=True, help="Folder containing photos and/or videos")
    parser.add_argument("--subject-id", required=True, help="Unique subject_id in SQLite")
    parser.add_argument("--name", required=True, help="Display name in EXON-FACE")
    parser.add_argument("--db", default=str(backend_dir / "exon_metadata.db"), help="Path to SQLite DB")
    parser.add_argument("--min-conf", type=float, default=0.68)
    parser.add_argument("--min-sharpness", type=float, default=55.0)
    parser.add_argument("--video-fps-step", type=float, default=0.4, help="Seconds between sampled video frames")
    args = parser.parse_args()

    source_dir = Path(args.source)
    if not source_dir.exists():
        print(f"[!] Folder not found: {source_dir}")
        sys.exit(1)

    print("=" * 72)
    print(f"  EXON-FACE 3D PROFILE BUILDER :: {args.name} ({args.subject_id})")
    print(f"  Source: {source_dir}")
    print("=" * 72)

    app = FaceAnalysis(
        name="buffalo_l",
        root="D:/EXON2/models",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))

    all_files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    img_files = [p for p in all_files if p.suffix.lower() in (IMAGE_EXTS | HEIC_EXTS)]
    vid_files = [p for p in all_files if p.suffix.lower() in VIDEO_EXTS]
    print(f"[*] Encontrados: {len(img_files)} fotos, {len(vid_files)} videos")

    quadrant_embs = {q: [] for q in AngleQuadrant}
    quadrant_weights = {q: [] for q in AngleQuadrant}
    pose_samples = []

    def _record(pose: HeadPose3D, emb: np.ndarray, weight: float):
        q = pose.quadrant
        quadrant_embs[q].append(emb)
        quadrant_weights[q].append(weight)
        pose_samples.append(
            PoseEmbeddingSample(
                yaw=pose.yaw,
                pitch=pose.pitch,
                roll=pose.roll,
                embedding=emb.tolist(),
                weight=round(weight, 3),
            )
        )

    # 1. Process all photos
    accepted_photos = 0
    for p in img_files:
        img = load_image_bgr(p)
        res = process_frame(app, img, args.min_conf, args.min_sharpness)
        if res is None:
            continue
        pose, emb, weight, mirrored = res
        _record(pose, emb, weight)
        accepted_photos += 1
        if mirrored is not None:
            _record(*mirrored)

    print(f"[OK] Fotos aceptadas: {accepted_photos}/{len(img_files)}")

    # 2. Process all videos (sample frames evenly, cap to keep pose_samples crisp and balanced)
    accepted_vframes = 0
    for vp in vid_files:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * args.video_fps_step)))
        idx = 0
        per_video_added = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0 and per_video_added < 35:
                res = process_frame(app, frame, args.min_conf, args.min_sharpness)
                if res is not None:
                    pose, emb, weight, mirrored = res
                    _record(pose, emb, weight)
                    accepted_vframes += 1
                    per_video_added += 1
                    if mirrored is not None:
                        _record(*mirrored)
            idx += 1
        cap.release()

    print(f"[OK] Frames de video aceptados: {accepted_vframes} (de {len(vid_files)} videos)")

    if not pose_samples:
        print("[!] No valid faces found in dataset!")
        sys.exit(1)

    # 3. Compute weighted centroids per quadrant
    final_quadrant_map = {}
    print("\n[*] Cobertura 3D por cuadrante:")
    for q in AngleQuadrant:
        embs = quadrant_embs[q]
        weights = quadrant_weights[q]
        if embs:
            w_arr = np.array(weights, dtype=np.float64)
            w_arr /= np.sum(w_arr)
            centroid = np.sum([e.astype(np.float64) * w for e, w in zip(embs, w_arr)], axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 1e-8:
                centroid /= norm
            final_quadrant_map[q] = centroid.tolist()
            print(f"    -> {q.value:20s}: {len(embs):4d} muestras")
        else:
            print(f"    -> {q.value:20s}:    0 muestras")

    # 4. Save to SQLite (downsampling pose_samples to top ~400 highest-weight diverse samples if huge)
    if len(pose_samples) > 400:
        pose_samples.sort(key=lambda s: s.weight, reverse=True)
        pose_samples = pose_samples[:400]

    repo = SQLiteMetadataRepo(args.db)
    profile = IdentityProfile(
        subject_id=args.subject_id,
        name=args.name,
        embeddings_by_quadrant=final_quadrant_map,
        pose_samples=pose_samples,
        created_at=datetime.now(timezone.utc),
    )
    repo.save_subject_profile(profile)
    print(f"\n[OK] Perfil '{args.name}' (id={args.subject_id}) guardado en {args.db}")
    print(f"     Total pose_samples continuos 3D: {len(pose_samples)}")


if __name__ == "__main__":
    main()
