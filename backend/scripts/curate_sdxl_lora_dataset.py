"""Curate a balanced ~32-photo multi-angle 768x768 dataset from Z:\BD MSI for SDXL LoRA training."""
import sys
from pathlib import Path
import cv2
import numpy as np

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

try:
    import torch  # Preload CUDA/cuDNN DLLs for ONNX Runtime GPU
except ImportError:
    pass

from insightface.app import FaceAnalysis
from src.domain.entities import HeadPose3D
from src.domain.enums import AngleQuadrant
from src.infrastructure.storage.sqlite_metadata_repo import SQLiteMetadataRepo

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Balanced target quota per 3D quadrant (total ~32-36 crisp, non-repetitive photos)
QUADRANTS_QUOTA = {
    AngleQuadrant.FRONTAL: 10,
    AngleQuadrant.THREE_QUARTER_LEFT: 7,
    AngleQuadrant.THREE_QUARTER_RIGHT: 7,
    AngleQuadrant.PROFILE_LEFT: 4,
    AngleQuadrant.PROFILE_RIGHT: 4,
    AngleQuadrant.PITCH_UP: 3,
    AngleQuadrant.PITCH_DOWN: 3,
}

QUADRANT_CAPTIONS = {
    AngleQuadrant.FRONTAL: "photorealistic portrait of ohwx woman, front view, looking at camera, natural skin texture, raw photo",
    AngleQuadrant.THREE_QUARTER_LEFT: "photorealistic portrait of ohwx woman, three-quarter view facing left, natural skin texture, raw photo",
    AngleQuadrant.THREE_QUARTER_RIGHT: "photorealistic portrait of ohwx woman, three-quarter view facing right, natural skin texture, raw photo",
    AngleQuadrant.PROFILE_LEFT: "photorealistic portrait of ohwx woman, side profile view facing left, natural skin texture, raw photo",
    AngleQuadrant.PROFILE_RIGHT: "photorealistic portrait of ohwx woman, side profile view facing right, natural skin texture, raw photo",
    AngleQuadrant.PITCH_UP: "photorealistic portrait of ohwx woman, low angle looking up, natural skin texture, raw photo",
    AngleQuadrant.PITCH_DOWN: "photorealistic portrait of ohwx woman, high angle looking down, natural skin texture, raw photo",
}


def load_image_bgr(path: Path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def crop_portrait_square(img: np.ndarray, bbox, target_size: int = 768) -> np.ndarray:
    """Crops a well-framed square head-and-shoulders portrait around the detected face."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    fw = x2 - x1
    fh = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0 + fh * 0.08  # slightly below eye center to include chin/neck

    side = max(fw, fh) * 2.15
    half = side / 2.0
    sx1 = int(round(cx - half))
    sy1 = int(round(cy - half))
    sx2 = int(round(cx + half))
    sy2 = int(round(cy + half))

    # Pad with edge pixels if square extends beyond image boundary
    pad_l = max(0, -sx1)
    pad_t = max(0, -sy1)
    pad_r = max(0, sx2 - w)
    pad_b = max(0, sy2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        img_pad = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        crop = img_pad[sy1 + pad_t : sy2 + pad_t, sx1 + pad_l : sx2 + pad_l]
    else:
        crop = img[sy1:sy2, sx1:sx2]

    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)


def main():
    source_dir = Path(r"Z:\BD MSI")
    out_dir = Path(r"D:\EXON2\datasets\masiel_sdxl_lora")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous curated files
    for old in out_dir.glob("*"):
        if old.is_file():
            old.unlink()

    repo = SQLiteMetadataRepo(backend_dir / "exon_metadata.db")
    profile = repo.get_subject_profile("masiel")
    if not profile or not profile.pose_samples:
        print("[!] Subject 'masiel' not found in DB.")
        sys.exit(1)

    embs = np.array([s.embedding for s in profile.pose_samples], dtype=np.float64)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    centroid = embs.mean(axis=0)
    centroid /= np.linalg.norm(centroid)

    app = FaceAnalysis(
        name="buffalo_l",
        root="D:/EXON2/models",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))

    img_files = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    print(f"[*] Analizando {len(img_files)} fotos en {source_dir}...")

    candidates = {q: [] for q in AngleQuadrant}

    for p in img_files:
        img = load_image_bgr(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        if min(h, w) < 300:
            continue

        max_side = max(h, w)
        scale = 1600.0 / max_side if max_side > 1600 else 1.0
        work = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img

        faces = app.get(work)
        if not faces:
            continue
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        face = faces[0]
        det_score = float(getattr(face, "det_score", 0.0))
        if det_score < 0.72:
            continue

        # Verify identity matches Masiel centroid (avoid accidental other people / heavy occlusions)
        f_emb = face.normed_embedding.astype(np.float64)
        sim = float(np.dot(f_emb, centroid))
        if sim < 0.55:
            continue

        bx1, by1, bx2, by2 = [int(v / scale) for v in face.bbox]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        if (bx2 - bx1) < 120 or (by2 - by1) < 120:
            continue

        roi = img[by1:by2, bx1:bx2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < 50.0:
            continue

        raw_pose = getattr(face, "pose", [0.0, 0.0, 0.0])
        pitch = float(np.clip(raw_pose[0], -89.9, 89.9))
        yaw = float(np.clip(raw_pose[1], -89.9, 89.9))
        roll = float(np.clip(raw_pose[2], -89.9, 89.9))
        pose = HeadPose3D(yaw=round(yaw, 2), pitch=round(pitch, 2), roll=round(roll, 2))

        quality_score = det_score * sim * min(2.5, sharpness / 120.0) * np.sqrt((bx2 - bx1) * (by2 - by1))
        candidates[pose.quadrant].append((quality_score, p, (bx1, by1, bx2, by2), pose, f_emb))

    saved_count = 0
    print("\n[*] Selección balanceada por cuadrante 3D:")
    for q, quota in QUADRANTS_QUOTA.items():
        items = sorted(candidates[q], key=lambda x: x[0], reverse=True)
        # Deduplicate near-identical burst photos (cosine > 0.965)
        picked = []
        for item in items:
            emb = item[4]
            if any(float(np.dot(emb, p_item[4])) > 0.965 for p_item in picked):
                continue
            picked.append(item)
            if len(picked) >= quota:
                break

        print(f"    -> {q.value:20s}: {len(picked):2d} / {quota:2d} (candidatas: {len(items)})")
        for idx, (score, path, bbox, pose, _) in enumerate(picked):
            img = load_image_bgr(path)
            if img is None:
                continue
            crop_768 = crop_portrait_square(img, bbox, target_size=768)
            stem = f"{q.value.lower()}_{idx+1:02d}"
            cv2.imwrite(str(out_dir / f"{stem}.png"), crop_768)
            (out_dir / f"{stem}.txt").write_text(QUADRANT_CAPTIONS[q], encoding="utf-8")
            saved_count += 1

    print(f"\n[OK] Dataset SDXL LoRA curado: {saved_count} imágenes 768x768 guardadas en {out_dir}")


if __name__ == "__main__":
    main()
