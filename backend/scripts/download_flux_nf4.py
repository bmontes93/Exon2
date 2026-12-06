"""Downloads ungated FLUX.1-dev NF4 (4-bit) weights + diffusers scaffolding to D:\\EXON2\\models\\diffusion\\flux1-dev-nf4."""
import os
from pathlib import Path
from huggingface_hub import snapshot_download

TARGET_DIR = Path(r"D:\EXON2\models\diffusion\flux1-dev-nf4")
TARGET_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = r"D:\EXON2\models\huggingface"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

print("[1/2] Downloading FLUX.1 pipeline scaffolding (tokenizer, CLIP, VAE, scheduler) (~400 MB)...")
snapshot_download(
    repo_id="Freepik/flux.1-lite-8B",
    local_dir=str(TARGET_DIR),
    allow_patterns=[
        "model_index.json",
        "scheduler/*",
        "tokenizer/*",
        "tokenizer_2/*",
        "text_encoder/*",
        "vae/*",
    ],
)

print("[2/2] Downloading FLUX.1-dev NF4 4-bit transformer + T5-XXL NF4 (~12.4 GB)...")
snapshot_download(
    repo_id="sayakpaul/flux.1-dev-nf4-pkg",
    local_dir=str(TARGET_DIR),
    allow_patterns=[
        "transformer/*",
        "text_encoder_2/*",
    ],
)

print(f"DONE! FLUX.1-dev NF4 assembled at: {TARGET_DIR}")
