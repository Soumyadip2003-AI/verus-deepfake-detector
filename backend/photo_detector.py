"""Dual-model detector for AI-generated still images (CLIP ViT-B/16 + SigLIP)."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from safetensors.torch import load_model
from transformers import CLIPVisionConfig, CLIPVisionModel, SiglipConfig, SiglipForImageClassification

MODELS = Path(__file__).resolve().parent / "models" / "ai-image"
CHECKPOINT = MODELS / "runC" / "checkpoints" / "best.pt"
CONFIG = MODELS / "clip-vit-b16-config.json"
SUMMARY = MODELS / "runC" / "summary.json"
SIGLIP_MODELS = Path(__file__).resolve().parent / "models" / "ai-image-siglip"
SIGLIP_CHECKPOINT = SIGLIP_MODELS / "model.safetensors"
SIGLIP_CONFIG = SIGLIP_MODELS / "config.json"
CLIP_WEIGHT = 0.60
SIGLIP_WEIGHT = 0.40
MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(3, 1, 1)
STD = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(3, 1, 1)


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def pipeline_hashes() -> dict[str, str]:
    return {
        "photo_pipeline_sha256": sha256(Path(__file__)),
        "photo_config_sha256": sha256(CONFIG),
        "siglip_model_sha256": sha256(SIGLIP_CHECKPOINT),
        "siglip_config_sha256": sha256(SIGLIP_CONFIG),
    }


class AIImageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        config = CLIPVisionConfig(**json.loads(CONFIG.read_text())["vision_config"])
        self.backbone = CLIPVisionModel(config).vision_model
        self.head = nn.Sequential(nn.LayerNorm(config.hidden_size), nn.Dropout(0), nn.Linear(config.hidden_size, 1))

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(pixel_values=pixels).pooler_output).flatten()


def canonical_image(image: Image.Image) -> Image.Image:
    """Apply the released CLIP model's documented training preprocessing."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = 320 / min(width, height)
    image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    width, height = image.size
    left, top = (width - 256) // 2, (height - 256) // 2
    image = image.crop((left, top, left + 256, top + 256))
    encoded = io.BytesIO()
    image.save(encoded, "JPEG", quality=95)
    encoded.seek(0)
    with Image.open(encoded) as decoded:
        return decoded.convert("RGB")


def five_crops(image: Image.Image) -> list[Image.Image]:
    image = canonical_image(image)
    return [image.crop(box) for box in ((0, 0, 224, 224), (32, 0, 256, 224),
                                        (0, 32, 224, 256), (32, 32, 256, 256),
                                        (16, 16, 240, 240))]


def siglip_tensor(image: Image.Image) -> torch.Tensor:
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy()).permute(2, 0, 1)
    return ((arr / 255.0) - 0.5) / 0.5


class PhotoDetector:
    def __init__(self) -> None:
        if not CHECKPOINT.is_file():
            raise FileNotFoundError("Photo detector weights are missing. Run the download command in README.md.")
        if not SIGLIP_CHECKPOINT.is_file():
            raise FileNotFoundError("SigLIP photo detector weights are missing. Run the download command in README.md.")
        selected = os.environ.get("VERITY_DEVICE") or (
            "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        )
        if selected not in {"cpu", "mps", "cuda"}:
            raise ValueError("VERITY_DEVICE must be cpu, mps, or cuda.")
        self.device = torch.device(selected)
        self.model = AIImageModel()
        blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(blob["model"], strict=True)
        self.model.to(self.device).eval()
        self.temperature = float(json.loads(SUMMARY.read_text())["temperature"])
        if not self.temperature > 0:
            raise ValueError("Photo detector temperature must be positive.")

        siglip_cfg = SiglipConfig.from_dict(json.loads(SIGLIP_CONFIG.read_text()))
        self.siglip = SiglipForImageClassification(siglip_cfg)
        load_model(self.siglip, SIGLIP_CHECKPOINT, strict=True)
        self.siglip.to(self.device).eval()
        self.siglip_ai_index = next(
            int(k) for k, v in siglip_cfg.id2label.items() if str(v).lower() == "ai"
        )

    def analyze(self, path: Path) -> dict:
        try:
            with Image.open(path) as source:
                if source.width * source.height > 20_000_000:
                    raise ValueError("Image resolution exceeds 20 megapixels.")
                crops = five_crops(source)
                siglip_in = siglip_tensor(source).unsqueeze(0)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("This image could not be decoded.") from exc
        pixels = torch.stack([
            (torch.from_numpy(np.asarray(crop, dtype=np.float32).copy()).permute(2, 0, 1) / 255 - MEAN) / STD
            for crop in crops
        ]).to(self.device)
        with torch.inference_mode():
            logits = self.model(pixels).float().cpu() / self.temperature
            siglip_probs = self.siglip(pixel_values=siglip_in.to(self.device)).logits.float().cpu().softmax(dim=-1)
        probabilities = logits.sigmoid()
        clip_score = float(logits.mean().sigmoid())
        siglip_score = float(siglip_probs[0, self.siglip_ai_index])
        blended = CLIP_WEIGHT * clip_score + SIGLIP_WEIGHT * siglip_score
        return {
            "fake_score": blended,
            "clip_score": round(clip_score, 4),
            "siglip_score": round(siglip_score, 4),
            "crop_spread": float(probabilities.std(correction=0)),
            "frames_sampled": 1,
            "frames_with_faces": 0,
            "multiple_faces": False,
            "model": "AI image CLIP ViT-B/16 + SigLIP",
        }
