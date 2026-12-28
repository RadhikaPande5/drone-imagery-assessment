from pathlib import Path
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from PIL import Image
from model.palette import CLASS_NAMES, COLORS

import zipfile

MODEL_SIZE = 1024
CHECKPOINT = Path(__file__).parent / "best.pth"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

MODEL_URL = "https://github.com/RadhikaPande5/drone-imagery-assessment/releases/tag/v1.0/best.pth"

if not zipfile.is_zipfile(CHECKPOINT):   # missing or broken file
    CHECKPOINT.unlink(missing_ok=True)
    torch.hub.download_url_to_file(MODEL_URL, str(CHECKPOINT), progress=False)
    if not zipfile.is_zipfile(CHECKPOINT):
        size = CHECKPOINT.stat().st_size
        CHECKPOINT.unlink()
        raise RuntimeError(f"MODEL_URL did not return a model file ({size} bytes)")

if not CHECKPOINT.exists():
    torch.hub.download_url_to_file(MODEL_URL, str(CHECKPOINT), progress=False)


def checkpoint_status():
    if CHECKPOINT.exists():
        return True, "Using model/best.pth"
    return False, "Place best.pth inside the model folder."


@st.cache_resource(show_spinner="Loading model...")
def load_model(modified):
    """`modified` makes Streamlit reload the model if best.pth is replaced."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet("resnet34", encoder_weights=None, classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    return model.to(device).eval(), device


@torch.inference_mode()
def predict_image(pil_image):
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    model, device = load_model(CHECKPOINT.stat().st_mtime)

    # Same preprocessing as training: whole frame to 1024x1024, ImageNet scaling.
    rgb = pil_image.convert("RGB")
    resized = rgb.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    arr = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    prediction = model(tensor).argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    mask = Image.fromarray(np.asarray(COLORS, dtype=np.uint8)[prediction])
    mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
    # Colour only the detected classes; leave background pixels as they are.
    alpha = Image.fromarray(((prediction != 0) * 105).astype(np.uint8))
    overlay = Image.composite(mask, rgb, alpha.resize(rgb.size, Image.Resampling.NEAREST))

    counts = np.bincount(prediction.ravel(), minlength=len(CLASS_NAMES))
    summary = [
        {"Class": CLASS_NAMES[i], "Pixels": int(counts[i]),
         "Pixel share (%)": round(100.0 * int(counts[i]) / prediction.size, 2)}
        for i in range(len(CLASS_NAMES)) if counts[i] > 0
    ]
    return {"mask": mask, "overlay": overlay, "summary": summary}
