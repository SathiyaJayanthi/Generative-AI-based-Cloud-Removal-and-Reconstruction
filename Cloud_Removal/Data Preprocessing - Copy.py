from pathlib import Path
import numpy as np
from PIL import Image

def load_image(path, size=256):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size))
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr

def save_image(arr, path):
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def make_mask(img, threshold=0.85):
    gray = img.mean(axis=2)
    mask = (gray > threshold).astype(np.float32)
    return mask

def apply_mask(img, mask):
    cloudy = img.copy()
    cloudy[mask > 0.5] = 1.0
    return cloudy
