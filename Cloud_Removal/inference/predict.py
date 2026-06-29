from pathlib import Path
import argparse
import torch
import numpy as np
from PIL import Image

from models.baseline_unet import UNet

def load_img(p, size=256):
    img = Image.open(p).convert("RGB").resize((size, size))
    arr = torch.tensor(np.asarray(img).transpose(2, 0, 1) / 255.0, dtype=torch.float32).unsqueeze(0)
    return arr

def save_img(t, p):
    arr = (t.squeeze(0).detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(arr).save(p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", default="artifacts/unet.pt")
    ap.add_argument("--output", default="artifacts/pred.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=3, out_channels=3).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    x = load_img(args.input).to(device)
    with torch.no_grad():
        y = model(x)

    Path("artifacts").mkdir(exist_ok=True)
    save_img(y, args.output)
    print(args.output)

if __name__ == "__main__":
    main()
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
