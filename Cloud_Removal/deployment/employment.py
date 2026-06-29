from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from pathlib import Path
import shutil
import uuid
import torch

from models.baseline_unet import UNet
from inference.predict import load_img, save_img

app = FastAPI(title="Cloud Removal API")
model = None

@app.on_event("startup")
def load_model():
    global model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=3, out_channels=3).to(device)
    ckpt = Path("artifacts/unet.pt")
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    Path("artifacts").mkdir(exist_ok=True)
    uid = uuid.uuid4().hex
    inp = Path("artifacts") / f"{uid}_{image.filename}"
    with inp.open("wb") as f:
        shutil.copyfileobj(image.file, f)

    x = load_img(inp).to(next(model.parameters()).device)
    with torch.no_grad():
        y = model(x)

    out = Path("artifacts") / f"{uid}_pred.png"
    save_img(y, out)
    return FileResponse(out)
