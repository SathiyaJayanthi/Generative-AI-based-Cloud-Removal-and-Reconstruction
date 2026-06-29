from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np

from models.baseline_unet import UNet
from training.losses import total_loss

class PairedDataset(Dataset):
    def __init__(self, cloudy_dir, clear_dir, size=256):
        self.cloudy = sorted(Path(cloudy_dir).glob("*"))
        self.clear = sorted(Path(clear_dir).glob("*"))
        self.size = size

    def __len__(self):
        return min(len(self.cloudy), len(self.clear))

    def __getitem__(self, idx):
        c = Image.open(self.cloudy[idx]).convert("RGB").resize((self.size, self.size))
        t = Image.open(self.clear[idx]).convert("RGB").resize((self.size, self.size))
        c = torch.tensor(np.asarray(c).transpose(2, 0, 1) / 255.0, dtype=torch.float32)
        t = torch.tensor(np.asarray(t).transpose(2, 0, 1) / 255.0, dtype=torch.float32)
        return c, t

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = PairedDataset("data/liss4_cloudy", "data/liss4_clear")
    dl = DataLoader(ds, batch_size=4, shuffle=True)
    model = UNet(in_channels=3, out_channels=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(5):
        model.train()
        total = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss, _ = total_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch+1} loss {total / max(1, len(dl)):.4f}")

    Path("artifacts").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "artifacts/unet.pt")

if __name__ == "__main__":
    main()
