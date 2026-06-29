from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

def compare(inp, pred, gt, out="artifacts/comparison.png"):
    imgs = [Image.open(p).convert("RGB") for p in [inp, pred, gt]]
    titles = ["Input", "Pred", "GT"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, t in zip(axs, imgs, titles):
        ax.imshow(img)
        ax.set_title(t)
        ax.axis("off")
    Path("artifacts").mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    return out
