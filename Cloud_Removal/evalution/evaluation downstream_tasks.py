import torch

def ndvi(red, nir):
    return (nir - red) / (nir + red + 1e-8)

def land_cover_proxy(image):
    return float(image.mean().item())

def change_score(a, b):
    return float(torch.mean(torch.abs(a - b)).item())
