import math
import torch
import torch.nn.functional as F

def psnr(pred, target, eps=1e-8):
    mse = F.mse_loss(pred, target).item()
    return 10 * math.log10(1.0 / (mse + eps))

def ssim_simple(pred, target):
    mu_x = pred.mean()
    mu_y = target.mean()
    sigma_x = pred.var()
    sigma_y = target.var()
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) /
                 ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2) + 1e-8))

def sam(pred, target):
    p = pred.flatten(1)
    t = target.flatten(1)
    dot = (p * t).sum(1)
    np = torch.norm(p, dim=1)
    nt = torch.norm(t, dim=1)
    ang = torch.acos(torch.clamp(dot / (np * nt + 1e-8), -1 + 1e-7, 1 - 1e-7))
    return float(torch.rad2deg(ang).mean().item())
