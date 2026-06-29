import torch
import torch.nn as nn
import torch.nn.functional as F

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        return F.l1_loss(pred, target)

def spectral_loss(pred, target):
    return F.mse_loss(pred, target)

def adversarial_loss(pred_logits, is_real=True):
    labels = torch.ones_like(pred_logits) if is_real else torch.zeros_like(pred_logits)
    return F.binary_cross_entropy_with_logits(pred_logits, labels)

def total_loss(pred, target, w_l1=1.0, w_per=0.1, w_spec=0.2):
    l1 = F.l1_loss(pred, target)
    per = F.mse_loss(pred, target)
    spec = spectral_loss(pred, target)
    loss = w_l1 * l1 + w_per * per + w_spec * spec
    return loss, {
        "l1": l1.item(),
        "perceptual": per.item(),
        "spectral": spec.item(),
    }
