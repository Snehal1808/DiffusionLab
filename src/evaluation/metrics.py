"""Optional FID/KID evaluation helpers. Requires torchmetrics[image] and torch-fidelity."""
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

def evaluate_fid_kid(real_uint8, fake_uint8, device="cuda"):
    """Inputs must be NCHW RGB uint8 tensors in [0,255]; use consistent preprocessing."""
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid = KernelInceptionDistance(subset_size=min(50, real_uint8.shape[0])).to(device)
    fid.update(real_uint8.to(device), real=True)
    fid.update(fake_uint8.to(device), real=False)
    kid.update(real_uint8.to(device), real=True)
    kid.update(fake_uint8.to(device), real=False)
    return {"fid": float(fid.compute().cpu()), "kid_mean": float(kid.compute()[0].cpu()),
            "kid_std": float(kid.compute()[1].cpu())}
