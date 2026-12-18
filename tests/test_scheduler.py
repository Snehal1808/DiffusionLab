import torch
from src.diffusion.noise_scheduler import NoiseScheduler

def test_add_noise_shape_and_finiteness():
    scheduler = NoiseScheduler(timesteps=100)
    x = torch.randn(4, 1, 28, 28)
    t = torch.tensor([0, 10, 50, 99])
    noisy, noise = scheduler.add_noise(x, t)
    assert noisy.shape == x.shape
    assert noise.shape == x.shape
    assert torch.isfinite(noisy).all()
