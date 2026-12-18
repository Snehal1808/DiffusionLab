import torch

@torch.no_grad()
def sample_ddpm(model, scheduler, shape, device):
    model.eval()
    x = torch.randn(shape, device=device)
    for t in reversed(range(scheduler.timesteps)):
        x = scheduler.step(model, x, t)
    return x

@torch.no_grad()
def sample_ddim(model, scheduler, shape, device, steps=50, eta=0.0):
    """DDIM sampler with configurable inference steps (eta=0 is deterministic)."""
    model.eval()
    x = torch.randn(shape, device=device)
    times = torch.linspace(scheduler.timesteps - 1, 0, steps, device=device).long()
    times = torch.unique_consecutive(times)
    for i, t_tensor in enumerate(times):
        t = int(t_tensor.item())
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        eps = model(x, t_batch)
        alpha_bar = scheduler.alphas_cumprod[t]
        if i == len(times) - 1:
            alpha_prev = torch.tensor(1.0, device=device)
        else:
            alpha_prev = scheduler.alphas_cumprod[int(times[i + 1].item())]
        x0_pred = (x - torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha_bar)
        sigma = eta * torch.sqrt((((1 - alpha_prev) / (1 - alpha_bar)) *
                                  (1 - alpha_bar / alpha_prev)).clamp(min=0))
        direction = torch.sqrt((1 - alpha_prev - sigma**2).clamp(min=0)) * eps
        noise = torch.randn_like(x) if eta > 0 and i < len(times) - 1 else 0
        x = torch.sqrt(alpha_prev) * x0_pred + direction + sigma * noise
    return x
