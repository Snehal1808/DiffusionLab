"""DDIM sampler for class-conditional models with classifier-free guidance."""
import torch


@torch.no_grad()
def sample_conditional_ddim(model, scheduler, labels, steps=50, guidance_scale=1.0, seed=42, device=None):
    model.eval()
    device = device or next(model.parameters()).device
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    batch = labels.shape[0]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn((batch, 1, 28, 28), generator=generator, device=device)
    times = torch.linspace(scheduler.timesteps - 1, 0, steps, device=device).long()
    times = torch.unique_consecutive(times)
    null_labels = torch.full_like(labels, model.null_class)
    for i, tt in enumerate(times):
        t = int(tt.item())
        tb = torch.full((batch,), t, device=device, dtype=torch.long)
        eps_uncond = model(x, tb, null_labels)
        eps_cond = model(x, tb, labels)
        eps = eps_uncond + float(guidance_scale) * (eps_cond - eps_uncond)
        alpha_bar = scheduler.alphas_cumprod[t]
        alpha_prev = scheduler.alphas_cumprod[int(times[i + 1].item())] if i < len(times) - 1 else torch.tensor(1.0, device=device)
        x0 = (x - torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha_bar)
        x0 = x0.clamp(-1, 1)
        x = torch.sqrt(alpha_prev) * x0 + torch.sqrt((1 - alpha_prev).clamp(min=0)) * eps
    return x
