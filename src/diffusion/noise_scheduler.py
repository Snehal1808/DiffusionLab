import torch
import math

class NoiseScheduler:
    """Precomputes DDPM coefficients for a linear or cosine beta schedule."""
    def __init__(self, timesteps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02, device=None):
        self.timesteps = int(timesteps)
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.timesteps, dtype=torch.float32)
        elif schedule == "cosine":
            steps = self.timesteps + 1
            x = torch.linspace(0, self.timesteps, steps, dtype=torch.float64)
            s = 0.008
            alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = betas.clamp(1e-5, 0.999).float()
        else:
            raise ValueError("schedule must be 'linear' or 'cosine'")
        self.betas = betas.to(device) if device else betas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1.0 - torch.cat([
            torch.ones(1, device=self.betas.device), self.alphas_cumprod[:-1]
        ])) / (1.0 - self.alphas_cumprod)

    def to(self, device):
        for name in ("betas", "alphas", "alphas_cumprod", "sqrt_alphas_cumprod",
                     "sqrt_one_minus_alphas_cumprod", "sqrt_recip_alphas", "posterior_variance"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def add_noise(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        b = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return a * x0 + b * noise, noise

    @torch.no_grad()
    def step(self, model, x_t, t):
        """One ancestral DDPM reverse step. t is an integer timestep."""
        batch_t = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        predicted_noise = model(x_t, batch_t)
        beta_t = self.betas[t]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t]
        sqrt_recip_alpha = self.sqrt_recip_alphas[t]
        mean = sqrt_recip_alpha * (x_t - beta_t / sqrt_one_minus * predicted_noise)
        if t == 0:
            return mean
        return mean + torch.sqrt(self.posterior_variance[t].clamp(min=1e-20)) * torch.randn_like(x_t)
