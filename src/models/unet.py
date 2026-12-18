import math
import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        scale = math.log(10000) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -scale)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.norm(x).flatten(2).transpose(1, 2)
        z, _ = self.attn(z, z, z, need_weights=False)
        return x + z.transpose(1, 2).reshape(b, c, h, w)


class UNet(nn.Module):
    """Fashion-MNIST DDPM U-Net; module names match the original Colab checkpoint."""

    def __init__(self, in_channels=1, base_channels=64, time_emb_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.init = nn.Conv2d(in_channels, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, time_emb_dim)
        # Keep these names identical to the layers used in the training notebook.
        self.ds1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.down2 = ResBlock(c2, c2, time_emb_dim)
        self.ds2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.mid1 = ResBlock(c3, c3, time_emb_dim)
        self.attn = AttentionBlock(c3)
        self.mid2 = ResBlock(c3, c3, time_emb_dim)
        self.us2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.up2 = ResBlock(c2 * 2, c2, time_emb_dim)
        self.us1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.up1 = ResBlock(c1 * 2, c1, time_emb_dim)
        self.out = nn.Sequential(
            nn.GroupNorm(8, c1),
            nn.SiLU(),
            nn.Conv2d(c1, in_channels, 3, padding=1),
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        x1 = self.down1(self.init(x), t_emb)
        x2 = self.down2(self.ds1(x1), t_emb)
        h = self.ds2(x2)
        h = self.mid2(self.attn(self.mid1(h, t_emb)), t_emb)
        h = self.up2(torch.cat([self.us2(h), x2], dim=1), t_emb)
        h = self.up1(torch.cat([self.us1(h), x1], dim=1), t_emb)
        return self.out(h)


class UpsampleConv(nn.Module):
    """Nearest-neighbor upsampling followed by a 3x3 convolution."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(self.upsample(x))


class UNetUpsampleConv(nn.Module):
    """
    Experimental Fashion-MNIST DDPM U-Net.
    Replaces transposed convolutions with nearest-neighbor + 3x3 convolution
    to test whether checkerboard artifacts are reduced. This is a new
    architecture and must be trained from scratch; legacy checkpoints use UNet.
    """
    architecture_name = "upsample_conv_v1"

    def __init__(self, in_channels=1, base_channels=64, time_emb_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.init = nn.Conv2d(in_channels, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, time_emb_dim)
        self.ds1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.down2 = ResBlock(c2, c2, time_emb_dim)
        self.ds2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.mid1 = ResBlock(c3, c3, time_emb_dim)
        self.attn = AttentionBlock(c3)
        self.mid2 = ResBlock(c3, c3, time_emb_dim)
        self.us2 = UpsampleConv(c3, c2)
        self.up2 = ResBlock(c2 * 2, c2, time_emb_dim)
        self.us1 = UpsampleConv(c2, c1)
        self.up1 = ResBlock(c1 * 2, c1, time_emb_dim)
        self.out = nn.Sequential(
            nn.GroupNorm(8, c1),
            nn.SiLU(),
            nn.Conv2d(c1, in_channels, 3, padding=1),
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        x1 = self.down1(self.init(x), t_emb)
        x2 = self.down2(self.ds1(x1), t_emb)
        h = self.ds2(x2)
        h = self.mid2(self.attn(self.mid1(h, t_emb)), t_emb)
        h = self.up2(torch.cat([self.us2(h), x2], dim=1), t_emb)
        h = self.up1(torch.cat([self.us1(h), x1], dim=1), t_emb)
        return self.out(h)
