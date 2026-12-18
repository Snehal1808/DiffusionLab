"""Class-conditional Fashion-MNIST U-Net with classifier-free guidance support."""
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
        freq = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000) / max(half - 1, 1)))
        emb = t.float()[:, None] * freq[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=1)
        return F.pad(emb, (0, self.dim % 2))


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.norm(x).flatten(2).transpose(1, 2)
        z, _ = self.attn(z, z, z, need_weights=False)
        return x + z.transpose(1, 2).reshape(b, c, h, w)


class ConditionalUNet(nn.Module):
    """Unconditional label index 10 is reserved as the null class for CFG."""
    architecture_name = "fashion_conditional_unet_v1"
    num_classes = 10

    def __init__(self, in_channels=1, base_channels=64, time_emb_dim=256, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.null_class = num_classes
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )
        self.class_embedding = nn.Embedding(num_classes + 1, time_emb_dim)
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.init = nn.Conv2d(in_channels, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, time_emb_dim)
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
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, in_channels, 3, padding=1))

    def forward(self, x, t, labels):
        if labels is None:
            labels = torch.full((x.shape[0],), self.null_class, device=x.device, dtype=torch.long)
        temb = self.time_mlp(t) + self.class_embedding(labels)
        x1 = self.down1(self.init(x), temb)
        x2 = self.down2(self.ds1(x1), temb)
        h = self.ds2(x2)
        h = self.mid2(self.attn(self.mid1(h, temb)), temb)
        h = self.up2(torch.cat([self.us2(h), x2], dim=1), temb)
        h = self.up1(torch.cat([self.us1(h), x1], dim=1), temb)
        return self.out(h)
