import argparse, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from src.models.unet import UNet
from src.diffusion.noise_scheduler import NoiseScheduler
from src.diffusion.samplers import sample_ddim

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    ds = datasets.FashionMNIST("./data", train=True, download=True, transform=tfm)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    pin_memory=(device.type == "cuda"), drop_last=True)
    model = UNet(base_channels=args.base_channels).to(device)
    scheduler = NoiseScheduler(args.timesteps, args.schedule).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    os.makedirs(args.out, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        bar = tqdm(dl, desc=f"Epoch {epoch}/{args.epochs}")
        for x, _ in bar:
            x = x.to(device)
            t = torch.randint(0, scheduler.timesteps, (x.size(0),), device=device)
            x_noisy, noise = scheduler.add_noise(x, t)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                pred = model(x_noisy, t)
                loss = F.mse_loss(pred, noise)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            losses.append(loss.item()); bar.set_postfix(loss=f"{np.mean(losses):.4f}")
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": epoch, "loss": float(np.mean(losses)),
                      "config": vars(args)}
        torch.save(checkpoint, os.path.join(args.out, "latest.pt"))
        if epoch % 5 == 0 or epoch == args.epochs:
            torch.save(checkpoint, os.path.join(args.out, f"ddpm_epoch_{epoch}.pt"))
        print(f"Epoch {epoch}: mean MSE={np.mean(losses):.6f}")

if __name__ == "__main__":
    main()
