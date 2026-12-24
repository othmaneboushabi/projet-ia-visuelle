import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import SRDataset
from models import ResidualSuperResolution, PatchDiscriminator
from diffusion import ResidualDiffusionUNet


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_residual(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dir = Path(args.data_dir) / "DIV2K_train_HR"
    val_dir = Path(args.data_dir) / "DIV2K_valid_HR"
    train_set = SRDataset(str(train_dir), args.scale, args.patch_size, True)
    val_set = SRDataset(str(val_dir), args.scale, args.patch_size, False)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=2)

    model = ResidualSuperResolution(args.scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        start = time.time()
        for lr, hr in train_loader:
            lr, hr = lr.to(device), hr.to(device)
            optimizer.zero_grad()
            pred = model(lr)
            loss = criterion(pred, hr)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        row = {"epoch": epoch + 1, "train_l1": sum(losses) / len(losses),
               "seconds": round(time.time() - start, 2)}
        history.append(row)
        print(f"[{args.method}] epoch {epoch + 1}/{args.epochs} - {row}")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / f"{args.method}_x{args.scale}.pt")
    (output / f"{args.method}_history.json").write_text(json.dumps(history, indent=2))


def train_gan(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = SRDataset(str(Path(args.data_dir) / "DIV2K_train_HR"),
                          args.scale, args.patch_size, True)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=2)
    generator = ResidualSuperResolution(args.scale).to(device)
    discriminator = PatchDiscriminator().to(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=args.lr)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)
    criterion_l1 = nn.L1Loss()
    criterion_gan = nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(args.epochs):
        losses_g, losses_d = [], []
        for lr, hr in train_loader:
            lr, hr = lr.to(device), hr.to(device)
            fake = generator(lr)
            optimizer_d.zero_grad()
            real_score = discriminator(lr, hr)
            fake_score = discriminator(lr, fake.detach())
            ones = torch.ones_like(real_score)
            zeros = torch.zeros_like(fake_score)
            loss_d = criterion_gan(real_score, ones) + criterion_gan(fake_score, zeros)
            loss_d.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()
            fake_score = discriminator(lr, fake)
            loss_g = 0.01 * criterion_gan(fake_score, ones) + criterion_l1(fake, hr)
            loss_g.backward()
            optimizer_g.step()
            losses_g.append(loss_g.item())
            losses_d.append(loss_d.item())
        row = {"epoch": epoch + 1, "train_l1_gan": sum(losses_g) / len(losses_g),
               "train_discriminator": sum(losses_d) / len(losses_d)}
        history.append(row)
        print(f"[gan] epoch {epoch + 1}/{args.epochs} - {row}")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), output / f"gan_x{args.scale}.pt")
    (output / "gan_history.json").write_text(json.dumps(history, indent=2))


def train_diffusion(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = SRDataset(str(Path(args.data_dir) / "DIV2K_train_HR"),
                          args.scale, args.patch_size, True)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=2)
    model = ResidualDiffusionUNet(scale=args.scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = 1000
    betas = torch.linspace(1e-4, 0.02, steps, device=device)
    alphas = 1.0 - betas
    alpha_cum = torch.cumprod(alphas, dim=0)
    history = []
    for epoch in range(args.epochs):
        losses = []
        for lr, hr in train_loader:
            lr, hr = lr.to(device), hr.to(device)
            t = torch.randint(0, steps, (hr.shape[0],), device=device)
            noise = torch.randn_like(hr)
            sqrt_ac = alpha_cum[t].sqrt().view(-1, 1, 1, 1)
            sqrt_one = (1 - alpha_cum[t]).sqrt().view(-1, 1, 1, 1)
            noisy = sqrt_ac * hr + sqrt_one * noise
            prediction = model(noisy, lr, t)
            loss = nn.functional.mse_loss(prediction, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        row = {"epoch": epoch + 1, "train_noise_mse": sum(losses) / len(losses)}
        history.append(row)
        print(f"[diffusion] epoch {epoch + 1}/{args.epochs} - {row}")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "steps": steps}, output / f"diffusion_x{args.scale}.pt")
    (output / "diffusion_history.json").write_text(json.dumps(history, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["residual", "gan", "diffusion"], default="residual")
    parser.add_argument("--scale", type=int, choices=[2, 4], default=2)
    parser.add_argument("--data-dir", default="data/DIV2K")
    parser.add_argument("--output-dir", default="results/checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    if args.method == "residual":
        train_residual(args)
    elif args.method == "gan":
        train_gan(args)
    else:
        train_diffusion(args)


if __name__ == "__main__":
    main()
