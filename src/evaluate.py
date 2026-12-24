import argparse
import csv
import time
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from models import ResidualSuperResolution
from diffusion import ResidualDiffusionUNet
from metrics import psnr, ssim

try:
    import lpips
    LPIPS_AVAILABLE = True
except Exception:
    LPIPS_AVAILABLE = False


def load_image(path: Path, scale: int):
    hr = Image.open(path).convert("RGB")
    width = (hr.width // scale) * scale
    height = (hr.height // scale) * scale
    hr = hr.resize((width, height), Image.Resampling.BICUBIC)
    lr = hr.resize((width // scale, height // scale), Image.Resampling.BICUBIC)
    hr_tensor = TF.to_tensor(hr)
    lr_tensor = TF.to_tensor(lr)
    return hr_tensor, lr_tensor


@torch.no_grad()
def diffusion_sample(model, lr, steps: int = 20, device=None):
    model.eval()
    hr_size = (lr.shape[-2] * 2, lr.shape[-1] * 2)
    # scale 2 and scale 4 are handled explicitly by the checkpointed model's LR size.
    if lr.shape[-2] * model.scale != hr_size[0]:
        hr_size = (lr.shape[-2] * model.scale, lr.shape[-1] * model.scale)
    image = torch.randn((lr.shape[0], 3, hr_size[0], hr_size[1]), device=device)
    schedule = torch.linspace(1e-4, 0.02, 1000, device=device)
    alphas = 1.0 - schedule
    alpha_cum = torch.cumprod(alphas, dim=0)
    timesteps = torch.linspace(999, 0, steps, device=device).long()
    for i, timestep in enumerate(timesteps):
        t = timestep.repeat(lr.shape[0])
        noise = model(image, lr, t)
        ac = alpha_cum[t].view(-1, 1, 1, 1)
        beta = schedule[t].view(-1, 1, 1, 1)
        image = (1.0 / torch.sqrt(1.0 - beta)) * (
            image - beta / torch.sqrt(1.0 - ac) * noise
        )
        if i < len(timesteps) - 1:
            image = image + torch.sqrt(beta) * torch.randn_like(image)
    return image.clamp(0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, choices=[2, 4], default=2)
    parser.add_argument("--data-dir", default="data/DIV2K")
    parser.add_argument("--checkpoints-dir", default="results/checkpoints")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dirs = [Path(args.data_dir) / "Set5", Path(args.data_dir) / "Set14",
                 Path(args.data_dir) / "DIV2K_valid_HR"]
    test_files = []
    for directory in test_dirs:
        if directory.exists():
            test_files += sorted(p for p in directory.iterdir()
                                 if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not test_files:
        raise FileNotFoundError("Aucune image Set5, Set14 ou validation trouvee")

    lpips_fn = lpips.LPIPS(net="alex").to(device) if LPIPS_AVAILABLE else None
    methods = {"bicubic": None}
    for method in ["residual", "gan"]:
        checkpoint = Path(args.checkpoints_dir) / f"{method}_x{args.scale}.pt"
        if checkpoint.exists():
            model = ResidualSuperResolution(args.scale).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()
            methods[method] = model

    diffusion_checkpoint = Path(args.checkpoints_dir) / f"diffusion_x{args.scale}.pt"
    if diffusion_checkpoint.exists():
        saved = torch.load(diffusion_checkpoint, map_location=device)
        diffusion_model = ResidualDiffusionUNet(scale=args.scale).to(device)
        diffusion_model.load_state_dict(saved["model"])
        diffusion_model.eval()
        methods["diffusion"] = diffusion_model

    rows = []
    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in test_files:
        hr, lr = load_image(image_path, args.scale)
        lr_b = lr.unsqueeze(0).to(device)
        hr_b = hr.unsqueeze(0).to(device)
        bicubic = torch.nn.functional.interpolate(
            lr_b, size=hr_b.shape[-2:], mode="bicubic", align_corners=False
        ).clamp(0, 1)
        outputs = {"bicubic": bicubic}
        with torch.no_grad():
            for name, model in methods.items():
                if model is not None:
                    if name == "diffusion":
                        outputs[name] = diffusion_sample(model, lr_b, 20, device)
                    else:
                        outputs[name] = model(lr_b).clamp(0, 1)

        for name, pred in outputs.items():
            start = time.perf_counter()
            pred_cpu = pred.squeeze(0).cpu()
            elapsed = (time.perf_counter() - start) * 1000
            lpips_value = ""
            if lpips_fn is not None:
                lpips_value = lpips_fn(pred.to(device) * 2 - 1,
                                       hr_b * 2 - 1).item()
            rows.append({
                "image": image_path.name,
                "method": name,
                "scale": args.scale,
                "PSNR": round(psnr(pred_cpu, hr), 4),
                "SSIM": round(ssim(pred_cpu, hr), 4),
                "LPIPS": "" if lpips_value == "" else round(lpips_value, 4),
                "inference_ms": round(elapsed, 4),
            })

    csv_path = output_dir / f"metrics_x{args.scale}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Rapport enregistré: {csv_path}")


if __name__ == "__main__":
    main()
