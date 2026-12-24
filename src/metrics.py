import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.clamp(0, 1).detach().cpu().numpy()
    t = target.clamp(0, 1).detach().cpu().numpy()
    return peak_signal_noise_ratio(t, p, data_range=1.0)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.clamp(0, 1).detach().cpu().numpy().transpose(1, 2, 0)
    t = target.clamp(0, 1).detach().cpu().numpy().transpose(1, 2, 0)
    return structural_similarity(t, p, data_range=1.0, channel_axis=-1)
