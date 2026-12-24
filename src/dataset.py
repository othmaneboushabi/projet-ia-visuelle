from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class SRDataset(Dataset):
    def __init__(self, hr_dir: str, scale: int = 2, patch_size: int = 128,
                 augment: bool = True):
        self.hr_dir = Path(hr_dir)
        self.scale = scale
        self.patch_size = patch_size
        self.augment = augment
        self.files = sorted(
            p for p in self.hr_dir.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not self.files:
            raise FileNotFoundError(f"Aucune image trouvee dans {hr_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        hr = Image.open(self.files[index]).convert("RGB")
        if self.augment:
            if hr.width < self.patch_size or hr.height < self.patch_size:
                hr = hr.resize((max(hr.width, self.patch_size), max(hr.height, self.patch_size)))
            i = random.randint(0, hr.width - self.patch_size)
            j = random.randint(0, hr.height - self.patch_size)
            hr = TF.crop(hr, j, i, self.patch_size, self.patch_size)
            if random.random() < 0.5:
                hr = TF.hflip(hr)
            if random.random() < 0.5:
                hr = TF.vflip(hr)

        hr = TF.to_tensor(hr)
        lr = TF.resize(hr, [max(1, self.patch_size // self.scale),
                            max(1, self.patch_size // self.scale)],
                       interpolation=TF.InterpolationMode.BICUBIC, antialias=True)
        return lr, hr
