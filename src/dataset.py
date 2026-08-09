import torch

from torchvision.transforms import ToTensor
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent

DATA_DIR = PROJECT_ROOT / "data"

SPLITS_DIR = DATA_DIR / "splits"

print(f"Project root: {PROJECT_ROOT}")
print(f"Data directory: {DATA_DIR}")
print(f"Splits directory: {SPLITS_DIR}")

class SuperResolutionDataset(Dataset):

    def __init__(self, lr_dir, hr_dir):

        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)

        self.lr_images = sorted(
            self.lr_dir.glob("*.jpg")
        )

    def __len__(self):
        return len(self.lr_images)

    def __getitem__(self, index):

        lr_path = self.lr_images[index]

        hr_path = (
            self.hr_dir /
            f"{lr_path.stem}.jpg"
        )

        lr = Image.open(lr_path).convert("RGB")
        hr = Image.open(hr_path).convert("RGB")

        lr = ToTensor()(lr)
        hr = ToTensor()(hr)    
        return lr, hr