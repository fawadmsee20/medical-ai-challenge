"""
Data pipeline for PneumoniaMNIST dataset.
Handles loading, preprocessing, augmentation, and DataLoader creation.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import medmnist
from medmnist import PneumoniaMNIST


# ─── ImageNet normalization stats (used for pretrained models) ────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# PneumoniaMNIST class names
CLASS_NAMES = ["Normal", "Pneumonia"]


def _to_rgb_pil(img):
    """Convert any PIL image to RGB mode (safe for ToTensor)."""
    return img.convert("RGB")


def get_transforms(split: str, image_size: int = 224) -> transforms.Compose:
    """
    Return torchvision transforms for the given split.

    Training  : resize → random augmentations → tensor → normalize
    Val / Test: resize → tensor → normalize

    Note: We convert to RGB via _to_rgb_pil before ToTensor to avoid
    a numpy 2.x / torchvision incompatibility with L-mode PIL images.
    """
    to_rgb = transforms.Lambda(_to_rgb_pil)
    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            to_rgb,
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            to_rgb,
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class PneumoniaDataset(Dataset):
    """
    Thin wrapper around MedMNIST PneumoniaMNIST.

    Parameters
    ----------
    split : 'train' | 'val' | 'test'
    transform : optional callable applied to each PIL image
    download : whether to download the dataset if not cached
    root : cache directory (defaults to ~/.medmnist)
    """

    def __init__(self, split: str, transform=None, download: bool = True, root: str = None):
        kwargs = dict(split=split, download=download, as_rgb=False)
        if root is not None:
            kwargs["root"] = root
        self.dataset   = PneumoniaMNIST(**kwargs)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        img, label = self.dataset[idx]
        # img is a PIL Image (L mode) from MedMNIST
        if self.transform:
            img = self.transform(img)
        label = int(label[0])          # shape (1,) → scalar
        return img, label


def get_dataloaders(
    image_size: int = 224,
    batch_size: int = 64,
    num_workers: int = 2,
    root: str = None,
):
    """
    Build and return (train_loader, val_loader, test_loader).
    """
    loaders = {}
    for split in ("train", "val", "test"):
        dataset = PneumoniaDataset(
            split=split,
            transform=get_transforms(split, image_size),
            root=root,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
        print(f"  [{split:5s}] {len(dataset):>5d} samples")

    return loaders["train"], loaders["val"], loaders["test"]


def get_raw_arrays(root: str = None):
    """
    Return (images, labels) numpy arrays for each split (for embedding extraction etc.).
    Images are uint8 (H, W) grayscale in [0, 255].
    """
    arrays = {}
    for split in ("train", "val", "test"):
        kwargs = dict(split=split, download=True, as_rgb=False)
        if root is not None:
            kwargs["root"] = root
        ds = PneumoniaMNIST(**kwargs)
        imgs   = np.array([np.array(img) for img, _ in ds])  # (N, 28, 28)
        labels = np.array([int(lbl[0]) for _, lbl in ds])
        arrays[split] = (imgs, labels)
        print(f"  [{split:5s}] images={imgs.shape}  labels={labels.shape}")
    return arrays


if __name__ == "__main__":
    print("Loading PneumoniaMNIST …")
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32)
    imgs, labels = next(iter(train_loader))
    print(f"Batch shape: {imgs.shape}, labels: {labels.shape}")
    print(f"Label distribution in batch: Normal={int((labels==0).sum())}  Pneumonia={int((labels==1).sum())}")
