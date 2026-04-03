from torchvision import datasets
from torch.utils.data import DataLoader

from utils.transforms import get_train_transforms, get_val_test_transforms


def get_dataloaders(data_dir, batch_size=32):

    # -------- TRAIN (AUGMENTED) --------
    train_dataset = datasets.ImageFolder(
        root="data/lung_cancer_dataset_aug/train",
        transform=get_train_transforms()
    )

    # -------- VALIDATION (ORIGINAL) --------
    val_dataset = datasets.ImageFolder(
        root="data/lung_cancer_dataset/val",
        transform=get_val_test_transforms()
    )

    # -------- TEST (ORIGINAL) --------
    test_dataset = datasets.ImageFolder(
        root="data/lung_cancer_dataset/test",
        transform=get_val_test_transforms()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True   # ✅ IMPORTANT (no sampler now)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
