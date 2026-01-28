"""Dataset loading and management utilities."""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from .transforms import get_train_transforms, get_val_transforms


def create_dataloaders(data_dir, batch_size=32, num_workers=4, pin_memory=True):
    """
    Create train, validation, and test dataloaders.

    Expected directory structure:
        data_dir/
        ├── train/
        │   ├── human/
        │   └── no_human/
        ├── val/
        │   ├── human/
        │   └── no_human/
        └── test/
            ├── human/
            └── no_human/

    Args:
        data_dir (str): Root directory containing train/val/test folders
        batch_size (int): Batch size for dataloaders
        num_workers (int): Number of worker processes for data loading
        pin_memory (bool): Whether to pin memory for faster GPU transfer

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names)
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    # Get transforms
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()

    # Create datasets
    train_dataset = None
    val_dataset = None
    test_dataset = None
    class_names = None

    if os.path.exists(train_dir):
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
        class_names = train_dataset.classes
        print(f"Train dataset: {len(train_dataset)} images")

    if os.path.exists(val_dir):
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
        if class_names is None:
            class_names = val_dataset.classes
        print(f"Validation dataset: {len(val_dataset)} images")

    if os.path.exists(test_dir):
        test_dataset = datasets.ImageFolder(test_dir, transform=val_transforms)
        if class_names is None:
            class_names = test_dataset.classes
        print(f"Test dataset: {len(test_dataset)} images")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    ) if train_dataset else None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    ) if val_dataset else None

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    ) if test_dataset else None

    print(f"Class names: {class_names}")

    return train_loader, val_loader, test_loader, class_names


def get_class_weights(dataset):
    """
    Calculate class weights for handling class imbalance.

    Args:
        dataset: PyTorch dataset with targets attribute

    Returns:
        torch.Tensor: Class weights for loss function
    """
    if dataset is None:
        return None

    # Count samples per class
    targets = dataset.targets
    class_counts = torch.bincount(torch.tensor(targets))

    # Calculate weights (inverse frequency)
    total_samples = len(targets)
    class_weights = total_samples / (len(class_counts) * class_counts.float())

    print(f"Class counts: {class_counts.tolist()}")
    print(f"Class weights: {class_weights.tolist()}")

    return class_weights


def get_dataset_statistics(dataloader):
    """
    Calculate mean and std of dataset for normalization.

    Args:
        dataloader: PyTorch DataLoader

    Returns:
        tuple: (mean, std) for each channel
    """
    if dataloader is None:
        return None, None

    mean = 0.0
    std = 0.0
    total_images = 0

    for images, _ in dataloader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_samples

    mean /= total_images
    std /= total_images

    return mean, std


if __name__ == "__main__":
    # Test dataset loading
    data_dir = "data"
    if os.path.exists(data_dir):
        train_loader, val_loader, test_loader, class_names = create_dataloaders(
            data_dir, batch_size=4, num_workers=0
        )

        if train_loader:
            images, labels = next(iter(train_loader))
            print(f"\nSample batch:")
            print(f"Images shape: {images.shape}")
            print(f"Labels shape: {labels.shape}")
            print(f"Labels: {labels}")
    else:
        print(f"Data directory '{data_dir}' not found")
