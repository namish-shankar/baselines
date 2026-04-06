# dataset_loader.py

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def load_dataset(name, batch_size=64):
    name = name.upper()

    if name == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        train_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )
        val_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )

        input_dim = 28 * 28

    elif name == "CIFAR10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5))
        ])

        train_dataset = datasets.CIFAR10(
            root="./data", train=True, download=True, transform=transform
        )
        val_dataset = datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform
        )

        input_dim = 32 * 32 * 3

    elif name == "CIFAR100":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                                 (0.2675, 0.2565, 0.2761))
        ])

        train_dataset = datasets.CIFAR100(
            root="./data", train=True, download=True, transform=transform
        )
        val_dataset = datasets.CIFAR100(
            root="./data", train=False, download=True, transform=transform
        )

        input_dim = 32 * 32 * 3

    else:
        raise ValueError(f"Unsupported dataset: {name}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    return train_loader, val_loader, input_dim