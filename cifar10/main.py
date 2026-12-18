import torch
import torch.nn as nn
from model import SmallCNN

from cifar10.data import make_loaders
from cifar10.model import SmallCNN
from cifar10.train import train_one_epoch, evaluate

def get_device():
    """ prioritizes CUDA, then MPS, then falls back to CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backend.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def main():
    torch.manual_seed(0)

    device = get_device()
    print(f"using device: {device}")

    train_loader, val_loader, test_loader = make_loaders(
        batch_size=64,
        seed=0
    )
    # we ordinarily move the model ONCE, while transferring each batch as we retrieve it.
    # this (communication and data movement between devices) can become a performance bottleneck
    model = SmallCNN.to(device)
    loss_fn = nn.CrossEntropyLoss()

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {num_params:,}")

if __name__ == "__main__":
    main()

    