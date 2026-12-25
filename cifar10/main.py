# device selection, optimizer, experiment runner, checkpoint, timing
import torch
import torch.nn as nn

from cifar10.data import make_loaders
from cifar10.model import SmallCNN
from cifar10.train import train_one_epoch, evaluate
from cifar10.utils import save_run, synchronize

from time import perf_counter
from statistics import median
import copy

def get_device():
    """ prioritizes CUDA, then MPS, then falls back to CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def check(train_loader, device, model, loss_fn):
    """ inspect model outputs and gradient propagation """
    # forward pass 
    images, labels = next(iter(train_loader))

    images = images.to(device)
    labels = labels.to(device)

    logits = model(images)
    loss = loss_fn(logits, labels)

    print("input shape:", images.shape)
    print("label shape:", labels.shape)
    print("output shape:", logits.shape)
    print("loss:", loss.item()) # running this gives us a useful reference. expect -log(1/10) = 2.30

    # inspect gradient propagation--specifically, we're looking at the gradient norm to see if there are vanishing or exploding grads
    model.zero_grad()
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            print(name, param.grad.norm().item())
        else:
            print(name, "No gradient")

config = {
    "run_name": "005_gpu_accumulation",
    "model": "SmallCNN",
    "seed": 0,
    "batch_size": 64,
    "epochs": 10,
    "optimizer": "SGD",
    "lr": 0.01,
    "momentum": 0.9,
    "dropout": 0.0,
    "weight_decay": 0.0,
}

def main():
    torch.manual_seed(config["seed"])

    device = get_device()
    print(f"using device: {device}")

    train_loader, val_loader, test_loader = make_loaders(
        batch_size=config['batch_size'],
        seed=config['seed']
    )
    # we ordinarily move the model ONCE, while transferring each batch as we retrieve it.
    # this (communication and data movement between devices) can become a performance bottleneck
    model = SmallCNN(
        dropout=config["dropout"]
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {num_params:,}")

    # optimizer: SGD with momentum
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']  # for pytorch SGD, this adds lambda * theta to the gradient before the momentum calc. and parameter update
    )

    EPOCHS = config['epochs']

    best_val_acc = -float("inf")
    best_state = None
    best_epoch = None

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "epoch_time": [],
        "train_time": [],
        "val_time": [],
        "thoroughput": [],
        "batch_time_ms": []
    }

    for epoch in range(EPOCHS):
        synchronize(device)
        start = perf_counter()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device
        )

        synchronize(device)
        train_time = perf_counter() - start
        start = perf_counter()

        val_loss, val_acc = evaluate(
            model, val_loader, loss_fn, device
        )

        synchronize(device)
        val_time = perf_counter() - start

        elapsed = train_time + val_time
        throughput = len(train_loader.dataset) / train_time
        batch_time_ms = 1000 * train_time / len(train_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(elapsed)
        history["train_time"].append(train_time)
        history["val_time"].append(val_time)
        history["throughput"].append(throughput)
        history["batch_time_ms"].append(batch_time_ms)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1

        print(
            f"Epoch {epoch+1:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_acc:.2%} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_acc:.2%} | "
            f"Epoch time: {elapsed:.2f}s"
        )

        print(
            f"Train time: {train_time:.3f}s | "
            f"Val time: {val_time:.3f}s | "
            f"Throughput: {throughput:.1f} images/s | "
            f"Batch time: {batch_time_ms:.2f} ms"
        )

    model.load_state_dict(best_state)

    summary = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "min_val_loss": min(history["val_loss"]),
        "val_loss_at_best_acc": history["val_loss"][best_epoch-1],
        "total_time": sum(history['epoch_time']),
        "num_params": num_params,
        "median_train_time": median(history["train_time"][1:]),
        "median_val_time": median(history["val_time"][1:]),
        "median_throughput": median(history["throughput"][1:]),
        "median_batch_time_ms": median(history["batch_time_ms"][1:]),
    }

    save_run(
        run_name=config["run_name"],
        config=config,
        history=history,
        summary=summary,
    )
    
if __name__ == "__main__":
    main()

    