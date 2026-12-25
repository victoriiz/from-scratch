import matplotlib.pyplot as plt
from cifar10.utils import load_run

def compare_runs(run_names):
    fig, axes = plt.subplots(2, 2, figsize=(12,8))

    metrics = [
        ("train_loss", "Training Loss"),
        ("val_loss", "Validation Loss"),
        ("train_acc", "Training Accuracy"),
        ("val_acc", "Validation Accuracy"),
    ]

    for ax, (metric, title) in zip(axes.flat, metrics):
        for run_name in run_names:
            run = load_run(run_name)
            values = run["history"][metric]
            epochs = range(1, len(values)+1)

            ax.plot(epochs, values, label=run_name)

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    compare_runs([
        "001_baseline",
        "002_weight_decay",
        "003_dropout",
        "004_performance_baseline",
        "005_gpu_accumulation"
    ])