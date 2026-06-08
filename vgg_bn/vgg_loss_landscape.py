import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Subset
from tqdm import tqdm
from vgg_models import VGGA, VGGABatchNorm


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_train_loader(batch_size=128, subset_size=10000):
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    trainset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    if subset_size is not None:
        indices = list(range(subset_size))
        trainset = Subset(trainset, indices)

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    return trainloader


def train_and_record_losses(model_class, lr, trainloader, device, epochs=5):
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    losses = []

    model.train()

    for epoch in range(1, epochs + 1):
        for images, labels in tqdm(trainloader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

    return losses


def collect_loss_curves(model_class, model_name, learning_rates, trainloader, device, epochs=5):
    all_losses = {}

    for lr in learning_rates:
        print("=" * 80)
        print(f"Training {model_name} with lr={lr}")
        print("=" * 80)

        losses = train_and_record_losses(
            model_class=model_class,
            lr=lr,
            trainloader=trainloader,
            device=device,
            epochs=epochs
        )

        lr_name = str(lr).replace(".", "p").replace("-", "m")
        all_losses[lr_name] = losses

        df = pd.DataFrame({
            "step": list(range(1, len(losses) + 1)),
            "loss": losses
        })
        df.to_csv(f"results/{model_name}_lr_{lr_name}_losses.csv", index=False)

    return all_losses


def compute_min_max_curves(all_losses):
    min_len = min(len(v) for v in all_losses.values())

    loss_matrix = []
    for losses in all_losses.values():
        loss_matrix.append(losses[:min_len])

    loss_matrix = np.array(loss_matrix)

    min_curve = loss_matrix.min(axis=0)
    max_curve = loss_matrix.max(axis=0)
    mean_curve = loss_matrix.mean(axis=0)
    steps = np.arange(1, min_len + 1)

    return steps, min_curve, max_curve, mean_curve


def plot_single_landscape(steps, min_curve, max_curve, mean_curve, title, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(steps, mean_curve, label="Mean Loss")
    plt.plot(steps, max_curve, label="Max Loss")
    plt.plot(steps, min_curve, label="Min Loss")
    plt.fill_between(steps, min_curve, max_curve, alpha=0.3)
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_compare(steps1, min1, max1, mean1, steps2, min2, max2, mean2):
    min_len = min(len(steps1), len(steps2))

    steps = steps1[:min_len]

    min1 = min1[:min_len]
    max1 = max1[:min_len]
    mean1 = mean1[:min_len]

    min2 = min2[:min_len]
    max2 = max2[:min_len]
    mean2 = mean2[:min_len]

    plt.figure(figsize=(10, 5))
    plt.plot(steps, mean1, label="VGG-A Mean Loss")
    plt.fill_between(steps, min1, max1, alpha=0.25, label="VGG-A Loss Range")
    plt.plot(steps, mean2, label="VGG-A-BN Mean Loss")
    plt.fill_between(steps, min2, max2, alpha=0.25, label="VGG-A-BN Loss Range")
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("Loss Landscape Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/loss_landscape_compare.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_summary(name, steps, min_curve, max_curve, mean_curve):
    width = max_curve - min_curve

    summary = {
        "model": name,
        "num_steps": len(steps),
        "mean_loss_range_width": float(np.mean(width)),
        "max_loss_range_width": float(np.max(width)),
        "final_mean_loss": float(mean_curve[-1]),
        "final_min_loss": float(min_curve[-1]),
        "final_max_loss": float(max_curve[-1])
    }

    return summary


def main():
    set_seed(42)

    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    learning_rates = [1e-3, 2e-3, 1e-4, 5e-4]
    batch_size = 128
    epochs = 5
    subset_size = 10000

    trainloader = get_train_loader(batch_size=batch_size, subset_size=subset_size)

    vgga_losses = collect_loss_curves(
        model_class=VGGA,
        model_name="vgga",
        learning_rates=learning_rates,
        trainloader=trainloader,
        device=device,
        epochs=epochs
    )

    vggabn_losses = collect_loss_curves(
        model_class=VGGABatchNorm,
        model_name="vggabn",
        learning_rates=learning_rates,
        trainloader=trainloader,
        device=device,
        epochs=epochs
    )

    steps1, min1, max1, mean1 = compute_min_max_curves(vgga_losses)
    steps2, min2, max2, mean2 = compute_min_max_curves(vggabn_losses)

    plot_single_landscape(
        steps1,
        min1,
        max1,
        mean1,
        "VGG-A Loss Landscape",
        "figures/loss_landscape_vgga.png"
    )

    plot_single_landscape(
        steps2,
        min2,
        max2,
        mean2,
        "VGG-A-BN Loss Landscape",
        "figures/loss_landscape_vggabn.png"
    )

    plot_compare(steps1, min1, max1, mean1, steps2, min2, max2, mean2)

    summary_vgga = save_summary("VGG-A", steps1, min1, max1, mean1)
    summary_vggabn = save_summary("VGG-A-BN", steps2, min2, max2, mean2)

    summary_df = pd.DataFrame([summary_vgga, summary_vggabn])
    summary_df.to_csv("results/loss_landscape_summary.csv", index=False)

    print("Final landscape summary:")
    print(summary_df)
    print("Saved files:")
    print("figures/loss_landscape_vgga.png")
    print("figures/loss_landscape_vggabn.png")
    print("figures/loss_landscape_compare.png")
    print("results/loss_landscape_summary.csv")


if __name__ == "__main__":
    main()