import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from models import MyCNN, count_parameters


def get_loaders(batch_size=128):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    trainset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=train_transform
    )

    testset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=test_transform
    )

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return trainloader, testloader


def build_optimizer(name, model, lr, weight_decay):
    if name == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay
        )

    if name == "adam":
        return optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    if name == "adamw":
        return optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    raise ValueError(f"Unknown optimizer: {name}")

def build_criterion(loss_name):
    if loss_name == "ce":
        return nn.CrossEntropyLoss()

    if loss_name == "ce_label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=0.1)

    raise ValueError(f"Unknown loss function: {loss_name}")

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total

    return avg_loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total

    return avg_loss, acc


def plot_single_history(history, exp_name):
    os.makedirs("figures", exist_ok=True)

    plt.figure()
    plt.plot(history["epoch"], history["train_loss"], label="train_loss")
    plt.plot(history["epoch"], history["test_loss"], label="test_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(f"figures/{exp_name}_loss_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(history["epoch"], history["train_acc"], label="train_acc")
    plt.plot(history["epoch"], history["test_acc"], label="test_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(f"figures/{exp_name}_acc_curve.png", dpi=300, bbox_inches="tight")
    plt.close()


def run_experiment(config, trainloader, testloader, device):
    exp_name = config["name"]

    print("=" * 80)
    print(f"Running experiment: {exp_name}")
    print(config)
    print("=" * 80)

    model = MyCNN(
        filters=config["filters"],
        activation=config["activation"],
        dropout=config["dropout"]
    ).to(device)

    criterion = build_criterion(config.get("loss", "ce"))

    optimizer = build_optimizer(
        name=config["optimizer"],
        model=model,
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    best_acc = 0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            trainloader,
            criterion,
            optimizer,
            device
        )

        test_loss, test_acc = evaluate(
            model,
            testloader,
            criterion,
            device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), f"checkpoints/{exp_name}_best_model.pth")

        print(
            f"{exp_name} | "
            f"epoch {epoch:02d} | "
            f"train_loss {train_loss:.4f} | "
            f"train_acc {train_acc:.4f} | "
            f"test_loss {test_loss:.4f} | "
            f"test_acc {test_acc:.4f}"
        )

    total_time = time.time() - start_time

    history_df = pd.DataFrame(history)
    history_df.to_csv(f"results/{exp_name}_history.csv", index=False)
    plot_single_history(history, exp_name)

    result = {
        "name": exp_name,
        "loss": config.get("loss", "ce"),
        "filters": str(config["filters"]),
        "activation": config["activation"],
        "dropout": config["dropout"],
        "optimizer": config["optimizer"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "epochs": config["epochs"],
        "best_epoch": best_epoch,
        "best_test_acc": best_acc,
        "best_test_error": 1 - best_acc,
        "parameters": count_parameters(model),
        "training_time_seconds": total_time
    }

    return result


def plot_summary(results_df):
    os.makedirs("figures", exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.bar(results_df["name"], results_df["best_test_acc"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Best Test Accuracy")
    plt.tight_layout()
    plt.savefig("figures/experiment_best_acc_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(results_df["name"], results_df["best_test_error"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Best Test Error")
    plt.tight_layout()
    plt.savefig("figures/experiment_best_error_summary.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    trainloader, testloader = get_loaders(batch_size=batch_size)

    experiments = [
        {
            "name": "baseline_adam_relu",
            "loss": "ce",
            "filters": (32, 64, 128),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 0,
            "epochs": 20
        },
        {
            "name": "loss_label_smoothing",
            "loss": "ce_label_smoothing",
            "filters": (32, 64, 128),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 0,
            "epochs": 20
        },
        {
            "name": "filters_large",
            "filters": (64, 128, 256),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 0,
            "epochs": 20
        },
        {
            "name": "activation_leaky_relu",
            "filters": (32, 64, 128),
            "activation": "leaky_relu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 0,
            "epochs": 20
        },
        {
            "name": "activation_gelu",
            "filters": (32, 64, 128),
            "activation": "gelu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 0,
            "epochs": 20
        },
        {
            "name": "regularization_wd_1e4",
            "filters": (32, 64, 128),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 1e-4,
            "epochs": 20
        },
        {
            "name": "regularization_wd_5e4",
            "filters": (32, 64, 128),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "adam",
            "lr": 0.001,
            "weight_decay": 5e-4,
            "epochs": 20
        },
        {
            "name": "optimizer_sgd",
            "filters": (32, 64, 128),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "sgd",
            "lr": 0.01,
            "weight_decay": 0,
            "epochs": 20
        },
        {
            "name": "optimizer_adamw",
            "filters": (32, 64, 128),
            "activation": "relu",
            "dropout": 0.5,
            "optimizer": "adamw",
            "lr": 0.001,
            "weight_decay": 1e-4,
            "epochs": 20
        }
    ]

    all_results = []

    for config in experiments:
        result = run_experiment(config, trainloader, testloader, device)
        all_results.append(result)

        results_df = pd.DataFrame(all_results)
        results_df.to_csv("results/experiment_results.csv", index=False)

    results_df = pd.DataFrame(all_results)
    plot_summary(results_df)

    print("\nFinal results:")
    print(results_df)


if __name__ == "__main__":
    main()