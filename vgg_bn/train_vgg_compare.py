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
from vgg_models import VGGA, VGGABatchNorm, count_parameters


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

    return total_loss / total, correct / total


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

    return total_loss / total, correct / total


def run_model(model_name, model, trainloader, testloader, device, epochs=20, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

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

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, testloader, criterion, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), f"checkpoints/{model_name}_best.pth")

        print(
            f"{model_name} | "
            f"epoch {epoch:02d} | "
            f"train_loss {train_loss:.4f} | "
            f"train_acc {train_acc:.4f} | "
            f"test_loss {test_loss:.4f} | "
            f"test_acc {test_acc:.4f}"
        )

    total_time = time.time() - start_time
    history_df = pd.DataFrame(history)
    history_df.to_csv(f"results/{model_name}_history.csv", index=False)

    result = {
        "model": model_name,
        "best_epoch": best_epoch,
        "best_test_acc": best_acc,
        "best_test_error": 1 - best_acc,
        "parameters": count_parameters(model),
        "training_time_seconds": total_time
    }

    return history_df, result


def plot_compare(vgga_history, vggabn_history):
    os.makedirs("figures", exist_ok=True)

    plt.figure()
    plt.plot(vgga_history["epoch"], vgga_history["train_loss"], label="VGG-A Train Loss")
    plt.plot(vgga_history["epoch"], vgga_history["test_loss"], label="VGG-A Test Loss")
    plt.plot(vggabn_history["epoch"], vggabn_history["train_loss"], label="VGG-A-BN Train Loss")
    plt.plot(vggabn_history["epoch"], vggabn_history["test_loss"], label="VGG-A-BN Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("figures/vgg_loss_compare.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(vgga_history["epoch"], vgga_history["train_acc"], label="VGG-A Train Acc")
    plt.plot(vgga_history["epoch"], vgga_history["test_acc"], label="VGG-A Test Acc")
    plt.plot(vggabn_history["epoch"], vggabn_history["train_acc"], label="VGG-A-BN Train Acc")
    plt.plot(vggabn_history["epoch"], vggabn_history["test_acc"], label="VGG-A-BN Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("figures/vgg_acc_compare.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    epochs = 20
    lr = 0.001

    trainloader, testloader = get_loaders(batch_size=batch_size)

    vgga = VGGA().to(device)
    vggabn = VGGABatchNorm().to(device)

    print("VGG-A parameters:", count_parameters(vgga))
    print("VGG-A-BN parameters:", count_parameters(vggabn))

    vgga_history, vgga_result = run_model(
        "vgga",
        vgga,
        trainloader,
        testloader,
        device,
        epochs=epochs,
        lr=lr
    )

    vggabn_history, vggabn_result = run_model(
        "vggabn",
        vggabn,
        trainloader,
        testloader,
        device,
        epochs=epochs,
        lr=lr
    )

    results_df = pd.DataFrame([vgga_result, vggabn_result])
    results_df.to_csv("results/vgg_compare_results.csv", index=False)

    plot_compare(vgga_history, vggabn_history)

    print("Final results:")
    print(results_df)
    print("Saved files:")
    print("results/vgg_compare_results.csv")
    print("results/vgga_history.csv")
    print("results/vggabn_history.csv")
    print("figures/vgg_loss_compare.png")
    print("figures/vgg_acc_compare.png")
    print("checkpoints/vgga_best.pth")
    print("checkpoints/vggabn_best.pth")


if __name__ == "__main__":
    main()