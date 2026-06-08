import os
import ast
import torch
import torchvision
import torchvision.transforms as transforms
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from models import MyCNN


class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def get_test_loader(batch_size=128):
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    testset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=test_transform
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return testloader


def denormalize(img):
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    img = img.cpu() * std + mean
    img = torch.clamp(img, 0, 1)
    return img


def load_best_config():
    results_path = "results/experiment_results.csv"
    df = pd.read_csv(results_path)
    best_row = df.loc[df["best_test_acc"].idxmax()]

    name = best_row["name"]
    filters = ast.literal_eval(best_row["filters"])
    activation = best_row["activation"]
    dropout = float(best_row["dropout"])

    return name, filters, activation, dropout, best_row


def collect_predictions(model, testloader, device):
    model.eval()

    all_labels = []
    all_preds = []
    wrong_images = []
    wrong_labels = []
    wrong_preds = []

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            wrong_mask = preds != labels
            wrong_batch_images = images[wrong_mask]
            wrong_batch_labels = labels[wrong_mask]
            wrong_batch_preds = preds[wrong_mask]

            for i in range(wrong_batch_images.size(0)):
                if len(wrong_images) < 16:
                    wrong_images.append(wrong_batch_images[i].cpu())
                    wrong_labels.append(wrong_batch_labels[i].item())
                    wrong_preds.append(wrong_batch_preds[i].item())

    return np.array(all_labels), np.array(all_preds), wrong_images, wrong_labels, wrong_preds


def plot_confusion_matrix(labels, preds):
    os.makedirs("figures", exist_ok=True)

    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title("Confusion Matrix on CIFAR-10 Test Set")
    plt.tight_layout()
    plt.savefig("figures/best_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_wrong_examples(wrong_images, wrong_labels, wrong_preds):
    os.makedirs("figures", exist_ok=True)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))

    for i, ax in enumerate(axes.flat):
        if i < len(wrong_images):
            img = denormalize(wrong_images[i]).permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.set_title(
                f"T: {class_names[wrong_labels[i]]}\nP: {class_names[wrong_preds[i]]}",
                fontsize=8
            )
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("figures/best_wrong_examples.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_first_layer_filters(model):
    os.makedirs("figures", exist_ok=True)

    weights = model.features[0].weight.detach().cpu()
    num_filters = min(weights.size(0), 32)

    cols = 8
    rows = int(np.ceil(num_filters / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 1.5))

    for i, ax in enumerate(axes.flat):
        if i < num_filters:
            f = weights[i]
            f = f.permute(1, 2, 0).numpy()
            f_min = f.min()
            f_max = f.max()
            f = (f - f_min) / (f_max - f_min + 1e-8)
            ax.imshow(f)
            ax.set_title(f"Filter {i}", fontsize=8)
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("figures/best_first_layer_filters.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name, filters, activation, dropout, best_row = load_best_config()

    print("best experiment:")
    print(best_row)

    model = MyCNN(
        filters=filters,
        activation=activation,
        dropout=dropout
    ).to(device)

    checkpoint_path = f"checkpoints/{name}_best_model.pth"
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)

    testloader = get_test_loader(batch_size=128)

    labels, preds, wrong_images, wrong_labels, wrong_preds = collect_predictions(
        model,
        testloader,
        device
    )

    test_acc = (labels == preds).mean()
    test_error = 1 - test_acc

    print("loaded checkpoint:", checkpoint_path)
    print("test_acc:", test_acc)
    print("test_error:", test_error)

    plot_confusion_matrix(labels, preds)
    plot_wrong_examples(wrong_images, wrong_labels, wrong_preds)
    plot_first_layer_filters(model)

    summary = {
        "best_experiment": name,
        "filters": str(filters),
        "activation": activation,
        "dropout": dropout,
        "checkpoint": checkpoint_path,
        "test_acc_recomputed": test_acc,
        "test_error_recomputed": test_error
    }

    pd.DataFrame([summary]).to_csv("results/best_model_visualization_summary.csv", index=False)

    print("saved figures:")
    print("figures/best_confusion_matrix.png")
    print("figures/best_wrong_examples.png")
    print("figures/best_first_layer_filters.png")
    print("results/best_model_visualization_summary.csv")


if __name__ == "__main__":
    main()