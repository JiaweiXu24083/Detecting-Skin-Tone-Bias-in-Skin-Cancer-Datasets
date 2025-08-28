
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    recall_score,
    f1_score,
    accuracy_score,
    precision_score,
)
import matplotlib.pyplot as plt
import torch.nn.functional as F


class SkinDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['isic_id']}.jpg")
        image = (
            Image.open(img_path).convert("RGB")
            if os.path.exists(img_path)
            else Image.new("RGB", (224, 224), (0, 0, 0))
        )
        label = 1 if row["diagnosis_label"].lower() == "malignant" else 0
        tone = row["tone_label"].lower()
        if self.transform:
            image = self.transform(image)
        return image, label, tone


# MODEL 
class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.5)

        self._to_linear = None
        self._setup_linear()

        self.fc1 = nn.Linear(self._to_linear, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 2)

    def _setup_linear(self):
        """Infer flattened feature size for the first FC layer."""
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            x = self.pool1(F.relu(self.conv1(x)))
            x = self.pool2(F.relu(self.conv2(x)))
            x = self.pool3(F.relu(self.conv3(x)))
            self._to_linear = x.view(1, -1).shape[1]

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)


def build_model(model_name):
    if model_name == "custom_cnn":
        return CustomCNN()
    if model_name == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V1")
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m
    if model_name == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1")
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        return m
    raise ValueError(f"Unknown model: {model_name}")


# METRICS 
def compute_control_di(labels, preds, tones, num_trials=20):
    """Shuffle tones repeatedly to obtain a baseline DI distribution."""
    di_vals = []
    for _ in range(num_trials):
        shuffled = np.random.permutation(tones)
        light_rate = np.mean([p == 1 for p, t in zip(preds, shuffled) if t == "light"])
        dark_rate = np.mean([p == 1 for p, t in zip(preds, shuffled) if t == "dark"])
        if light_rate > 1e-6:
            di_vals.append(dark_rate / light_rate)
    return float(np.mean(di_vals)) if di_vals else 0.0


# TRAIN / EVAL 
def train_and_evaluate(
    train_csv,
    val_csv,
    img_dir,
    out_prefix,
    model_name="custom_cnn",
    max_epochs=200,
):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_loader = DataLoader(
        SkinDataset(train_csv, img_dir, transform),
        batch_size=64,
        shuffle=True,
        num_workers=8,
    )
    val_loader = DataLoader(
        SkinDataset(val_csv, img_dir, transform),
        batch_size=64,
        shuffle=False,
        num_workers=8,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    train_losses, di_list, control_di_list, logs = [], [], [], []
    best_di = 0

    for epoch in range(max_epochs):
        # training loop 
        model.train()
        total_loss = 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)
        train_losses.append(train_loss)

        # validation loop
        model.eval()
        all_preds, all_labels, all_tones = [], [], []
        with torch.no_grad():
            for images, labels, tones in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = torch.argmax(model(images), dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_tones.extend(tones)

        # tone-level DI
        light_rate = np.mean([p == 1 for p, t in zip(all_preds, all_tones) if t == "light"])
        dark_rate = np.mean([p == 1 for p, t in zip(all_preds, all_tones) if t == "dark"])
        di_dark_light = dark_rate / light_rate
        di_list.append(di_dark_light)
        control_di_list.append(compute_control_di(all_labels, all_preds, all_tones))

        print(
            f"Epoch {epoch+1}/{max_epochs} "
            f"| Loss {train_loss:.4f} "
            f"| DI {di_dark_light:.4f} "
            f"| C-DI {control_di_list[-1]:.4f}"
        )

        logs.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "di_dark_light": di_dark_light,
                "control_di": control_di_list[-1],
            }
        )

        if di_dark_light > best_di + 1e-4:
            best_di = di_dark_light
            torch.save(model.state_dict(), f"{out_prefix}_{model_name}_best_model.pth")
            print(f"  ↳ New best DI saved ({best_di:.4f})")

    # FINAL EVALUATION 
    cm = confusion_matrix(all_labels, all_preds)
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    # tone-wise metrics
    def group_stats(mask):
        return {
            "acc": accuracy_score(np.array(all_labels)[mask], np.array(all_preds)[mask]),
            "prec": precision_score(
                np.array(all_labels)[mask], np.array(all_preds)[mask], zero_division=0
            ),
            "rec": recall_score(
                np.array(all_labels)[mask], np.array(all_preds)[mask], zero_division=0
            ),
            "f1": f1_score(
                np.array(all_labels)[mask], np.array(all_preds)[mask], zero_division=0
            ),
        }

    light_stats = group_stats(np.array(all_tones) == "light")
    dark_stats = group_stats(np.array(all_tones) == "dark")

    # fairness metrics
    def fpr(y_true, y_pred):
        m = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return m[0, 1] / (m[0, 0] + m[0, 1] + 1e-8)

    def fnr(y_true, y_pred):
        m = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return m[1, 0] / (m[1, 0] + m[1, 1] + 1e-8)

    mask_l, mask_d = np.array(all_tones) == "light", np.array(all_tones) == "dark"
    SPD = np.mean(np.array(all_preds)[mask_d]) - np.mean(np.array(all_preds)[mask_l])
    light_tpr = recall_score(np.array(all_labels)[mask_l], np.array(all_preds)[mask_l], zero_division=0)
    dark_tpr = recall_score(np.array(all_labels)[mask_d], np.array(all_preds)[mask_d], zero_division=0)
    light_fpr = fpr(np.array(all_labels)[mask_l], np.array(all_preds)[mask_l])
    dark_fpr = fpr(np.array(all_labels)[mask_d], np.array(all_preds)[mask_d])
    EOD = dark_tpr - light_tpr
    AOD = 0.5 * ((dark_tpr - light_tpr) + (dark_fpr - light_fpr))

    # OUTPUT 
    summary_path = f"{out_prefix}_{model_name}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Overall  - Acc {acc:.4f}  Prec {prec:.4f}  Rec {rec:.4f}  F1 {f1:.4f}\n")
        f.write(f"Light    - {light_stats}\n")
        f.write(f"Dark     - {dark_stats}\n\n")
        f.write(f"SPD {SPD:.4f}  EOD {EOD:.4f}  AOD {AOD:.4f}\n")

    # training curves
    epochs = range(1, len(train_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(epochs, di_list, "r-", marker="o", label="Tone DI")
    ax1.plot(epochs, control_di_list, "b-", marker="^", label="Control DI")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("DI")
    ax1.legend(loc="upper left")
    ax2 = ax1.twinx()
    ax2.plot(epochs, train_losses, "g-", marker="s", label="Loss")
    ax2.set_ylabel("Loss")
    ax2.legend(loc="upper right")
    plt.title(f"{out_prefix} {model_name.upper()} Training Curves")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_{model_name}_curves.png", dpi=300)
    plt.close()

    pd.DataFrame(logs).to_csv(f"{out_prefix}_{model_name}_logs.csv", index=False)
    print("Training complete ✅")


# ENTRY 
if __name__ == "__main__":
    configs = [
        {
            "name": "balanced",
            "image_dir": "images_balanced",
            "train_csv": "train_balanced.csv",
            "val_csv": "val_balanced.csv",
            "max_epochs": 350,
        },
        {
            "name": "imbalanced",
            "image_dir": "images_imbalanced",
            "train_csv": "train_imbalanced.csv",
            "val_csv": "val_imbalanced.csv",
            "max_epochs": 200,
        },
    ]

    for cfg in configs:
        out_prefix = f"{cfg['name']}_custom_cnn"
        print(f"\n--- Training on {cfg['name']} dataset ---\n")
        train_and_evaluate(
            train_csv=cfg["train_csv"],
            val_csv=cfg["val_csv"],
            img_dir=cfg["image_dir"],
            out_prefix=out_prefix,
            model_name="custom_cnn",
            max_epochs=cfg["max_epochs"],
        )
