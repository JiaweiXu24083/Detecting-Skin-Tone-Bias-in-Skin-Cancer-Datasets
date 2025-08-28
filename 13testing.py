import os
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# Dataset and Model Definition 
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
        # infer flattened size for the first FC layer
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


# Fairness Metric 
def compute_control_di(labels, preds, tones, num_trials=20):
    """Baseline DI via tone shuffling."""
    di_vals = []
    for _ in range(num_trials):
        shuffled = np.random.permutation(tones)
        light_rate = np.mean([p == 1 for p, t in zip(preds, shuffled) if t == "light"])
        dark_rate = np.mean([p == 1 for p, t in zip(preds, shuffled) if t == "dark"])
        if light_rate > 1e-6:
            di_vals.append(dark_rate / light_rate)
    return float(np.mean(di_vals)) if di_vals else 0.0


#  Test Evaluation 
def evaluate_on_testset(test_csv, img_dir, model_name, model_weight_path, out_prefix):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    loader = DataLoader(
        SkinDataset(test_csv, img_dir, transform), batch_size=64, shuffle=False, num_workers=8
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name).to(device)

    if not os.path.exists(model_weight_path):
        print(f" Missing weights: {model_weight_path}")
        return
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()

    all_preds, all_labels, all_tones = [], [], []
    with torch.no_grad():
        for images, labels, tones in loader:
            images, labels = images.to(device), labels.to(device)
            preds = torch.argmax(model(images), dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_tones.extend(tones)

    #  Metrics 
    cm = confusion_matrix(all_labels, all_preds)
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    def group_stats(mask):
        return {
            "acc": accuracy_score(np.array(all_labels)[mask], np.array(all_preds)[mask]),
            "prec": precision_score(np.array(all_labels)[mask], np.array(all_preds)[mask], zero_division=0),
            "rec": recall_score(np.array(all_labels)[mask], np.array(all_preds)[mask], zero_division=0),
            "f1": f1_score(np.array(all_labels)[mask], np.array(all_preds)[mask], zero_division=0),
        }

    light_mask, dark_mask = np.array(all_tones) == "light", np.array(all_tones) == "dark"
    light_stats, dark_stats = group_stats(light_mask), group_stats(dark_mask)

    def fpr(y_true, y_pred):
        m = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return m[0, 1] / (m[0, 0] + m[0, 1] + 1e-8)

    def fnr(y_true, y_pred):
        m = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return m[1, 0] / (m[1, 0] + m[1, 1] + 1e-8)

    SPD = np.mean(np.array(all_preds)[dark_mask]) - np.mean(np.array(all_preds)[light_mask])
    light_tpr = recall_score(np.array(all_labels)[light_mask], np.array(all_preds)[light_mask], zero_division=0)
    dark_tpr = recall_score(np.array(all_labels)[dark_mask], np.array(all_preds)[dark_mask], zero_division=0)
    light_fpr, dark_fpr = fpr(np.array(all_labels)[light_mask], np.array(all_preds)[light_mask]), fpr(
        np.array(all_labels)[dark_mask], np.array(all_preds)[dark_mask]
    )
    EOD = dark_tpr - light_tpr
    AOD = 0.5 * ((dark_tpr - light_tpr) + (dark_fpr - light_fpr))

    di_dark_light = np.mean(np.array(all_preds)[dark_mask]) / (np.mean(np.array(all_preds)[light_mask]) + 1e-8)
    control_di = compute_control_di(all_labels, all_preds, all_tones)

    #  Save Summary 
    summary_path = f"{out_prefix}_{model_name}_test_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Overall  - Acc {acc:.4f}  Prec {prec:.4f}  Rec {rec:.4f}  F1 {f1:.4f}\n")
        f.write(f"Light    - {light_stats}\n")
        f.write(f"Dark     - {dark_stats}\n\n")
        f.write(f"SPD {SPD:.4f}  EOD {EOD:.4f}  AOD {AOD:.4f}\n")
        f.write(f"DI {di_dark_light:.4f}  Control DI {control_di:.4f}\n")
    print(f"✅ Test summary saved to {summary_path}")


#  Entry 
if __name__ == "__main__":
    configs = [
        {
            "name": "balanced",
            "image_dir": "/home/ec2-user/project/images_balanced",
            "test_csv": "/home/ec2-user/project/test_balanced.csv",
        },
        {
            "name": "imbalanced",
            "image_dir": "/home/ec2-user/project/images_imbalanced",
            "test_csv": "/home/ec2-user/project/test_imbalanced.csv",
        },
    ]

    model_names = ["custom_cnn", "resnet50", "efficientnet_b0"]

    for cfg in configs:
        for model_name in model_names:
            if model_name == "custom_cnn":
                weight_path = f"/home/ec2-user/project/{cfg['name']}_custom_cnn_custom_cnn_best_model.pth"
            else:
                weight_path = f"/home/ec2-user/project/{cfg['name']}_{model_name}_best_model.pth"

            prefix = f"/home/ec2-user/project/{cfg['name']}_{model_name}"
            print(f"\n----- Evaluating {model_name.upper()} on {cfg['name']} TEST set -----\n")
            evaluate_on_testset(
                test_csv=cfg["test_csv"],
                img_dir=cfg["image_dir"],
                model_name=model_name,
                model_weight_path=weight_path,
                out_prefix=prefix,
            )
