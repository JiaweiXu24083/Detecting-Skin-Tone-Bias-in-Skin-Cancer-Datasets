import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchcam.methods import GradCAM
import cv2  

#  Custom CNN 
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
        # infer flattened size for first FC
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

#  Config 
configs = [
    {
        "name": "balanced",
        "model_path": "/Users/jiaweixu/Desktop/project/balanced_custom_cnn_custom_cnn_best_model.pth",
        "img_dir": "/Users/jiaweixu/Desktop/project/images_balanced",
        "csv_file": "/Users/jiaweixu/Desktop/project/val_balanced.csv",
        "output_dir": "/Users/jiaweixu/Desktop/project/gradcam_vis_balanced",
    },
    {
        "name": "imbalanced",
        "model_path": "/Users/jiaweixu/Desktop/project/imbalanced_custom_cnn_custom_cnn_best_model.pth",
        "img_dir": "/Users/jiaweixu/Desktop/project/images_imbalanced",
        "csv_file": "/Users/jiaweixu/Desktop/project/val_imbalanced.csv",
        "output_dir": "/Users/jiaweixu/Desktop/project/gradcam_vis_imbalanced",
    },
]

#  Pre-processing 
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Grad-CAM generation 
for cfg in configs:
    os.makedirs(cfg["output_dir"], exist_ok=True)

    model = CustomCNN().to(device)
    model.load_state_dict(torch.load(cfg["model_path"], map_location=device))
    model.eval()

    cam_extractor = GradCAM(model, target_layer=model.conv3)

    df = pd.read_csv(cfg["csv_file"])
    N = 10  # images per tone

    samples = []
    for tone in ["light", "dark"]:
        subset = df[df["tone_label"].str.lower() == tone].sample(n=N, random_state=42)
        for _, row in subset.iterrows():
            samples.append((row["isic_id"], row["diagnosis_label"], tone))

    for isic_id, gt_label, tone in samples:
        img_path = os.path.join(cfg["img_dir"], f"{isic_id}.jpg")
        if not os.path.exists(img_path):
            continue

        pil_img = Image.open(img_path).convert("RGB")
        input_tensor = transform(pil_img).unsqueeze(0).to(device)
        out = model(input_tensor)
        pred = torch.argmax(out, dim=1).item()

        cam_map = cam_extractor(pred, out)[0].cpu().numpy().squeeze()
        if cam_map.ndim != 2:
            print(f"Skip {isic_id}: CAM shape {cam_map.shape}")
            continue

        cam_norm = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min() + 1e-8)
        cam_uint8 = cv2.resize(np.uint8(cam_norm * 255), (224, 224))
        heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

        img_np = np.array(pil_img.resize((224, 224)))
        if img_np.shape[2] == 4:
            img_np = img_np[..., :3]
        overlay = cv2.addWeighted(cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR), 0.5, heatmap, 0.5, 0)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(4, 4))
        plt.imshow(overlay_rgb)
        plt.axis("off")
        plt.title(f"Tone: {tone}, GT: {gt_label}, Pred: {pred}")
        save_name = f"{tone}_{isic_id}_gt-{gt_label}_pred-{pred}.png"
        plt.savefig(
            os.path.join(cfg["output_dir"], save_name),
            bbox_inches="tight",
            pad_inches=0.05,
            dpi=200,
        )
        plt.close()

    print(f" Grad-CAM images for {cfg['name']} saved in {cfg['output_dir']}")

print("Grad-CAM generation complete.")
