import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torchvision import models

from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from dataset import DRDataset, get_transforms


# -------------------------------
# Paths (FIXED ✅)
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(BASE_DIR, "../data/dataset/train.csv")
IMG_DIR = os.path.join(BASE_DIR, "../data/dataset/train_images")

print("CSV:", CSV_PATH, os.path.exists(CSV_PATH))
print("IMG:", IMG_DIR, os.path.exists(IMG_DIR))


# -------------------------------
# Device
# -------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


# -------------------------------
# Load Dataset
# -------------------------------
transform = get_transforms()
dataset = DRDataset(CSV_PATH, IMG_DIR, transform)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])


# -------------------------------
# Class Imbalance Handling 🔥
# -------------------------------
train_labels = [dataset.data.iloc[i]["diagnosis"] for i in train_dataset.indices]

# class weights
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

# sampler
class_count = np.bincount(train_labels)
weights = 1. / class_count
sample_weights = [weights[label] for label in train_labels]

sampler = WeightedRandomSampler(sample_weights, len(sample_weights))


train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)


# -------------------------------
# Focal Loss 🔥
# -------------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma=2):
        super().__init__()
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=class_weights)(inputs, targets)
        pt = torch.exp(-ce_loss)
        return (1 - pt) ** self.gamma * ce_loss


criterion = FocalLoss()


# -------------------------------
# Models
# -------------------------------
resnet = models.resnet50(weights="DEFAULT")
resnet.fc = nn.Linear(resnet.fc.in_features, 5)
resnet = resnet.to(device)

efficient = models.efficientnet_b0(weights="DEFAULT")
efficient.classifier[1] = nn.Linear(
    efficient.classifier[1].in_features, 5
)
efficient = efficient.to(device)


# -------------------------------
# Optimizers
# -------------------------------
optimizer_resnet = optim.Adam(resnet.parameters(), lr=1e-4)
optimizer_eff = optim.Adam(efficient.parameters(), lr=1e-4)


# -------------------------------
# Training
# -------------------------------
def train_epoch(model, optimizer):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return total_loss / len(train_loader), acc, f1


# -------------------------------
# Validation
# -------------------------------
def validate(model):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return acc, f1


# -------------------------------
# Training Loop
# -------------------------------
EPOCHS = 20

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

    loss_r, acc_r, f1_r = train_epoch(resnet, optimizer_resnet)
    val_acc_r, val_f1_r = validate(resnet)

    loss_e, acc_e, f1_e = train_epoch(efficient, optimizer_eff)
    val_acc_e, val_f1_e = validate(efficient)

    print("\n--- ResNet ---")
    print(loss_r, acc_r, f1_r, val_acc_r, val_f1_r)

    print("\n--- EfficientNet ---")
    print(loss_e, acc_e, f1_e, val_acc_e, val_f1_e)


# -------------------------------
# Save Models
# -------------------------------
torch.save(resnet.state_dict(), "resnet_dr_model.pth")
torch.save(efficient.state_dict(), "efficient_dr_model.pth")

print("\nTraining complete 🚀")