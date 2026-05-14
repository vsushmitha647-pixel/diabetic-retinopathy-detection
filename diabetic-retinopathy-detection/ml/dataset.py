import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class DRDataset(Dataset):

    def __init__(self, csv_file, images_dir, transform=None):

        self.data = pd.read_csv(csv_file)
        self.images_dir = images_dir
        self.transform = transform

        # reset index
        self.data = self.data.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx]

        # APTOS columns
        image_id = row["id_code"]
        label = int(row["diagnosis"])

        image_path = os.path.join(self.images_dir, image_id + ".png")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"{image_path} not found")

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# ---------------------------------
# Image Transformations
# ---------------------------------
def get_transforms():

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),

        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])