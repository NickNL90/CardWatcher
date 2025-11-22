import os
import json
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# -----------------------------
# Config
# -----------------------------
IMG_DIR = Path("images")
LABELS_JSON = Path("cards_labels_2048.json")
BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-3
IMG_SIZE = 256   # we resizen 2048x2048 -> 256x256

# -----------------------------
# Dataset
# -----------------------------
class CardsDataset(Dataset):
    def __init__(self, img_dir: Path, labels_json: Path, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        with open(labels_json, "r") as f:
            data = json.load(f)

        self.cards = data["cards"]
        self.ranks = data["ranks"]
        self.suits = data["suits"]
        # class_id is 0..51 (suit*13 + rank)
        self.num_classes = len(self.cards)

    def __len__(self):
        return len(self.cards)

    def __getitem__(self, idx):
        card = self.cards[idx]
        img_path = self.img_dir / card["filename"]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        # Label als class_id (0..51)
        label = card["class_id"]
        return img, label

# -----------------------------
# Simple CNN model
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),  # 256x256 -> 16 filters
            nn.ReLU(),
            nn.MaxPool2d(2),  # 128x128

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# -----------------------------
# Train loop
# -----------------------------
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        # optioneel: lichte augmentatie
        #transforms.RandomRotation(5),
    ])

    dataset = CardsDataset(IMG_DIR, LABELS_JSON, transform=transform)

    # Train/val split (bij 52 kaarten doen we bv 44/8)
    train_size = 48
    val_size = 4
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleCNN(num_classes=len(dataset.cards)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total if val_total > 0 else 0.0

        print(f"Epoch {epoch:02d} | "
              f"Train loss: {train_loss:.4f} | "
              f"Train acc: {train_acc:.3f} | "
              f"Val acc: {val_acc:.3f}")

    # Save model
    torch.save(model.state_dict(), "card_classifier.pt")
    print("Model saved to card_classifier.pt")

if __name__ == "__main__":
    train()