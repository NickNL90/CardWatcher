import json
from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image

from train_cards_classifier import SimpleCNN, IMG_SIZE, LABELS_JSON

MODEL_PATH = Path("card_classifier.pt")
IMG_DIR = Path("images")

def load_labels():
    with open(LABELS_JSON, "r") as f:
        data = json.load(f)
    cards = data["cards"]
    return cards

def load_model(num_classes: int, device):
    model = SimpleCNN(num_classes=num_classes).to(device)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

def predict_image(img_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cards = load_labels()
    num_classes = len(cards)
    model = load_model(num_classes, device)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)
        pred_idx = pred_idx.item()
        conf = conf.item()

    card = cards[pred_idx]
    label = f"{card['suit']}_{card['rank']}"
    return label, conf

if __name__ == "__main__":
    # voorbeeld
    test_img = IMG_DIR / "hearts_Q.png"
    label, conf = predict_image(test_img)
    print(f"Voorspelling: {label} (confidence: {conf:.3f})")