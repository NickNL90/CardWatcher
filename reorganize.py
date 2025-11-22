import os
import shutil

ROOT = os.getcwd()

def safe_mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)

print("📦 Start herstructureren…")

# ─────────────────────────────────────────────
# 1. Maak nieuwe structuur
# ─────────────────────────────────────────────
dirs = [
    "assets/cards",
    "assets/jokers",
    "assets/tables",
    "assets/raw",

    "data/images",
    "data/labels",

    "synthetic/images",
    "synthetic/labels",

    "src/preprocess",
    "src/dataset",
    "src/training",
    "src/inference",
    "src/api",

    "models/yolo",
    "models/classifier",
    "models/archives",

    "notebooks",
    "docs",
    "scripts",
    "tests"
]

for d in dirs:
    safe_mkdir(os.path.join(ROOT, d))

# ─────────────────────────────────────────────
# 2. Move kaart-bronnen → assets/raw/
# ─────────────────────────────────────────────
raw_sources = [
    "Flat Playing Cards Set",
    "PNG",
    "playing-cards",
    "playing-cards-assets",
]

for folder in raw_sources:
    if os.path.exists(folder):
        shutil.move(folder, "assets/raw/")
        print(f"➡️  assets/raw/{folder}")

# ─────────────────────────────────────────────
# 3. Move jouw losse kaarten → assets/cards/
# ─────────────────────────────────────────────
if os.path.exists("images"):
    for f in os.listdir("images"):
        src = os.path.join("images", f)
        dst = os.path.join("assets/cards", f)
        if os.path.isfile(src):
            shutil.move(src, dst)
    shutil.rmtree("images")
    print("➡️  Kaarten → assets/cards/")

# ─────────────────────────────────────────────
# 4. Move jouw dataset → data/
# ─────────────────────────────────────────────
if os.path.exists("dataset"):
    shutil.move("dataset/images", "data/images")
    shutil.move("dataset/labels", "data/labels")
    shutil.rmtree("dataset")
    print("➡️  Dataset → data/")

# cards.yaml ook verplaatsen
if os.path.exists("cards.yaml"):
    shutil.move("cards.yaml", "data/dataset.yaml")

# ─────────────────────────────────────────────
# 5. Move modellen → models/
# ─────────────────────────────────────────────
if os.path.exists("runs"):
    shutil.move("runs", "models/yolo/")
    print("➡️  YOLO-runs → models/yolo/")

if os.path.exists("card_classifier.pt"):
    shutil.move("card_classifier.pt", "models/classifier/card_classifier.pt")

for f in ["yolov8n.pt", "yolov8x.pt"]:
    if os.path.exists(f):
        shutil.move(f, f"models/yolo/{f}")

# ─────────────────────────────────────────────
# 6. Move Python scripts → src/
# ─────────────────────────────────────────────
script_map = {
    "build_yolo_dataset.py": "src/dataset/build_yolo_dataset.py",
    "generate_synthetic.py": "src/dataset/generate_synthetic.py",
    "predict_card.py": "src/inference/predict_card.py",
    "train_cards_classifier.py": "src/training/train_cards_classifier.py",
    "scripts/unify_cards.py": "src/preprocess/unify_cards.py",
}

for src, dst in script_map.items():
    if os.path.exists(src):
        safe_mkdir(os.path.dirname(dst))
        shutil.move(src, dst)
        print(f"➡️  {src} → {dst}")

# Move directory scripts/unified → scripts/
if os.path.exists("scripts/unified"):
    shutil.move("scripts/unified", "scripts/unified")

print("\n🎉 Klaar! Je project is volledig geherstructureerd.")
print("Je nieuwe structuur staat klaar in Cardwatcher/.\n")
