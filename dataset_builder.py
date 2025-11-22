#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dataset_builder.py — bouw een YOLO-dataset van GGPoker tafels met bestaand model (best.pt)

Wat doet dit script?

- Vindt GGPoker-vensters via macOS (Quartz)
- Knipt alleen het tafel-venster uit het scherm (met mss)
- Laat een YOLO-model (bijv. best.pt) predictions doen
- Voor elke frame met >= 1 detection:
    - slaat het beeld op in: dataset/images/train/
    - slaat de labels op in: dataset/labels/train/  (YOLO .txt format)

Gebruik:
    python dataset_builder.py --model best.pt --owner GGPoker --interval 0.3 --conf 0.4

Stoppen:
    CTRL+C

Let op:
- Dit gebruikt de KLASSEN zoals die in best.pt zijn getraind.
- Dit is dus een pseudo-labeled dataset. Perfect is het niet, maar wel een startpunt.
"""

import os
import time
import argparse
from pathlib import Path

import numpy as np
import cv2
from mss import mss
from ultralytics import YOLO

# macOS window introspection
from Quartz import (
    CGWindowListCopyWindowInfo,
    kCGWindowListOptionOnScreenOnly,
    kCGNullWindowID,
)


# -----------------------
#   HELPER: WINDOW FIND
# -----------------------
def find_ggpoker_windows(owner_filter: str = "GGPoker"):
    """
    Zoek alle on-screen vensters waarvan de owner overeenkomt met 'owner_filter'
    (meestal 'GGPoker'). Geeft een lijst van dicts terug met o.a. title en bounds.
    """
    options = kCGWindowListOptionOnScreenOnly
    window_list = CGWindowListCopyWindowInfo(options, kCGNullWindowID)

    tables = []
    for w in window_list:
        owner = w.get("kCGWindowOwnerName", "")
        title = w.get("kCGWindowName", "") or ""
        bounds = w.get("kCGWindowBounds", {})

        if owner_filter.lower() not in owner.lower():
            continue

        width = bounds.get("Width", 0)
        height = bounds.get("Height", 0)

        # Filter kleine/irrelevante vensters weg
        if width < 400 or height < 300:
            continue

        tables.append(
            {
                "owner": owner,
                "title": title,
                "bounds": bounds,
                "id": w.get("kCGWindowNumber"),
            }
        )

    return tables


def choose_main_table(tables):
    """
    Kies 1 'hoofd'-tafel uit de gevonden vensters.
    Heuristiek:
      - Eerst: titel met iets van 'NLH' / '$' / 'Hold' (echte tafel)
      - Anders: eerste in de lijst
    """
    if not tables:
        return None

    priority = []
    for t in tables:
        title = t["title"].lower()
        score = 0
        if "nlh" in title or "plo" in title:
            score += 2
        if "$" in title or "€" in title:
            score += 1
        if "hold" in title:
            score += 1
        priority.append((score, t))

    # hoogste score eerst
    priority.sort(key=lambda x: x[0], reverse=True)
    best_score, best_table = priority[0]
    if best_score == 0:
        # geen duidelijke tafel, pak gewoon eerste
        return tables[0]
    return best_table


# -----------------------
#   HELPER: MSS CAPTURE
# -----------------------
def capture_window(bounds, sct):
    """
    Maak een screenshot van een venster via mss, op basis van Quartz-bounds.
    """
    x = int(bounds.get("X", 0))
    y = int(bounds.get("Y", 0))
    w = int(bounds.get("Width", 0))
    h = int(bounds.get("Height", 0))

    monitor = {"left": x, "top": y, "width": w, "height": h}
    img = np.array(sct.grab(monitor))
    # BGRA → BGR
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# -----------------------
#   YOLO LABEL WRITER
# -----------------------
def save_yolo_label(filepath: Path, boxes, img_w: int, img_h: int):
    """
    Schrijf YOLOv8 labelbestand (.txt) op basis van Ultralytics 'boxes' object.
    Per regel: cls x_center y_center width height (genormaliseerd 0–1)
    """
    lines = []
    for b in boxes:
        cls_id = int(b.cls[0])

        x1, y1, x2, y2 = map(float, b.xyxy[0])
        bw = x2 - x1
        bh = y2 - y1
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0

        cx_n = cx / img_w
        cy_n = cy / img_h
        bw_n = bw / img_w
        bh_n = bh / img_h

        # clamp voor de zekerheid
        cx_n = max(0.0, min(1.0, cx_n))
        cy_n = max(0.0, min(1.0, cy_n))
        bw_n = max(0.0, min(1.0, bw_n))
        bh_n = max(0.0, min(1.0, bh_n))

        lines.append(f"{cls_id} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")

    filepath.write_text("\n".join(lines), encoding="utf-8")


# -----------------------
#   MAIN LOOP
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="Bouw een YOLO-dataset van GGPoker tafels.")
    parser.add_argument(
        "--model",
        type=str,
        default="best.pt",
        help="Pad naar YOLO model (.pt) — default: best.pt",
    )
    parser.add_argument(
        "--owner",
        type=str,
        default="GGPoker",
        help="Naam van de window-owner om op te filteren (default: GGPoker)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.4,
        help="Minimale tijd (in seconden) tussen captures (default: 0.4)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Confidence threshold voor YOLO (default: 0.4)",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Sla ALLE frames met venster op, óók als er geen kaarten gedetecteerd zijn.",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"MODEL_PATH bestaat niet: {model_path}")

    print("🂠 Dataset Builder gestart")
    print(f"   ▶ Model: {model_path}")
    print(f"   ▶ Owner filter: {args.owner}")
    print(f"   ▶ Interval: {args.interval:.2f}s")
    print(f"   ▶ Conf threshold: {args.conf:.2f}")
    print()

    # Dataset folders
    root = Path("dataset")
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # YOLO model laden
    print("📦 YOLO-model laden...")
    model = YOLO(str(model_path))
    print("✅ Model geladen.\n")

    frame_counter = 0
    saved_counter = 0

    last_capture = 0.0

    try:
        with mss() as sct:
            print("🔍 Zoeken naar GGPoker-vensters...")
            while True:
                tables = find_ggpoker_windows(args.owner)
                if not tables:
                    print("⚠️ Geen GGPoker-vensters gevonden. Open minstens één tafel.")
                    time.sleep(1.0)
                    continue

                table = choose_main_table(tables)
                bounds = table["bounds"]
                title = table["title"]
                owner = table["owner"]
                w = int(bounds.get("Width", 0))
                h = int(bounds.get("Height", 0))

                print("🪟 Actieve tafel gekozen:")
                print(f"   • Owner: {owner}")
                print(f"   • Titel: {title}")
                print(f"   • Resolutie: {w}x{h}")
                print("🎥 Start capture — CTRL+C om te stoppen.\n")

                # Capture loop
                while True:
                    now = time.time()
                    if now - last_capture < args.interval:
                        time.sleep(0.01)
                        continue
                    last_capture = now

                    frame = capture_window(bounds, sct)
                    frame_counter += 1

                    img_h, img_w, _ = frame.shape

                    # Optioneel: eerst alles opslaan (raw), ongeacht detections
                    raw_path = None
                    if args.save_raw:
                        raw_name = f"raw_{frame_counter:06d}.jpg"
                        raw_path = img_dir / raw_name
                        cv2.imwrite(str(raw_path), frame)

                    # YOLO voorspelling
                    results = model.predict(
                        frame, imgsz=640, conf=args.conf, verbose=False
                    )[0]

                    boxes = results.boxes
                    num_det = len(boxes)

                    if num_det == 0:
                        # geen kaarten gevonden
                        print(
                            f"[{frame_counter:06d}] 0 detecties — geen kaartlabels opgeslagen."
                        )
                        continue

                    # Er zijn detecties: dit frame wordt onderdeel van de train-set
                    base_name = f"ggp_{frame_counter:06d}"
                    img_path = img_dir / f"{base_name}.jpg"
                    lbl_path = lbl_dir / f"{base_name}.txt"

                    # als we niet al raw hebben opgeslagen of onder andere naam
                    cv2.imwrite(str(img_path), frame)
                    save_yolo_label(lbl_path, boxes, img_w, img_h)

                    saved_counter += 1

                    # Kleine samenvatting met de gedetecteerde class-ids
                    cls_ids = [int(b.cls[0]) for b in boxes]
                    print(
                        f"[{frame_counter:06d}] 💾 opgeslagen als {base_name} — "
                        f"{num_det} detecties (classes: {cls_ids})"
                    )

    except KeyboardInterrupt:
        print("\n👋 Gestopt door gebruiker.")
        print(f"📊 Frames bekeken: {frame_counter}")
        print(f"💾 Frames in dataset (met labels): {saved_counter}")
        print(f"📁 Dataset-root: {root.resolve()}")
    except Exception as e:
        print(f"\n💥 Fout opgetreden: {e}")
        raise


if __name__ == "__main__":
    main()