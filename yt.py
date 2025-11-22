#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yt_to_dataset.py — YouTube → frame extractie → kaartdetectie → Model-B dataset
-----------------------------------------------------------------------------

1. Download YouTube-video’s
2. Extracteer frames (snel + interval)
3. Gebruik jouw YOLO model A (best.pt) om kaartframes te detecteren
4. Bewaar alleen frames met kaarten
5. Klaar voor Model-B training

Gebruik:
    python yt_to_dataset.py --url "https://www.youtube.com/watch?v=VIDEOID"

"""

import argparse
import os
import subprocess
import cv2
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm


# -------------------------------------------------------
# Config
# -------------------------------------------------------
MODEL_PATH = "best.pt"      # jouw YOLO model A
OUT_DIR = Path("dataset_B/raw")   # ruwe dataset voor Model B
FRAME_INTERVAL = 0.5        # elke 0.5 sec een frame
DETECTION_CONF = 0.60       # min. confidence



# -------------------------------------------------------
# Step 1 — YouTube video downloaden
# -------------------------------------------------------
def download_video(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"⬇️ Downloaden YouTube video...")

    cmd = [
        "yt-dlp",
        "-f", "mp4",
        "-o", str(out_dir / "%(title)s.%(ext)s"),
        url
    ]
    subprocess.run(cmd, check=True)

    files = list(out_dir.glob("*.mp4"))
    if not files:
        raise FileNotFoundError("Geen MP4 gevonden na downloaden.")
    return files[0]


# -------------------------------------------------------
# Step 2 — Frames extraheren
# -------------------------------------------------------
def extract_frames(video_path: Path, dest: Path, interval: float):
    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = int(fps * interval)
    frame_idx = 0
    saved = []

    print(f"🎞️ Extracting frames (interval={interval}s)...")

    pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            out_name = dest / f"{video_path.stem}_{frame_idx}.jpg"
            cv2.imwrite(str(out_name), frame)
            saved.append(out_name)

        frame_idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()
    return saved


# -------------------------------------------------------
# Step 3 — Kaartdetectie met best.pt
# -------------------------------------------------------
def filter_frames_with_cards(frame_paths, model):
    final = []
    print("🃏 YOLO detectie op frames...")

    for img_path in tqdm(frame_paths):
        results = model.predict(source=str(img_path), conf=DETECTION_CONF, verbose=False)

        has_cards = False
        for r in results:
            for box in r.boxes:
                cls_name = r.names[int(box.cls)]
                if "♥" in cls_name or "♦" in cls_name or "♣" in cls_name or "♠" in cls_name:
                    has_cards = True
                    break

        if has_cards:
            final.append(img_path)
        else:
            img_path.unlink(missing_ok=True)  # verwijder non-kaart frame

    return final


# -------------------------------------------------------
# Main
# -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, required=True)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. download
    mp4_path = download_video(args.url, OUT_DIR)

    # 2. frames extracteren
    tmp_frames = OUT_DIR / "tmp_frames"
    frames = extract_frames(mp4_path, tmp_frames, FRAME_INTERVAL)

    # 3. YOLO filter
    model = YOLO(MODEL_PATH)
    keepers = filter_frames_with_cards(frames, model)

    # 4. move naar raw/
    for fp in keepers:
        fp.rename(OUT_DIR / fp.name)

    # cleanup
    for fp in tmp_frames.glob("*.jpg"):
        fp.unlink()
    tmp_frames.rmdir()

    print(f"🎉 Klaar! {len(keepers)} kaartframes toegevoegd aan dataset_B/raw/")
    print(f"📁 Locatie: {OUT_DIR}")

 
if __name__ == "__main__":
    main()  