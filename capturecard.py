#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import subprocess
import os
import time
import sys

SAVE_DIR = "captured_cards"
os.makedirs(SAVE_DIR, exist_ok=True)

RANKS = ["2","3","4","5","6","7","8","9","10","J","Q","K","A"]
SUITS = ["C","D","H","S"]
ORDER = [f"{r}{s}" for s in SUITS for r in RANKS]


# ----------------------------------------------------
# Continuity camera detectie
# ----------------------------------------------------
def find_continuity_camera():
    print("🔍 Continuity Camera detecteren...")

    try:
        out = subprocess.check_output(
            ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            stderr=subprocess.STDOUT
        ).decode()
    except:
        out = ""

    possible = []
    for line in out.splitlines():
        if "iPhone" in line or "Continuity" in line:
            try:
                idx = int(line.split("[")[1].split("]")[0])
                possible.append(idx)
            except:
                pass

    if not possible:
        possible = [0,1,2,3,4]

    for idx in possible:
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        time.sleep(0.3)
        if not cap.isOpened():
            continue

        ret, frame = cap.read()
        cap.release()
        if ret:
            print(f"📱 Continuity Camera bevestigd op index {idx}")
            return idx

    print("❌ Geen iPhone camera gevonden.")
    return None


# ----------------------------------------------------
# LIVE CARD DETECTOR → geeft een bounding box terug
# ----------------------------------------------------
def detect_card_box(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 100])
    upper_white = np.array([180, 40, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)

    mask = cv2.GaussianBlur(mask, (9,9), 0)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < 5000:
        return None

    x,y,w,h = cv2.boundingRect(cnt)
    return (x,y,w,h)


# ----------------------------------------------------
# MAIN LOOP
# ----------------------------------------------------
def main():
    cam_idx = find_continuity_camera()
    if cam_idx is None:
        sys.exit(1)

    cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
    time.sleep(1)

    print("📸 Spatie = foto   |   R = redo   |   Q = stop")

    i = 0

    while i < len(ORDER):
        card = ORDER[i]
        print(f"\n👉 Leg **{card}** neer en druk SPATIE...")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Camera stopte.")
                return

            box = detect_card_box(frame)

            cv2.putText(frame, f"Leg neer: {card}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)

            if box:
                x,y,w,h = box
                cv2.rectangle(frame, (x,y), (x+w, y+h), (255,150,50), 3)

                cv2.putText(frame, "Kaart gedetecteerd", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,100), 2)

            cv2.imshow("Card Capture", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                return

            if key == ord('r'):
                print("🔁 opnieuw…")
                continue

            if key == 32:  # SPACE
                if not box:
                    print("⚠️ Geen kaart gevonden — probeer opnieuw.")
                    continue

                x,y,w,h = box
                crop = frame[y:y+h, x:x+w]

                preview = cv2.resize(crop, (450,650))
                cv2.imshow(f"Preview {card}", preview)

                print("ENTER = OK, R = redo, Q = stop.")

                while True:
                    k = cv2.waitKey(0) & 0xFF

                    if k == ord('q'):
                        return
                    if k == ord('r'):
                        print("🔁 redo…")
                        cv2.destroyWindow(f"Preview {card}")
                        crop = None
                        break
                    if k == 13:  # ENTER
                        fname = os.path.join(SAVE_DIR, f"{card}.png")
                        cv2.imwrite(fname, crop)
                        print(f"✔ {card} opgeslagen → {fname}")
                        cv2.destroyWindow(f"Preview {card}")
                        i += 1
                        break

                break

    cap.release()
    cv2.destroyAllWindows()
    print("🎉 Alle kaarten opgeslagen!")


if __name__ == "__main__":
    main()