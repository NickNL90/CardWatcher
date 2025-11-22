#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multi_table_cardwatcher.py

- Vindt ALLE GGPoker-tafelvensters (multi-table)
- Captured elk venster apart via Quartz (macOS)
- Laat YOLO over elke tafel lopen
- Logt nieuwe kaarten per tafel met simpele consensus
- Slaat frames met detecties op voor dataset-build

Run:
    python multi_table_cardwatcher.py
"""

import os
import time
import argparse
from datetime import datetime
from collections import defaultdict

import numpy as np
import cv2
from ultralytics import YOLO

import Quartz

# =========================================================
#  INSTELLINGEN
# =========================================================

MODEL_PATH = "best.pt"   # <- zet hier jouw best.pt pad
POKER_OWNER_KEYWORD = "GGPoker" # filter op window owner
CAPTURE_INTERVAL = 0.25         # seconden tussen captures
CONSENSUS_FRAMES = 3            # aantal frames voordat een kaart 'echt' is
MIN_CONF = 0.60                 # YOLO confidence threshold
SAVE_FRAMES = True              # True = frames met detecties opslaan
OUTPUT_DIR = "captures"         # map voor opgeslagen beelden


# =========================================================
#  KAART PARSING
# =========================================================

VALID_CARDS = {
    f"{r}{s}" for r in
    ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]
    for s in ["C", "D", "H", "S"]
}

SUIT_SYMBOL = {"C": "♣", "D": "♦", "H": "♥", "S": "♠"}


def parse_card(name: str) -> str | None:
    """
    YOLO-classname -> '7♥' etc.
    """
    if "_" in name:
        name = name.split("_")[0]

    if len(name) == 2:
        rank, suit = name[0], name[1]
    elif len(name) == 3:
        rank, suit = name[:2], name[2]
    else:
        return None

    code = f"{rank}{suit}"
    if code not in VALID_CARDS:
        return None

    return f"{rank}{SUIT_SYMBOL.get(suit, '?')}"


# =========================================================
#  MACOS WINDOW HELPER
# =========================================================

def get_poker_windows(owner_keyword: str = POKER_OWNER_KEYWORD):
    """
    Haalt alle on-screen vensters op waarvan de ownerName het keyword bevat.
    Retourneert lijst dicts:
        {
          'id': windowNumber,
          'owner': ownerName,
          'name': windowTitle,
          'bounds': {X, Y, Width, Height}
        }
    """
    options = (
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements
    )
    window_list = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)

    poker_windows = []
    for w in window_list:
        owner = w.get("kCGWindowOwnerName", "")
        title = w.get("kCGWindowName", "")
        if owner_keyword.lower() not in owner.lower():
            continue

        bounds = w.get("kCGWindowBounds", {})
        window_id = w.get("kCGWindowNumber")
        layer = w.get("kCGWindowLayer", 0)

        # Alleen 'normale' vensters (layer 0) pakken
        if layer != 0:
            continue

        poker_windows.append(
            {
                "id": window_id,
                "owner": owner,
                "name": title or f"Window {window_id}",
                "bounds": bounds,
            }
        )

    return poker_windows


def capture_window(window_id: int, bounds: dict) -> np.ndarray | None:
    """
    Maakt een screenshot van één specifiek venster.
    Retourneert BGR-frame (voor OpenCV), of None bij fout.
    """
    try:
        x = bounds.get("X", 0)
        y = bounds.get("Y", 0)
        w = bounds.get("Width", 0)
        h = bounds.get("Height", 0)

        rect = Quartz.CGRectMake(x, y, w, h)

        image = Quartz.CGWindowListCreateImage(
            rect,
            Quartz.kCGWindowListOptionIncludingWindow,
            window_id,
            Quartz.kCGWindowImageBoundsIgnoreFraming,
        )
        if not image:
            return None

        width = Quartz.CGImageGetWidth(image)
        height = Quartz.CGImageGetHeight(image)
        if width == 0 or height == 0:
            return None

        data_provider = Quartz.CGImageGetDataProvider(image)
        data = Quartz.CGDataProviderCopyData(data_provider)
        buf = np.frombuffer(data, dtype=np.uint8)

        bytes_per_row = Quartz.CGImageGetBytesPerRow(image)
        stride = bytes_per_row // 4

        buf.shape = (height, stride, 4)
        rgba = buf[:, :width, :]
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        return bgr
    except Exception as e:
        print(f"⚠️  Fout bij capturen window {window_id}: {e}")
        return None


# =========================================================
#  MAIN LOOP
# =========================================================

def ensure_output_dir():
    if SAVE_FRAMES:
        os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Multi-table GGPoker CardWatcher")
    parser.add_argument(
        "--interval",
        type=float,
        default=CAPTURE_INTERVAL,
        help="Seconden tussen captures (default: 0.25)",
    )
    parser.add_argument(
        "--owner",
        type=str,
        default=POKER_OWNER_KEYWORD,
        help="Eigenaar-keyword voor vensterfilter (default: GGPoker)",
    )
    args = parser.parse_args()

    print("🂠 Multi-table CardWatcher gestart — CTRL+C om te stoppen")
    print(f"🎯 Venster-owner filter: '{args.owner}'")
    if SAVE_FRAMES:
        print(f"💾 Frames met detecties worden opgeslagen in: {OUTPUT_DIR}/")
    else:
        print("💾 Frame-opslag UIT")

    ensure_output_dir()

    # YOLO model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"MODEL_PATH bestaat niet: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # per venster → set van definitief 'gezien' kaarten
    seen_cards: dict[int, set[str]] = defaultdict(set)
    # per venster → history score per kaart (voor consensus)
    consensus: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    last_scan = 0
    scan_interval = 2.0  # iedere 2 seconden opnieuw vensters zoeken

    poker_windows = []

    try:
        while True:
            now = time.time()

            # Her-scan vensters periodiek (voor nieuwe / gesloten tafels)
            if now - last_scan > scan_interval or not poker_windows:
                poker_windows = get_poker_windows(args.owner)
                last_scan = now
                if poker_windows:
                    print("🪟 Actieve tafels:")
                    for w in poker_windows:
                        b = w["bounds"]
                        print(
                            f"  • [{w['id']}] {w['name']} "
                            f"({b.get('Width')}x{b.get('Height')} @ {b.get('X')},{b.get('Y')})"
                        )
                else:
                    print("⚠️ Geen GGPoker-vensters gevonden. Open minstens één tafel.")
                    time.sleep(1.0)
                    continue

            for w in poker_windows:
                win_id = w["id"]
                frame = capture_window(win_id, w["bounds"])
                if frame is None:
                    continue

                # YOLO run
                results = model.predict(
                    frame,
                    imgsz=640,
                    conf=MIN_CONF,
                    verbose=False,
                )[0]

                # Kaarten in dit frame
                frame_cards = set()

                for box in results.boxes:
                    cls = int(box.cls[0])
                    name = results.names[cls]
                    parsed = parse_card(name)
                    if parsed is None:
                        continue
                    frame_cards.add(parsed)

                # Consensus bijwerken
                if frame_cards:
                    for card in frame_cards:
                        consensus[win_id][card] += 1
                    # lichte 'verval' voor kaarten die nu niet gezien zijn
                    for card in list(consensus[win_id].keys()):
                        if card not in frame_cards:
                            consensus[win_id][card] = max(
                                0, consensus[win_id][card] - 1
                            )

                # Nieuwe kaarten die consensus gehaald hebben
                new_cards = []
                for card, score in consensus[win_id].items():
                    if score >= CONSENSUS_FRAMES and card not in seen_cards[win_id]:
                        seen_cards[win_id].add(card)
                        new_cards.append(card)

                if new_cards:
                    table_name = w["name"] or f"Window {win_id}"
                    print(
                        f"🔔 [{win_id}] {table_name} → nieuwe kaarten: "
                        + ", ".join(sorted(new_cards))
                    )

                    if SAVE_FRAMES:
                        # per venster aparte map
                        win_dir = os.path.join(OUTPUT_DIR, f"table_{win_id}")
                        os.makedirs(win_dir, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                        fname = f"{ts}__{'_'.join(sorted(new_cards))}.png"
                        out_path = os.path.join(win_dir, fname)
                        cv2.imwrite(out_path, frame)

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\n👋 Gestopt door gebruiker.")


if __name__ == "__main__":
    main()