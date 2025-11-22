#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
capture_ggpoker_dataset.py

Doel:
- Zoekt naar alle GGPoker-vensters (inclusief tafels zoals "NLH Diamond 01 - $10 / $20")
- Maakt elke N seconden een screenshot per tafel
- Slaat PNG's op in: dataset_B/raw/<window_id>/frame_<timestamp>.png

Gebruik:
    (.venv) python capture_ggpoker_dataset.py

Stoppen:
    CTRL+C
"""

import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
from mss import mss

from Quartz import (
    CGWindowListCopyWindowInfo,
    kCGWindowListOptionOnScreenOnly,
    kCGNullWindowID,
)


# ====== INSTELLINGEN ======
OWNER_FILTER = "GGPoker"      # window owner
TITLE_HINTS = ["GGPoker", "NLH", "PLO", "Hold'em", "Holdem"]  # tekst die vaak in tafelnamen zit

SAVE_ROOT = Path("dataset_B/raw")  # hier komt alles onder
CAPTURE_INTERVAL = 0.4             # seconden tussen captures
MAX_PER_TABLE = None               # None = onbeperkt, anders bv 500
# ==========================


def list_poker_windows():
    """
    Haalt alle zichtbare vensters op en filtert op GGPoker + tafel-achtige titels.
    Returnt een dict: {window_id: {"owner": str, "name": str, "bounds": {...}}}
    """
    options = kCGWindowListOptionOnScreenOnly
    window_list = CGWindowListCopyWindowInfo(options, kCGNullWindowID)

    tables = {}

    for w in window_list:
        owner = w.get("kCGWindowOwnerName", "") or ""
        name = w.get("kCGWindowName", "") or ""
        bounds = w.get("kCGWindowBounds", {})

        if OWNER_FILTER not in owner:
            continue

        title_match = any(hint in name for hint in TITLE_HINTS)
        # Het GGPoker-hoofdvenster heeft vaak alleen "GGPoker" als titel → ook meenemen
        if not title_match and "GGPoker" not in name:
            continue

        wid = int(w.get("kCGWindowNumber", 0))
        tables[wid] = {
            "owner": owner,
            "name": name,
            "bounds": bounds,
        }

    return tables


def bounds_to_monitor(bounds):
    """
    Zet Quartz-bounds om naar mss-monitordict.
    bounds: {'X': float, 'Y': float, 'Width': float, 'Height': float}
    """
    x = int(bounds.get("X", 0))
    y = int(bounds.get("Y", 0))
    w = int(bounds.get("Width", 0))
    h = int(bounds.get("Height", 0))

    # Veiligheidscheck
    if w <= 0 or h <= 0:
        return None

    return {
        "left": x,
        "top": y,
        "width": w,
        "height": h,
    }


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def main():
    print("🂠 GGPoker Dataset Capture gestart — CTRL+C om te stoppen")
    print(f"💾 Opslagmap: {SAVE_ROOT.resolve()}")
    ensure_dir(SAVE_ROOT)

    # Voor simpel bijhouden hoeveel beelden per window
    per_window_count = {}

    with mss() as sct:
        try:
            last_refresh = 0
            active_tables = {}

            while True:
                now = time.time()

                # Elke 2 seconden tafels opnieuw scannen (handig als je tafels opent/sluit)
                if now - last_refresh > 2.0:
                    active_tables = list_poker_windows()
                    last_refresh = now

                    if active_tables:
                        print("🪟 Actieve poker-tafels:")
                        for wid, info in active_tables.items():
                            b = info["bounds"]
                            print(
                                f"  • [{wid}] {info['name']} "
                                f"({int(b.get('Width',0))}x{int(b.get('Height',0))} "
                                f"@ {int(b.get('X',0))},{int(b.get('Y',0))})"
                            )
                    else:
                        print("⚠️ Geen GGPoker-tafels gevonden. Zorg dat er tafels open staan.")

                if not active_tables:
                    # even wachten, anders spam je de CPU
                    time.sleep(1.0)
                    continue

                # Capture per tafel
                for wid, info in active_tables.items():
                    bounds = info["bounds"]
                    mon = bounds_to_monitor(bounds)
                    if mon is None:
                        continue

                    img = np.array(sct.grab(mon))  # BGRA
                    # Alpha weggooien
                    if img.shape[2] == 4:
                        img = img[:, :, :3]

                    # eventueel kun je hier nog resizen, maar voor nu: raw
                    # img = cv2.resize(img, (800, 600))

                    # opslagpad
                    table_dir = SAVE_ROOT / f"table_{wid}"
                    ensure_dir(table_dir)

                    # teller
                    cnt = per_window_count.get(wid, 0)
                    if MAX_PER_TABLE is not None and cnt >= MAX_PER_TABLE:
                        continue

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    fname = table_dir / f"{wid}_{timestamp}.png"

                    # cv2 wil BGR, dat is 'ie al
                    cv2.imwrite(str(fname), img)
                    per_window_count[wid] = cnt + 1

                time.sleep(CAPTURE_INTERVAL)

        except KeyboardInterrupt:
            print("\n👋 Gestopt door gebruiker.")
            print("📊 Overzicht per tafel:")
            for wid, cnt in per_window_count.items():
                print(f"  • table_{wid}: {cnt} beelden opgeslagen")


if __name__ == "__main__":
    main()