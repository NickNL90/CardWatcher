import os
from typing import Optional, Tuple, List
from PIL import Image

# Doel: alle relevante kaartdecks onder assets/raw/
# samenvoegen tot één uniforme set in assets/cards
# met naamgeving: {suit}_{rank}.png, bijv. hearts_A.png

# Bronnen (5+ kaartspellen)
SOURCE_DIRS: List[str] = [
    "assets/raw/playing-cards-assets/png",     # realistische kaarten
    "assets/raw/playing-cards",               # grafische kaarten
    "assets/raw/Flat Playing Cards Set",      # Flat deck per suit-map
    "assets/raw/PNG/Cards (large)",           # grote kaarten
    "assets/raw/PNG/Cards (medium)",          # medium
    "assets/raw/PNG/Cards (small)",           # small
]

DST = "assets/cards"
os.makedirs(DST, exist_ok=True)

# Mapping voor rank-namen → uniforme notatie
RANK_SYNONYMS = {
    "ace": "A", "a": "A",
    "jack": "J", "j": "J",
    "queen": "Q", "q": "Q",
    "king": "K", "k": "K",
}

# Mapping voor suits → uniforme notatie
SUIT_SYNONYMS = {
    "clubs": "clubs", "club": "clubs", "c": "clubs",
    "diamonds": "diamonds", "diamond": "diamonds", "d": "diamonds",
    "hearts": "hearts", "heart": "hearts", "h": "hearts",
    "spades": "spades", "spade": "spades", "s": "spades",
}

TARGET_SIZE = (512, 512)   # uniforme kaarten (vierkant canvas)


def normalize_rank(raw: str) -> Optional[str]:
    raw = raw.strip().lower()

    # eerst face-cards (A, J, Q, K)
    if raw in RANK_SYNONYMS:
        return RANK_SYNONYMS[raw]

    # numerieke kaarten, ook met leading zero ("02")
    try:
        val = int(raw)
    except ValueError:
        return None

    if 2 <= val <= 10:
        return str(val)
    return None


def normalize_suit(raw: str) -> Optional[str]:
    raw = raw.strip().lower()
    return SUIT_SYNONYMS.get(raw)


def normalize_card(src_path: str, dst_path: str) -> None:
    """Maakt de kaart vierkant, center-cropped en transparant."""
    img = Image.open(src_path).convert("RGBA")
    w, h = img.size
    s = max(w, h)

    # nieuw canvas
    canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))

    # resize naar uniforme grootte
    canvas = canvas.resize(TARGET_SIZE, Image.LANCZOS)
    canvas.save(dst_path)


def parse_from_filename(fname: str) -> Optional[Tuple[str, str]]:
    """Probeer suit + rank uit bestandsnaam te halen.

    Ondersteunde patronen o.a.:
      - "ace_of_hearts.png"   → hearts_A
      - "10_of_spades.png"    → spades_10
      - "hearts_A.png"        → hearts_A
      - "clubs_10.png"        → clubs_10
      - "card_clubs_02.png"   → clubs_2
    """
    name = os.path.splitext(fname)[0]
    lower = name.lower()

    # Exclude niet-kaarten vroegtijdig
    if any(x in lower for x in ["joker", "back", "dice", "color_", "empty", "question"]):
        return None

    # 1) rank_of_suit (10_of_spades, ace_of_hearts, ...)
    if "_of_" in lower:
        rank_raw, suit_raw = lower.split("_of_", 1)
        rank = normalize_rank(rank_raw)
        suit = normalize_suit(suit_raw)
        if rank and suit:
            return suit, rank

    # 2) eventuele "card_" prefix strippen
    if lower.startswith("card_"):
        lower = lower[len("card_"):]

    parts = lower.split("_")

    # 3) patroon: suit_rank  (clubs_10, hearts_a)
    if len(parts) == 2:
        maybe_suit, maybe_rank = parts
        suit = normalize_suit(maybe_suit)
        rank = normalize_rank(maybe_rank)
        if rank and suit:
            return suit, rank

    return None


def parse_with_path(full_path: str, root: str) -> Optional[Tuple[str, str]]:
    """Combineert bestandsnaam + pad-informatie om suit/rank te vinden.

    Nodig voor decks zoals:
      assets/raw/Flat Playing Cards Set/Clubs/10.png
    waar de suit alleen in de mapnaam zit.
    """
    fname = os.path.basename(full_path)
    rel = os.path.relpath(full_path, root)

    # 1) probeer eerst puur op bestandsnaam
    parsed = parse_from_filename(fname)
    if parsed is not None:
        return parsed

    # 2) suit uit pad, rank uit bestandsnaam (bijv. "10.png" in "Clubs")
    suit_hint: Optional[str] = None
    for part in rel.split(os.sep):
        s_norm = normalize_suit(part)
        if s_norm:
            suit_hint = s_norm

    rank_candidate = os.path.splitext(fname)[0]
    rank_norm = normalize_rank(rank_candidate)

    if suit_hint and rank_norm:
        return suit_hint, rank_norm

    return None


def main() -> None:
    total = 0
    skipped = 0

    for src_root in SOURCE_DIRS:
        if not os.path.isdir(src_root):
            print(f"[!] Bronmap bestaat niet, overslaan: {src_root}")
            continue

        print(f"\n=== Verwerken deck: {src_root} ===")

        for dirpath, _, filenames in os.walk(src_root):
            for fname in filenames:
                if not fname.lower().endswith(".png"):
                    continue

                full_path = os.path.join(dirpath, fname)
                parsed = parse_with_path(full_path, src_root)
                if parsed is None:
                    print("Skipping (geen kaart):", os.path.relpath(full_path, src_root))
                    skipped += 1
                    continue

                suit, rank = parsed
                new_name = f"{suit}_{rank}.png"
                dst_path = os.path.join(DST, new_name)

                # Normaliseer en wegschrijven
                normalize_card(full_path, dst_path)
                total += 1
                print("→", new_name)

    print("\nKlaar! Alle kaarten staan nu uniform in:", DST)
    print(f"Totaal genormaliseerd: {total}, overgeslagen: {skipped}")


if __name__ == "__main__":
    main()