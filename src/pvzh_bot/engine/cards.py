"""PvZ Heroes Plant card knowledge base, tooltip OCR parser, and persistent art hash cache."""

from __future__ import annotations

import difflib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np


CardKind = Literal["plant", "zombie", "trick", "environment"]
TargetType = Literal[
    "plant_lane",
    "zombie_lane",
    "zombie_target",
    "enemy_unit_target",
    "gravestone_target",
    "friendly_plant_target",
    "friendly_unit_target",
    "middle_lane_blast",
    "untargeted_trick",
    "environment_lane",
]


@dataclass(frozen=True)
class CardSpec:
    """Normalized tactical description of a PvZ Heroes Plant card or Superpower."""

    name: str
    cost: int
    kind: CardKind = "plant"
    attack: int = 0
    health: int = 0
    amphibious: bool = False
    team_up: bool = False
    double_strike: bool = False
    bullseye: bool = False
    strikethrough: bool = False
    anti_hero: int = 0
    splash_damage: int = 0
    freeze_on_play: bool = False
    bounce_on_play: bool = False
    bonus_attack: bool = False
    heights_bonus: int = 0
    torchwood: bool = False
    pea_tribe: bool = False
    bean_tribe: bool = False
    scaling_priority: int = 0
    buff_attack: int = 0
    buff_health: int = 0
    direct_damage: int = 0
    draw_cards: int = 0
    target_type: TargetType = "plant_lane"


def _p(
    name: str,
    cost: int,
    attack: int,
    health: int,
    **kwargs: object,
) -> tuple[str, CardSpec]:
    return name.lower(), CardSpec(name=name, cost=cost, kind="plant", attack=attack, health=health, **kwargs)  # type: ignore[arg-type]


def _t(
    name: str,
    cost: int,
    target_type: TargetType,
    **kwargs: object,
) -> tuple[str, CardSpec]:
    return name.lower(), CardSpec(name=name, cost=cost, kind="trick", target_type=target_type, **kwargs)  # type: ignore[arg-type]


def _z(
    name: str,
    cost: int,
    attack: int,
    health: int,
    **kwargs: object,
) -> tuple[str, CardSpec]:
    return name.lower(), CardSpec(
        name=name,
        cost=cost,
        kind="zombie",
        attack=attack,
        health=health,
        target_type="zombie_lane",
        **kwargs,  # type: ignore[arg-type]
    )


def _e(
    name: str,
    cost: int,
    **kwargs: object,
) -> tuple[str, CardSpec]:
    return name.lower(), CardSpec(
        name=name,
        cost=cost,
        kind="environment",
        target_type="environment_lane",
        **kwargs,  # type: ignore[arg-type]
    )


KNOWN_PLANT_CARDS: dict[str, CardSpec] = dict(
    [
        # Green Shadow & Mega-Grow / Smarty Superpowers
        _t("Precision Blast", 1, "middle_lane_blast", direct_damage=5),
        _t("Whirlwind", 1, "untargeted_trick", bounce_on_play=True),
        _t("Big Chill", 1, "zombie_target", freeze_on_play=True, draw_cards=1),
        _t("Embiggen", 1, "friendly_plant_target", buff_attack=2, buff_health=2),
        # 1-cost Plants
        _p("Pea Pod", 1, 1, 1, pea_tribe=True, scaling_priority=2),
        _p("Clique Peas", 1, 1, 1, pea_tribe=True, scaling_priority=1),
        _p("Bonk Choy", 1, 2, 1),
        _p("Lima-Pleurodon", 1, 2, 2, amphibious=True, bean_tribe=True, scaling_priority=2),
        _p("Admiral Navy Bean", 1, 1, 1, amphibious=True, team_up=True, bean_tribe=True, scaling_priority=2),
        _p("Spyris", 1, 2, 1, amphibious=True),
        _p("Shellery", 1, 2, 1, team_up=True),
        _p("Torchwood", 1, 0, 3, team_up=True, torchwood=True, pea_tribe=True),
        _p("Peashooter", 1, 1, 1, pea_tribe=True),
        _p("Weenie Beanie", 1, 1, 1, bean_tribe=True),
        _p("Snowdrop", 1, 1, 2, scaling_priority=2),
        _p("Mars Flytrap", 1, 2, 2),
        _p("Primal Peashooter", 1, 2, 2, pea_tribe=True, bounce_on_play=True),
        _p("Party Thyme", 1, 2, 2, scaling_priority=1),
        _p("Sweet Potato", 1, 0, 3, team_up=True),
        # 2-cost Plants
        _p("Black-Eyed Pea", 2, 2, 2, pea_tribe=True, scaling_priority=3),
        _p("Split Pea", 2, 4, 1, pea_tribe=True),
        _p("Fire Peashooter", 2, 3, 2, pea_tribe=True),
        _p("Sweet Pea", 2, 2, 3, pea_tribe=True),
        _p("Cabbage-Pult", 2, 1, 3, heights_bonus=1),
        _p("Lily of the Valley", 2, 1, 2, scaling_priority=3),
        _p("Tricarrotops", 2, 1, 3, bullseye=True, scaling_priority=3),
        _p("Umbrella Leaf", 2, 0, 1, team_up=True, scaling_priority=1),
        _p("Cosmic Pea", 3, 1, 1, double_strike=True, pea_tribe=True),
        _p("Cosmic Bean", 2, 1, 1, team_up=True, bean_tribe=True),
        _p("Lightning Reed", 2, 1, 2, amphibious=True, splash_damage=1),
        _p("Snow Pea", 2, 2, 2, pea_tribe=True, freeze_on_play=True),
        _p("Rotobaga", 2, 2, 1, amphibious=True),
        _p("Pea Patch", 2, 2, 2, pea_tribe=True, scaling_priority=1),
        # 3-cost Plants
        _p("Repeater", 3, 2, 2, double_strike=True, pea_tribe=True),
        _p("Grow-Shroom", 3, 2, 1, buff_attack=2, buff_health=2),
        _p("Podfather", 3, 2, 2, pea_tribe=True, scaling_priority=3),
        _p("Captain Cucumber", 3, 1, 4, scaling_priority=3),
        _p("Chilly Pepper", 3, 2, 1, freeze_on_play=True),
        _p("Cool Bean", 3, 3, 3, bean_tribe=True, freeze_on_play=True),
        _p("Cattail", 3, 3, 2, amphibious=True),
        _p("Rescue Radish", 3, 3, 4),
        _p("Sportacus", 3, 3, 3),
        _p("Moonbean", 3, 2, 5, bean_tribe=True, scaling_priority=1),
        _p("Sow Magic Beans", 2, 0, 0),
        _p("Muscle Sprout", 3, 3, 2, scaling_priority=2),
        _p("Mayflower", 3, 2, 3, amphibious=True),
        # 4-cost Plants
        _p("Bananasaurus Rex", 4, 3, 3, double_strike=True, scaling_priority=3),
        _p("Snapdragon", 4, 3, 3, amphibious=True, splash_damage=3),
        _p("Skyshooter", 4, 3, 4, pea_tribe=True, heights_bonus=2),
        _p("Navy Bean", 4, 2, 2, amphibious=True, team_up=True, bean_tribe=True),
        _p("Jelly Bean", 4, 4, 3, bean_tribe=True, bounce_on_play=True),
        _p("Repeat Moss", 4, 2, 3, scaling_priority=3),
        _p("Leaf Blower", 4, 3, 4, amphibious=True, bounce_on_play=True),
        _p("Bird of Paradise", 4, 4, 5, amphibious=True, scaling_priority=2),
        _p("Savage Spinach", 4, 3, 6, scaling_priority=2),
        # 5+ cost finishers
        _p("Gatling Pea", 5, 5, 4, double_strike=True, pea_tribe=True),
        _p("Pod Fighter", 5, 3, 4, pea_tribe=True, bonus_attack=True, scaling_priority=2),
        _p("Jumping Bean", 5, 3, 2, bean_tribe=True, bounce_on_play=True),
        _p("Threepeater", 5, 1, 5, pea_tribe=True, splash_damage=1),
        _p("Shooting Starfruit", 5, 2, 2),
        _p("Potted Powerhouse", 5, 3, 3),
        _p("Winter Melon", 6, 4, 5, splash_damage=4, freeze_on_play=True),
        _p("Brainana", 6, 4, 3, amphibious=True, bean_tribe=True),
        _p("Apotatosaurus", 6, 5, 5, scaling_priority=3),
        _p("The Great Zucchini", 9, 7, 7, amphibious=True),
        _p("Dark Matter Dragonfruit", 8, 6, 6, amphibious=True, splash_damage=6),
        # Tricks & Environments
        _t("Iceberg Lettuce", 1, "zombie_target", freeze_on_play=True),
        _t("Banana Peel", 1, "zombie_target", draw_cards=1),
        _t("Vegetation Mutation", 2, "untargeted_trick", buff_attack=2, buff_health=2),
        _t("Grave Mistake", 2, "gravestone_target", bounce_on_play=True, draw_cards=1),
        _t("Flourish", 3, "untargeted_trick", draw_cards=2),
        _t("Fertilize", 3, "friendly_plant_target", buff_attack=3, buff_health=3),
        _t("Spring Bean", 3, "zombie_target", bounce_on_play=True),
        _t("Shrink Ray", 1, "zombie_target"),
        _t("Plant Food", 4, "friendly_plant_target", buff_attack=1, buff_health=1, bonus_attack=True),
        _t("Espresso Fiesta", 8, "friendly_plant_target", bonus_attack=True),
        _t("Tactical Cuke", 6, "untargeted_trick"),
        _e("Coffee Grounds", 2, double_strike=True),
        _e("Planet of the Grapes", 3, draw_cards=1),
        _e("The Red Plant-It", 5, buff_attack=5, buff_health=5),
    ]
)

KNOWN_ZOMBIE_CARDS: dict[str, CardSpec] = dict(
    [
        # 1-cost Zombies
        _z("Quickdraw Con Man", 1, 1, 3, bullseye=True, scaling_priority=3),
        _z("Buried Treasure", 1, 2, 2, scaling_priority=2),
        _z("Chimney Sweep", 1, 2, 1, heights_bonus=1),
        _z("Mini-Ninja", 1, 1, 1, anti_hero=3),
        _z("Headstone Carver", 1, 1, 3, scaling_priority=2),
        _z("Paparazzi Zombie", 1, 1, 1, scaling_priority=2),
        _z("Disconaut", 1, 2, 1, scaling_priority=2),
        _z("Imposter", 1, 2, 1),
        _z("Ducky Tube Zombie", 1, 1, 1, amphibious=True, scaling_priority=1),
        _z("Snorkel Zombie", 1, 2, 1, amphibious=True),
        _z("Arm Wrestler", 1, 2, 2, scaling_priority=2),
        _z("Leprechaun Imp", 1, 2, 2),
        # 2-cost Zombies
        _z("Swashbuckler Zombie", 2, 2, 2, scaling_priority=2),
        _z("Dr. Spacetime", 2, 1, 5, scaling_priority=3),
        _z("Conga Zombie", 2, 2, 2, direct_damage=1),
        _z("Sumo Wrestler", 2, 2, 3),
        _z("Aerobics Instructor", 2, 2, 3, scaling_priority=3),
        _z("Cyborg Zombie", 2, 3, 2),
        _z("Fishy Imp", 2, 3, 1, amphibious=True),
        _z("Toxic Waste Imp", 2, 2, 2, amphibious=True, scaling_priority=2),
        # 3-cost Zombies
        _z("Imp Commander", 3, 2, 4, scaling_priority=2),
        _z("Line Dancing Zombie", 3, 3, 1, strikethrough=True),
        _z("Exploding Imp", 3, 6, 1),
        _z("Moonwalker", 3, 2, 2, heights_bonus=2),
        _z("Kite Flyer", 3, 1, 3, draw_cards=1),
        _z("Mascot Imp", 3, 1, 4, scaling_priority=3),
        # 4+ cost Zombies
        _z("Space Cowboy", 4, 3, 5, amphibious=True, strikethrough=True, scaling_priority=3),
        _z("Pogo Bouncer", 4, 2, 2, bounce_on_play=True),
        _z("Flamenco Zombie", 5, 3, 2),
        _z("Mixed-Up Gravedigger", 5, 5, 5),
        _z("Supernova Gargantuar", 5, 5, 7),
        _z("Trickster", 10, 6, 6, bonus_attack=True),
        # Zombie Tricks / Spells & Superpowers
        _t("Bungee Plumber", 1, "enemy_unit_target", direct_damage=2),
        _t("Rolling Stone", 1, "enemy_unit_target", direct_damage=6),
        _t("Nibble", 1, "enemy_unit_target", direct_damage=1),
        _t("Healthy Treat", 1, "friendly_unit_target", buff_attack=1, buff_health=3),
        _t("Smoke Bomb", 1, "friendly_unit_target", buff_attack=1, buff_health=1),
        _t("Teleport", 1, "untargeted_trick", draw_cards=1),
        _t("Electrobolt", 1, "enemy_unit_target", direct_damage=3),
        _t("Super Stench", 1, "untargeted_trick", draw_cards=1),
        _t("Cut Down to Size", 1, "enemy_unit_target", direct_damage=9),
        _t("Carried Away", 1, "friendly_unit_target", buff_attack=1, buff_health=1, bonus_attack=True),
        _t("Brute Strength", 1, "friendly_unit_target", buff_attack=3, buff_health=0),
        _t("Possessed", 1, "friendly_unit_target", buff_attack=0, buff_health=2),
        _t("Lurch for Lunch", 2, "friendly_unit_target", bonus_attack=True),
        _t("Beam Me Up", 2, "zombie_lane", attack=2, health=3),
        _t("Final Mission", 2, "enemy_unit_target", direct_damage=4),
        _t("Rocket Science", 3, "enemy_unit_target", direct_damage=9),
        _t("Fun-Dead Raiser", 3, "untargeted_trick", draw_cards=2),
        _t("Going Viral", 3, "untargeted_trick", buff_attack=1, buff_health=1, draw_cards=1),
        _t("Vitamin Z", 3, "friendly_unit_target", buff_attack=3, buff_health=3),
        _t("Fruitcake", 2, "enemy_unit_target", direct_damage=7),
        _t("Exploding Fruitcake", 2, "enemy_unit_target", direct_damage=7),
        _t("Locust Swarm", 5, "enemy_unit_target", direct_damage=12),
        _t("Maniacal Laugh", 6, "friendly_unit_target", buff_attack=5, buff_health=5),
        _t("Bad Moon Rising", 7, "untargeted_trick"),
        # Zombie Environments
        _e("Graveyard", 1),
        _e("Black Hole", 1),
        _e("Trapper Territory", 1, direct_damage=1),
        _e("Total Eclipse", 2),
        _e("Ice Moon", 1, freeze_on_play=True),
        _e("Area 22", 3, buff_attack=2, buff_health=2),
        _e("Medulla Nebula", 3),
        _e("Moon Base Z", 3),
        _e("Laser Base Alpha", 3, strikethrough=True),
    ]
)

KNOWN_CARDS: dict[str, CardSpec] = {**KNOWN_PLANT_CARDS, **KNOWN_ZOMBIE_CARDS}


def lookup_card_by_name(raw_name: str) -> Optional[CardSpec]:
    """Match a card name exactly or fuzzily against the known PvZ Heroes library."""
    cleaned = " ".join(raw_name.strip().split()).lower()
    if not cleaned:
        return None
    if cleaned in KNOWN_CARDS:
        return KNOWN_CARDS[cleaned]
    matches = difflib.get_close_matches(cleaned, KNOWN_CARDS.keys(), n=1, cutoff=0.76)
    if matches:
        return KNOWN_CARDS[matches[0]]
    return None


def parse_card_from_tooltip_ocr(
    ocr_lines: list[str],
    *,
    fallback_cost: int = 1,
    fallback_attack: int = 0,
    fallback_health: int = 0,
    is_unit_hint: bool = True,
) -> CardSpec:
    """Build or look up a CardSpec from in-game tooltip OCR text."""
    joined = " ".join(line.strip() for line in ocr_lines if line.strip())
    lowered = joined.lower()

    for line in ocr_lines[:3]:
        found = lookup_card_by_name(line)
        if found is not None:
            return found

    # Fuzzy scan n-grams against known card names
    for name_key, spec in KNOWN_CARDS.items():
        if name_key in lowered:
            return spec

    kind: CardKind = "plant" if is_unit_hint else "trick"
    if is_unit_hint and "zombie" in lowered and "plant" not in lowered.split("-")[0]:
        kind = "zombie"
    target_type: TargetType = "zombie_lane" if kind == "zombie" else ("plant_lane" if kind == "plant" else "untargeted_trick")
    if "environment" in lowered:
        kind = "environment"
        target_type = "environment_lane"
    elif kind == "trick":
        if "middle lane" in lowered or "precision blast" in lowered:
            target_type = "middle_lane_blast"
        elif "gravestone" in lowered:
            target_type = "gravestone_target"
        elif "destroy a plant" in lowered or "damage to a plant" in lowered or "do " in lowered and "damage" in lowered:
            target_type = "enemy_unit_target"
        elif "a zombie" in lowered or "that zombie" in lowered:
            if "gets +" in lowered or "bonus attack" in lowered or "move a zombie" in lowered:
                target_type = "friendly_unit_target"
            else:
                target_type = "zombie_target"
        elif "a plant" in lowered and (
            "+" in lowered or "bonus attack" in lowered or "heal" in lowered
        ):
            target_type = "friendly_plant_target"

    # Match common ability text when the card title was not captured in the tooltip
    ability_matches: tuple[tuple[CardKind, tuple[str, ...], str], ...] = (
        ("trick", ("bounce a random zombie",), "Whirlwind"),
        ("trick", ("5 damage in the middle lane", "middle lane"), "Precision Blast"),
        ("trick", ("freeze a zombie", "draw a card"), "Big Chill"),
        ("trick", ("a plant gets +3",), "Fertilize"),
        ("trick", ("a plant gets",), "Embiggen"),
        ("plant", ("when you play a pea", "+2/+2"), "Podfather"),
        ("plant", ("gets +1/+1 when a zombie trick",), "Black-Eyed Pea"),
        ("trick", ("draw two cards", "draw 2 cards"), "Flourish"),
        ("plant", ("gains +1/+1 each turn", "gets +1/+1 at the start"), "Pea Pod"),
        ("plant", ("peas in this lane get +2",), "Torchwood"),
        ("trick", ("freeze a zombie",), "Iceberg Lettuce"),
        ("trick", ("bounce a zombie",), "Spring Bean"),
        ("trick", ("bounce a gravestone",), "Grave Mistake"),
        ("trick", ("does a bonus attack",), "Plant Food"),
    )
    for expected_kind, keywords, card_name in ability_matches:
        if kind == expected_kind and all(kw in lowered for kw in keywords) and card_name.lower() in KNOWN_CARDS:
            return KNOWN_CARDS[card_name.lower()]

    non_digit_lines = [
        line.strip()
        for line in ocr_lines
        if line.strip() and not line.strip().lstrip("+-").isdigit() and len(line.strip()) >= 3
    ]
    fallback_name = non_digit_lines[0] if non_digit_lines else "Unknown Card"

    return CardSpec(
        name=fallback_name,
        cost=max(0, fallback_cost),
        kind=kind,
        attack=max(0, fallback_attack),
        health=max(0, fallback_health),
        amphibious="amphibious" in lowered,
        team_up="team-up" in lowered or "team up" in lowered,
        double_strike="double strike" in lowered,
        bullseye="bullseye" in lowered,
        strikethrough="strikethrough" in lowered,
        freeze_on_play="freeze" in lowered,
        bounce_on_play="bounce" in lowered,
        bonus_attack="bonus attack" in lowered,
        heights_bonus=2 if "heights" in lowered else 0,
        pea_tribe="pea" in lowered,
        bean_tribe="bean" in lowered,
        scaling_priority=2 if ("dino-roar" in lowered or "gains +" in lowered or "gets +" in lowered) else 0,
        draw_cards=2 if "draw two" in lowered or "draw 2" in lowered else (1 if "draw a card" in lowered else 0),
        target_type=target_type,
    )


def compute_art_signature(crop_bgr: np.ndarray) -> tuple[str, list[float]]:
    """Compute a 64-bit dHash hex string + 16-bin normalized HSV signature for card art."""
    if crop_bgr.size == 0:
        return "0" * 16, [0.0] * 16

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    dhash_hex = f"{val:016x}"

    hsv = cv2.cvtColor(cv2.resize(crop_bgr, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten()
    vec = np.concatenate([hist_h, hist_s]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return dhash_hex, [round(float(x), 4) for x in vec.tolist()]


def _hamming_hex(hex_a: str, hex_b: str) -> int:
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except ValueError:
        return 64


class CardArtCache:
    """Persistent visual cache mapping card artwork signatures to CardSpec objects."""

    def __init__(self, cache_path: Path = Path("runs/card_cache.json")) -> None:
        self.cache_path = cache_path
        self._entries: dict[str, dict[str, object]] = {}
        self._load()

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = {
                    k: v
                    for k, v in raw.items()
                    if isinstance(v, dict)
                    and isinstance(v.get("spec"), dict)
                    and str(v["spec"].get("name", "")).strip()
                    and not str(v["spec"].get("name", "")).strip().lstrip("+-").isdigit()
                    and str(v["spec"].get("name", "")) != "Unknown Card"
                }
        except Exception:
            self._entries = {}

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")

    def lookup(self, crop_bgr: np.ndarray, *, max_hamming: int = 8) -> Optional[CardSpec]:
        if crop_bgr.size == 0 or not self._entries:
            return None
        dhash, hsv_vec = compute_art_signature(crop_bgr)
        best_spec: Optional[CardSpec] = None
        best_score = 1e9

        vec_np = np.asarray(hsv_vec, dtype=np.float32)
        for entry in self._entries.values():
            entry_hash = str(entry.get("dhash", ""))
            dist = _hamming_hex(dhash, entry_hash)
            if dist > max_hamming:
                continue
            entry_vec = np.asarray(entry.get("hsv", []), dtype=np.float32)
            hsv_dist = float(np.linalg.norm(vec_np - entry_vec)) if entry_vec.shape == vec_np.shape else 1.0
            if hsv_dist > 0.45:
                continue
            combined = dist + hsv_dist * 4.0
            if combined < best_score:
                spec_dict = entry.get("spec")
                if isinstance(spec_dict, dict):
                    try:
                        best_spec = CardSpec(**spec_dict)  # type: ignore[arg-type]
                        best_score = combined
                    except TypeError:
                        continue
        return best_spec

    def put(self, crop_bgr: np.ndarray, spec: CardSpec) -> None:
        if crop_bgr.size == 0:
            return
        clean_name = spec.name.strip()
        if not clean_name or clean_name.lstrip("+-").isdigit() or clean_name == "Unknown Card":
            return
        dhash, hsv_vec = compute_art_signature(crop_bgr)
        self._entries[dhash] = {
            "dhash": dhash,
            "hsv": hsv_vec,
            "spec": asdict(spec),
        }
        self._save()
