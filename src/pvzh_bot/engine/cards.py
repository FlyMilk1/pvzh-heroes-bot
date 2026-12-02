"""PvZ Heroes Plant card knowledge base, tooltip OCR parser, and persistent art hash cache."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, fields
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
    """Normalized tactical description of a PvZ Heroes Plant/Zombie card or Superpower."""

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
    deadly: bool = False
    frenzy: bool = False
    gravestone: bool = False
    armored: int = 0
    overshoot: int = 0
    anti_hero: int = 0
    splash_damage: int = 0
    freeze_on_play: bool = False
    bounce_on_play: bool = False
    bonus_attack: bool = False
    move_unit: bool = False
    heights_bonus: int = 0
    torchwood: bool = False
    pea_tribe: bool = False
    bean_tribe: bool = False
    scaling_priority: int = 0
    buff_attack: int = 0
    buff_health: int = 0
    direct_damage: int = 0
    draw_cards: int = 0
    heal_hero: int = 0
    team_buff: bool = False
    aoe_enemy: bool = False
    can_target_hero: bool = False
    max_target_attack: Optional[int] = None
    min_target_attack: Optional[int] = None
    target_type: TargetType = "plant_lane"
    tribes: tuple[str, ...] = ()
    fusion: bool = False
    fusion_grants_amphibious: bool = False
    fusion_buff_attack: int = 0
    fusion_buff_health: int = 0
    fusion_bonus_attack: bool = False
    fusion_conjure: bool = False
    fusion_frenzy: bool = False
    fusion_overshoot: int = 0
    fusion_destroy_enemy: bool = False
    conjures: bool = False
    conjure_discount_aura: bool = False
    gravestone_synergy: bool = False
    tribe_synergy: str = ""
    ramp_brains: int = 0


_CARD_SPEC_FIELD_NAMES = {f.name for f in fields(CardSpec)}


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
        _p("Pea Pod", 1, 1, 1, pea_tribe=True, scaling_priority=2, tribes=("pea",)),
        _p("Clique Peas", 1, 1, 1, pea_tribe=True, scaling_priority=1, tribes=("pea", "bean")),
        _p("Bonk Choy", 1, 2, 1, tribes=("leafy",)),
        _p("Lily Pad", 1, 0, 1, amphibious=True, scaling_priority=1, fusion=True, fusion_grants_amphibious=True, fusion_conjure=True, conjures=True, tribes=("leafy",)),
        _p("Lima-Pleurodon", 1, 2, 2, amphibious=True, bean_tribe=True, scaling_priority=2, tribes=("bean", "animal")),
        _p("Admiral Navy Bean", 1, 1, 1, amphibious=True, team_up=True, bean_tribe=True, scaling_priority=2, tribe_synergy="bean", tribes=("bean",)),
        _p("Spyris", 1, 2, 1, amphibious=True, tribes=("flower", "root")),
        _p("Shellery", 1, 2, 1, team_up=True, tribes=("leafy",)),
        _p("Torchwood", 1, 0, 3, team_up=True, torchwood=True, pea_tribe=True, tribes=("tree",)),
        _p("Peashooter", 1, 1, 1, pea_tribe=True, tribes=("pea",)),
        _p("Weenie Beanie", 1, 1, 1, bean_tribe=True, tribes=("bean",)),
        _p("Snowdrop", 1, 1, 2, scaling_priority=2, tribes=("flower",)),
        _p("Mars Flytrap", 1, 2, 2, tribes=("flytrap",)),
        _p("Primal Peashooter", 1, 2, 2, pea_tribe=True, bounce_on_play=True, tribes=("pea",)),
        _p("Party Thyme", 1, 2, 2, scaling_priority=1, tribes=("leafy",)),
        _p("Sweet Potato", 1, 0, 3, team_up=True, tribes=("root",)),
        # 2-cost Plants
        _p("Black-Eyed Pea", 2, 2, 2, pea_tribe=True, scaling_priority=3, tribes=("pea", "bean")),
        _p("Split Pea", 2, 4, 1, pea_tribe=True, tribes=("pea",)),
        _p("Fire Peashooter", 2, 3, 2, pea_tribe=True, tribes=("pea",)),
        _p("Sweet Pea", 2, 2, 3, pea_tribe=True, tribes=("pea",)),
        _p("Cabbage-Pult", 2, 1, 3, heights_bonus=1, tribes=("leafy",)),
        _p("Lily of the Valley", 2, 1, 2, scaling_priority=3, tribes=("flower",)),
        _p("Tricarrotops", 2, 1, 3, bullseye=True, scaling_priority=3, tribes=("root", "animal")),
        _p("Umbrella Leaf", 2, 0, 1, team_up=True, scaling_priority=1, tribes=("leafy",)),
        _p("Eyespore", 2, 2, 1, fusion=True, fusion_destroy_enemy=True, tribes=("mushroom",)),
        _p("Cosmic Pea", 3, 1, 1, double_strike=True, pea_tribe=True, conjures=True, tribes=("pea",)),
        _p("Cosmic Bean", 2, 1, 1, team_up=True, bean_tribe=True, conjures=True, tribes=("bean",)),
        _p("Lightning Reed", 2, 1, 2, amphibious=True, splash_damage=1, tribes=("flower",)),
        _p("Snow Pea", 2, 2, 2, pea_tribe=True, freeze_on_play=True, tribes=("pea",)),
        _p("Rotobaga", 2, 2, 1, amphibious=True, tribes=("root",)),
        _p("Pea Patch", 2, 2, 2, pea_tribe=True, scaling_priority=1, fusion=True, fusion_buff_attack=2, fusion_buff_health=2, tribes=("pea", "leafy")),
        # 3-cost Plants
        _p("Repeater", 3, 2, 2, double_strike=True, pea_tribe=True, tribes=("pea",)),
        _p("Grow-Shroom", 3, 2, 1, buff_attack=2, buff_health=2, tribes=("mushroom",)),
        _p("Podfather", 3, 2, 2, pea_tribe=True, scaling_priority=3, tribe_synergy="pea", tribes=("pea",)),
        _p("Captain Cucumber", 3, 1, 4, scaling_priority=3, conjures=True, conjure_discount_aura=True, tribes=("fruit",)),
        _p("Pumpkin Shell", 3, 2, 4, fusion=True, fusion_buff_attack=2, fusion_buff_health=4, tribes=("squash",)),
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
        # 0-cost Zombies
        _z("Swabbie", 0, 1, 1, amphibious=True, tribes=("imp", "pirate")),
        _z("Goat", 0, 1, 1, tribes=("pet",)),
        # 1-cost Zombies
        _z("Quickdraw Con Man", 1, 1, 3, bullseye=True, scaling_priority=3, tribes=("pirate", "monster")),
        _z("Buried Treasure", 1, 2, 2, scaling_priority=2, fusion=True, fusion_conjure=True, conjures=True, tribes=("pirate", "history")),
        _z("Chimney Sweep", 1, 2, 1, heights_bonus=1, tribes=("mustache", "professional")),
        _z("Mini-Ninja", 1, 1, 1, anti_hero=3),
        _z("Headstone Carver", 1, 1, 3, scaling_priority=2, gravestone_synergy=True, tribes=("mustache",)),
        _z("Paparazzi Zombie", 1, 1, 1, scaling_priority=2, tribes=("professional",)),
        _z("Disconaut", 1, 2, 1, scaling_priority=2, tribes=("dancing", "science")),
        _z("Imposter", 1, 2, 1, conjures=True, tribes=("imp", "mustache")),
        _z("Ducky Tube Zombie", 1, 1, 1, amphibious=True, scaling_priority=1, tribes=("pet",)),
        _z("Snorkel Zombie", 1, 2, 1, amphibious=True),
        _z("Arm Wrestler", 1, 2, 2, scaling_priority=2, tribes=("sports",)),
        _z("Leprechaun Imp", 1, 2, 2, tribes=("imp",)),
        _z("Cardboard Robot Zombie", 1, 1, 1, tribes=("science",)),
        _z("Mustache Waxer", 1, 2, 2, scaling_priority=2, tribe_synergy="mustache", ramp_brains=1, tribes=("mustache",)),
        _z("Neutron Imp", 1, 2, 2, scaling_priority=2, tribes=("imp", "science")),
        _z("Grave Robber", 1, 2, 2, bullseye=True, scaling_priority=2, gravestone_synergy=True, tribes=("pirate",)),
        _z("Interdimensional Zombie", 1, 2, 2, scaling_priority=1, tribes=("science",)),
        _z("Cheese Cutter", 1, 2, 2, scaling_priority=3, conjures=True, tribes=("gourmet", "mustache")),
        _z("Dog Walker", 1, 2, 2, tribes=("pet",)),
        _z("Tennis Champ", 1, 1, 1, tribes=("sports",)),
        _z("Unlife of the Party", 1, 1, 1, scaling_priority=2, tribes=("dancing",)),
        _z("Backup Dancer", 1, 1, 1, tribes=("dancing", "mustache")),
        _z("Imp", 1, 1, 1, tribes=("imp",)),
        _z("Iron Boarder", 1, 2, 3, bullseye=True, tribes=("imp", "sports")),
        # 2-cost Zombies
        _z("Swashbuckler Zombie", 2, 2, 2, gravestone=True, scaling_priority=2, tribe_synergy="pirate", tribes=("pirate",)),
        _z("Imp-Throwing Imp", 2, 1, 3, scaling_priority=1, tribes=("imp",)),
        _z("Space Cadet", 2, 2, 3, tribes=("science",)),
        _z("Dr. Spacetime", 2, 1, 5, scaling_priority=3, conjures=True, conjure_discount_aura=True, tribes=("science", "mustache")),
        _z("Teleportation Zombie", 2, 1, 5, gravestone=True, bullseye=True, scaling_priority=3, tribes=("science",)),
        _z("Conga Zombie", 2, 2, 2, gravestone=True, direct_damage=1, tribes=("dancing",)),
        _z("Sumo Wrestler", 2, 2, 3, gravestone=True, tribes=("sports",)),
        _z("Aerobics Instructor", 2, 2, 3, scaling_priority=3, tribes=("dancing",)),
        _z("Cyborg Zombie", 2, 3, 2, tribes=("science",)),
        _z("Fishy Imp", 2, 3, 1, amphibious=True, tribes=("imp",)),
        _z("Toxic Waste Imp", 2, 2, 2, amphibious=True, deadly=True, scaling_priority=2, tribe_synergy="imp", tribes=("imp",)),
        _z("Monkey Smuggler", 2, 2, 3, gravestone=True, tribes=("pirate", "pet")),
        _z("Ice Pirate", 2, 3, 1, gravestone=True, tribes=("pirate",)),
        _z("Hot Dog Imp", 2, 2, 2, strikethrough=True, tribes=("imp", "gourmet")),
        _z("Cell Phone Zombie", 2, 1, 1, draw_cards=1, tribes=("professional",)),
        _z("Pool Shark", 2, 3, 1, bullseye=True, tribes=("sports", "mustache")),
        _z("Zombie's Best Friend", 2, 2, 1, tribes=("pet",)),
        _z("Cosmic Scientist", 2, 1, 2, bullseye=True, conjures=True, tribes=("science",)),
        _z("Synchronized Swimmer", 2, 2, 2, amphibious=True, tribes=("sports",)),
        _z("Disco Dance Floor", 2, 0, 3, overshoot=3, fusion=True, fusion_overshoot=3, tribes=("dancing", "science")),
        _z("Flag Zombie", 2, 1, 3, scaling_priority=2, tribes=("professional",)),
        _z("Pied Piper", 2, 2, 1, gravestone=True, tribes=("dancing", "mustache")),
        _z("Cuckoo Zombie", 2, 4, 1, tribes=("clock",)),
        _z("Newspaper Zombie", 2, 1, 4, gravestone=True, scaling_priority=1, tribes=("professional",)),
        # 3-cost Zombies
        _z("Imp Commander", 3, 2, 4, scaling_priority=2, tribe_synergy="imp", tribes=("imp",)),
        _z("Line Dancing Zombie", 3, 3, 1, gravestone=True, strikethrough=True, tribes=("dancing",)),
        _z("Exploding Imp", 3, 6, 1, gravestone=True, tribes=("imp",)),
        _z("Moonwalker", 3, 2, 2, heights_bonus=2, tribes=("science",)),
        _z("Kite Flyer", 3, 1, 3, gravestone=True, draw_cards=1, tribes=("history", "science")),
        _z("Mascot Imp", 3, 1, 4, scaling_priority=3, tribe_synergy="sports", tribes=("imp", "sports")),
        _z("Team Mascot", 3, 1, 4, scaling_priority=3, tribe_synergy="sports", tribes=("imp", "sports")),
        _z("Brain Vendor", 3, 2, 1, scaling_priority=1, ramp_brains=3, tribes=("gourmet",)),
        _z("Wormhole Gatekeeper", 3, 2, 5, bullseye=True, scaling_priority=2, tribes=("science", "history")),
        _z("Mustache Monument", 3, 1, 5, scaling_priority=1, fusion=True, fusion_bonus_attack=True, tribes=("mustache", "history")),
        _z("Lost Colosseum", 3, 2, 3, fusion=True, fusion_buff_attack=2, fusion_buff_health=3, fusion_frenzy=True, tribes=("history", "sports")),
        _z("Duckstache", 3, 3, 2, scaling_priority=2, conjures=True, tribes=("pet", "mustache")),
        _z("Cosmic Yeti", 3, 3, 3, scaling_priority=2, conjures=True, tribes=("pet", "monster")),
        _z("Gentleman Zombie", 3, 2, 2, gravestone=True, scaling_priority=3, tribes=("mustache", "party")),
        _z("Electrician", 3, 2, 2, gravestone=True, bonus_attack=True, tribes=("science", "mustache")),
        _z("Regifting Zombie", 3, 3, 2, draw_cards=2, tribes=("pirate", "party")),
        _z("Stealthy Imp", 3, 2, 2, gravestone=True, anti_hero=4, tribes=("imp",)),
        _z("Smelly Zombie", 3, 2, 4, gravestone=True, deadly=True, tribes=("pet",)),
        _z("Space Pirate", 3, 3, 2, anti_hero=2, tribes=("pirate",)),
        _z("Cosmic Imp", 3, 1, 1, amphibious=True, deadly=True, conjures=True, tribes=("imp",)),
        _z("Cosmic Sports Star", 3, 2, 2, conjures=True, tribes=("sports",)),
        _z("Loudmouth", 3, 1, 1, gravestone=True, buff_attack=2, buff_health=2, tribes=("dancing",)),
        _z("Dolphin Rider", 3, 3, 2, amphibious=True, tribes=("pet",)),
        _z("Jester", 3, 1, 5, gravestone=True, tribes=("dancing",)),
        # 4+ cost Zombies
        _z("Space Cowboy", 4, 3, 5, amphibious=True, strikethrough=True, scaling_priority=3, tribes=("imp", "science")),
        _z("Pogo Bouncer", 4, 2, 2, gravestone=True, bounce_on_play=True, tribes=("sports",)),
        _z("Barrel Roller Zombie", 4, 3, 3, deadly=True, tribes=("pirate",)),
        _z("Firefighter", 4, 4, 5, gravestone=True, tribes=("professional",)),
        _z("Tomb Raiser Zombie", 4, 3, 4, gravestone=True, scaling_priority=2, tribes=("history",)),
        _z("Mountain Climber", 4, 2, 2, bullseye=True, heights_bonus=2, tribes=("sports",)),
        _z("Mad Chemist", 4, 3, 5, gravestone=True, scaling_priority=2, conjures=True, tribes=("science",)),
        _z("Cosmic Dancer", 4, 2, 3, overshoot=2, conjures=True, tribes=("dancing",)),
        _z("Drum Major", 4, 4, 4, tribes=("dancing",)),
        _z("Overstuffed Zombie", 4, 4, 4, frenzy=True, tribes=("gourmet", "mustache")),
        _z("Zombie Coach", 4, 3, 3, tribes=("sports",)),
        _z("Flamenco Zombie", 5, 3, 2, tribes=("dancing",)),
        _z("Mixed-Up Gravedigger", 5, 5, 5, gravestone=True, gravestone_synergy=True, tribes=("mustache", "monster")),
        _z("Cosmic All-Star", 5, 4, 5, armored=1, conjures=True, tribes=("sports",)),
        _z("Supernova Gargantuar", 5, 5, 7, frenzy=True, tribes=("science", "gargantuar")),
        _z("Blowgun Imp", 5, 3, 3, amphibious=True, deadly=True, bounce_on_play=True, tribes=("imp",)),
        _z("Surprise Gargantuar", 5, 5, 6, gravestone=True, tribes=("gargantuar",)),
        _z("Gadget Scientist", 5, 2, 3, bonus_attack=True, tribe_synergy="science", tribes=("science", "mustache")),
        _z("Shieldcrusher Viking", 5, 7, 5, bullseye=True, tribes=("pirate", "mustache")),
        _z("Cryo-Yeti", 5, 3, 4, gravestone=True, freeze_on_play=True, tribes=("pet", "monster")),
        _z("Smashing Gargantuar", 5, 5, 5, frenzy=True, tribes=("gargantuar",)),
        _z("Wizard Gargantuar", 6, 6, 7, bullseye=True, tribes=("mustache", "gargantuar")),
        _z("Deep Sea Gargantuar", 6, 7, 8, amphibious=True, tribes=("pet", "gargantuar")),
        _z("Zombot Plank Walker", 8, 6, 6, amphibious=True, tribes=("pirate", "science")),
        _z("Zombot 1000", 9, 9, 9, aoe_enemy=True, tribes=("science",)),
        _z("Trickster", 10, 6, 6, bonus_attack=True, tribes=("mustache",)),
        # Zombie Tricks / Spells & Superpowers
        _t("Bungee Plumber", 1, "enemy_unit_target", direct_damage=2, can_target_hero=True),
        _t("Rolling Stone", 1, "enemy_unit_target", direct_damage=99, max_target_attack=2),
        _t("Nibble", 1, "enemy_unit_target", direct_damage=1, heal_hero=2),
        _t("Healthy Treat", 1, "friendly_unit_target", buff_attack=1, buff_health=3),
        _t("Smoke Bomb", 1, "friendly_unit_target", buff_attack=1, move_unit=True),
        _t("Teleport", 1, "untargeted_trick", draw_cards=1),
        _t("Telepathy", 1, "untargeted_trick", draw_cards=2),
        _t("Eureka", 1, "untargeted_trick", draw_cards=3),
        _t("Electrobolt", 1, "enemy_unit_target", direct_damage=3),
        _t("Stayin' Alive", 1, "enemy_unit_target", direct_damage=3, heal_hero=3),
        _t("Missile Madness", 1, "enemy_unit_target", direct_damage=3),
        _t("Super Stench", 1, "untargeted_trick", deadly=True, team_buff=True, draw_cards=1),
        _t("Cut Down to Size", 1, "enemy_unit_target", direct_damage=99, min_target_attack=5),
        _t("Carried Away", 1, "friendly_unit_target", bonus_attack=True, move_unit=True),
        _t("In-Crypted", 1, "friendly_unit_target", gravestone=True, draw_cards=1),
        _t("Brute Strength", 1, "friendly_unit_target", buff_attack=3, buff_health=0),
        _t("Possessed", 1, "friendly_unit_target", buff_attack=0, buff_health=2, frenzy=True),
        _t("Rock Wall", 1, "friendly_unit_target", buff_attack=0, buff_health=5),
        _t("Galvanize", 1, "friendly_unit_target", buff_attack=2, buff_health=2),
        _t("Heroic Health", 1, "untargeted_trick", heal_hero=6),
        _t("Acid Rain", 1, "untargeted_trick", aoe_enemy=True, direct_damage=1),
        _t("Frozen Tundra", 1, "untargeted_trick", freeze_on_play=True, aoe_enemy=True),
        _t("Dolphinado", 1, "untargeted_trick", bounce_on_play=True),
        _t("Summoning", 1, "zombie_lane", attack=2, health=2),
        _t("Dance Off", 1, "zombie_lane", attack=1, health=1),
        _t("Octo-Pult", 1, "zombie_lane", attack=3, health=2, amphibious=True),
        _t("Camel Crossing", 1, "untargeted_trick", buff_health=2, team_buff=True),
        _t("Leftovers", 1, "untargeted_trick", buff_attack=1, buff_health=1, team_buff=True),
        _t("Lurch for Lunch", 2, "friendly_unit_target", bonus_attack=True),
        _t("Beam Me Up", 2, "zombie_lane", attack=2, health=3),
        _t("Frosty Mustache", 2, "enemy_unit_target", freeze_on_play=True, draw_cards=1, conjures=True, tribes=("mustache",)),
        _t("Terrify", 2, "enemy_unit_target", draw_cards=1),
        _t("Final Mission", 2, "enemy_unit_target", direct_damage=4),
        _t("Fruitcake", 2, "enemy_unit_target", direct_damage=7),
        _t("Exploding Fruitcake", 2, "enemy_unit_target", direct_damage=7),
        _t("Cryo-Brain", 2, "untargeted_trick", scaling_priority=2),
        _t("Rocket Science", 3, "enemy_unit_target", direct_damage=99, min_target_attack=4),
        _t("Backyard Bounce", 3, "enemy_unit_target", bounce_on_play=True),
        _t("Weed Spray", 3, "untargeted_trick", aoe_enemy=True, direct_damage=99, max_target_attack=2),
        _t("Zombot's Wrath", 3, "enemy_unit_target", direct_damage=3, can_target_hero=True),
        _t("Fun-Dead Raiser", 3, "untargeted_trick", draw_cards=2),
        _t("Going Viral", 3, "untargeted_trick", buff_attack=1, buff_health=1, frenzy=True, team_buff=True, draw_cards=1),
        _t("Vitamin Z", 3, "friendly_unit_target", buff_attack=3, buff_health=3),
        _t("The Chickening", 4, "untargeted_trick", aoe_enemy=True, direct_damage=2),
        _t("Thinking Cap", 4, "untargeted_trick", draw_cards=2, conjures=True),
        _t("Monster Mash", 5, "untargeted_trick", buff_attack=2, buff_health=2, team_buff=True),
        _t("Locust Swarm", 5, "enemy_unit_target", direct_damage=99),
        _t("Hail-a-Copter", 6, "zombie_lane", attack=6, health=5),
        _t("Maniacal Laugh", 6, "friendly_unit_target", buff_attack=5, buff_health=5, frenzy=True),
        _t("Bad Moon Rising", 7, "untargeted_trick", team_buff=True),
        # Zombie Environments
        _e("Graveyard", 1, buff_attack=1, gravestone_synergy=True),
        _e("Black Hole", 1),
        _e("Trapper Territory", 1, direct_damage=1),
        _e("Total Eclipse", 2, direct_damage=1),
        _e("Ice Moon", 1, freeze_on_play=True),
        _e("Transformation Station", 2, scaling_priority=3),
        _e("Cone Zone", 2, buff_health=3),
        _e("Area 22", 3, buff_attack=2, buff_health=2, frenzy=True),
        _e("Medulla Nebula", 3, scaling_priority=3, ramp_brains=2),
        _e("Moon Base Z", 3, overshoot=3),
        _e("Laser Base Alpha", 3, strikethrough=True, deadly=True),
    ]
)

KNOWN_CARDS: dict[str, CardSpec] = {**KNOWN_PLANT_CARDS, **KNOWN_ZOMBIE_CARDS}


def _card_pool_for_side(side: Optional[str]) -> dict[str, CardSpec]:
    if side == "zombies":
        return KNOWN_ZOMBIE_CARDS
    if side == "plants":
        return KNOWN_PLANT_CARDS
    return KNOWN_CARDS


def lookup_card_by_name(raw_name: str, *, side: Optional[str] = None) -> Optional[CardSpec]:
    """Match a card name exactly or fuzzily against the known PvZ Heroes library."""
    cleaned = " ".join(raw_name.strip().split()).lower()
    if not cleaned:
        return None
    pool = _card_pool_for_side(side)
    if cleaned in pool:
        return pool[cleaned]
    matches = difflib.get_close_matches(cleaned, pool.keys(), n=1, cutoff=0.76)
    if matches:
        return pool[matches[0]]
    return None


def parse_card_from_tooltip_ocr(
    ocr_lines: list[str],
    *,
    fallback_cost: int = 1,
    fallback_attack: int = 0,
    fallback_health: int = 0,
    is_unit_hint: bool = True,
    side: Optional[str] = None,
) -> CardSpec:
    """Build or look up a CardSpec from in-game tooltip OCR text."""
    joined = " ".join(line.strip() for line in ocr_lines if line.strip())
    lowered = joined.lower()
    pool = _card_pool_for_side(side)

    for line in ocr_lines[:6]:
        found = lookup_card_by_name(line, side=side)
        if found is not None:
            return found

    # Match longest known card names first with word boundaries so short names like "Imp"
    # cannot hijack longer names like "Imp-Throwing Imp".
    for name_key in sorted(pool.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(name_key)}\b", lowered):
            return pool[name_key]

    kind: CardKind = ("zombie" if side == "zombies" else "plant") if is_unit_hint else "trick"
    if is_unit_hint and "zombie" in lowered and "plant" not in lowered.split("-")[0]:
        kind = "zombie"
    target_type: TargetType = "zombie_lane" if kind == "zombie" else ("plant_lane" if kind == "plant" else "untargeted_trick")
    if "environment" in lowered:
        kind = "environment"
        target_type = "environment_lane"
    elif kind == "trick":
        if "middle lane" in lowered or "precision blast" in lowered:
            target_type = "middle_lane_blast"
        elif "gravestone" in lowered and "hide" not in lowered:
            target_type = "gravestone_target"
        elif "make a" in lowered and ("zombie" in lowered or "space cadet" in lowered or "octo" in lowered or "backup dancer" in lowered):
            target_type = "zombie_lane"
        elif "destroy all plants" in lowered or "all plants" in lowered or "all zombies" in lowered:
            target_type = "untargeted_trick"
        elif "destroy a plant" in lowered or "damage to a plant" in lowered or ("do " in lowered and "damage" in lowered):
            target_type = "enemy_unit_target"
        elif "a zombie" in lowered or "that zombie" in lowered:
            if "gets +" in lowered or "bonus attack" in lowered or "move a zombie" in lowered or "hide" in lowered:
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
        ("trick", ("move a zombie", "bonus attack"), "Carried Away"),
        ("trick", ("destroy a plant that has",), "Cut Down to Size"),
        ("trick", ("destroy a plant with 5",), "Cut Down to Size"),
        ("trick", ("destroy a plant with 4",), "Rocket Science"),
        ("trick", ("destroy a plant with 2",), "Rolling Stone"),
        ("trick", ("freeze a plant",), "Frosty Mustache"),
        ("zombie", ("when hurt", "swabbie"), "Imp-Throwing Imp"),
        ("trick", ("make a 2/3", "space cadet"), "Beam Me Up"),
        ("trick", ("all zombies get", "deadly"), "Super Stench"),
        ("trick", ("all zombies get +1/+1", "frenzy"), "Going Viral"),
        ("trick", ("transform all zombies",), "Bad Moon Rising"),
    )
    for expected_kind, keywords, card_name in ability_matches:
        if kind == expected_kind and all(kw in lowered for kw in keywords) and card_name.lower() in pool:
            return pool[card_name.lower()]

    non_digit_lines = [
        line.strip()
        for line in ocr_lines
        if line.strip() and not line.strip().lstrip("+-").isdigit() and len(line.strip()) >= 3
    ]
    fallback_name = non_digit_lines[0] if non_digit_lines else "Unknown Card"

    draw_count = 3 if "draw three" in lowered or "draw 3" in lowered else (
        2 if "draw two" in lowered or "draw 2" in lowered else (1 if "draw a card" in lowered else 0)
    )
    is_fusion = "fusion" in lowered
    fusion_buff_atk = 0
    fusion_buff_hp = 0
    fusion_match = re.search(r"gets\s*\+(\d+)\s*/\s*\+(\d+)", lowered)
    if is_fusion and fusion_match:
        fusion_buff_atk = int(fusion_match.group(1))
        fusion_buff_hp = int(fusion_match.group(2))
    overshoot_m = re.search(r"overshoot\s*(\d+)", lowered)
    overshoot_val = int(overshoot_m.group(1)) if overshoot_m else 0

    header_text = " ".join(ocr_lines[:4]).lower()
    known_tribes = (
        "imp", "pirate", "mustache", "science", "history", "pet", "sports",
        "dancing", "gargantuar", "monster", "pea", "bean", "leafy", "flower",
        "mushroom", "squash",
    )
    parsed_tribes = tuple(t for t in known_tribes if re.search(rf"\b{t}\b", header_text))
    is_conjures = "conjure" in lowered
    is_conjure_aura = is_conjures and ("cost 1 less" in lowered or "costs 1 less" in lowered)
    has_grave_syn = "gravestone" in lowered and "bounce a gravestone" not in lowered and "destroy a gravestone" not in lowered

    return CardSpec(
        name=fallback_name,
        cost=max(0, fallback_cost),
        kind=kind,
        attack=max(0, fallback_attack),
        health=max(0, fallback_health),
        amphibious="amphibious" in lowered and not is_fusion,
        team_up="team-up" in lowered or "team up" in lowered,
        double_strike="double strike" in lowered,
        bullseye="bullseye" in lowered,
        strikethrough="strikethrough" in lowered,
        deadly="deadly" in lowered,
        frenzy="frenzy" in lowered and not is_fusion,
        gravestone="gravestone" in lowered and "revealed" in lowered,
        overshoot=overshoot_val if not is_fusion else 0,
        freeze_on_play="freeze" in lowered,
        bounce_on_play="bounce" in lowered,
        bonus_attack="bonus attack" in lowered and not is_fusion,
        move_unit="move a zombie" in lowered,
        heights_bonus=2 if "heights" in lowered else 0,
        pea_tribe="pea" in lowered,
        bean_tribe="bean" in lowered,
        scaling_priority=2 if ("dino-roar" in lowered or "gains +" in lowered or "gets +" in lowered or is_conjure_aura) else 0,
        draw_cards=draw_count,
        team_buff="all zombies" in lowered or "all plants" in lowered,
        aoe_enemy="all plants" in lowered and ("damage" in lowered or "destroy" in lowered),
        target_type=target_type,
        tribes=parsed_tribes,
        fusion=is_fusion,
        fusion_grants_amphibious=is_fusion and "amphibious" in lowered,
        fusion_buff_attack=fusion_buff_atk,
        fusion_buff_health=fusion_buff_hp,
        fusion_bonus_attack=is_fusion and "bonus attack" in lowered,
        fusion_conjure=is_fusion and "conjure" in lowered,
        fusion_frenzy=is_fusion and "frenzy" in lowered,
        fusion_overshoot=overshoot_val if is_fusion else 0,
        fusion_destroy_enemy=is_fusion and "destroy" in lowered,
        conjures=is_conjures,
        conjure_discount_aura=is_conjure_aura,
        gravestone_synergy=has_grave_syn,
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

    def lookup(self, crop_bgr: np.ndarray, *, max_hamming: int = 7, side: Optional[str] = None) -> Optional[CardSpec]:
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
            if hsv_dist > 0.30:
                continue
            combined = dist + hsv_dist * 4.0
            if combined < best_score:
                spec_dict = entry.get("spec")
                if isinstance(spec_dict, dict):
                    try:
                        cached_name = str(spec_dict.get("name", "")).strip().lower()
                        if side == "zombies" and cached_name in KNOWN_ZOMBIE_CARDS:
                            cand_spec = KNOWN_ZOMBIE_CARDS[cached_name]
                        elif side == "plants" and cached_name in KNOWN_PLANT_CARDS:
                            cand_spec = KNOWN_PLANT_CARDS[cached_name]
                        elif side is None and cached_name in KNOWN_CARDS:
                            cand_spec = KNOWN_CARDS[cached_name]
                        else:
                            clean_spec = {k: v for k, v in spec_dict.items() if k in _CARD_SPEC_FIELD_NAMES}
                            if isinstance(clean_spec.get("tribes"), list):
                                clean_spec["tribes"] = tuple(str(t) for t in clean_spec["tribes"])
                            cand_spec = CardSpec(**clean_spec)  # type: ignore[arg-type]
                        if side == "zombies" and cand_spec.kind == "plant":
                            continue
                        if side == "plants" and cand_spec.kind == "zombie":
                            continue
                        best_spec = cand_spec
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
