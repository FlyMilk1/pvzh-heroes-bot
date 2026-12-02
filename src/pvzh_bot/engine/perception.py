"""Neural OCR (RapidOCR) and OpenCV board, hand, and screen-state perception."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from pvzh_bot.engine.cards import CardArtCache, CardSpec, parse_card_from_tooltip_ocr


logger = logging.getLogger(__name__)

LANE_CENTERS_X: tuple[int, ...] = (108, 305, 500, 695, 895)


class ScreenKind(str, Enum):
    """Classified UI screen state for PvZ Heroes."""

    HOME_MENU = "home_menu"
    RANKED_LOBBY = "ranked_lobby"
    DECK_SELECTOR = "deck_selector"
    MATCHMAKING_OR_LOADING = "matchmaking_or_loading"
    MULLIGAN = "mulligan"
    PLANT_PLAY_TURN = "plant_play"
    ZOMBIE_PLAY_TURN = "zombie_play"
    ZOMBIE_TRICKS_TURN = "zombie_tricks"
    OPPONENT_OR_COMBAT = "opponent_or_combat"
    SUPERPOWER_BLOCK_CHOICE = "superpower_block_choice"
    CHOICE_OR_TARGET_PROMPT = "choice_or_target_prompt"
    VICTORY_SCREEN = "victory_screen"
    DEFEAT_SCREEN = "defeat_screen"
    REWARD_OR_CONTINUE = "reward_or_continue"
    AD_OR_POPUP = "ad_or_popup"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OcrBox:
    """Single OCR detection with normalized 0-1000 bounding box center."""

    text: str
    score: float
    nx: int
    ny: int
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class UnitObservation:
    """Detected unit (Plant or Zombie) in a lane slot."""

    attack: int = 0
    health: int = 0
    frozen: bool = False
    is_gravestone: bool = False
    is_wall: bool = False


@dataclass
class LaneObservation:
    """Parsed contents of one of the 5 lanes (0=Heights, 1-3=Ground, 4=Water)."""

    lane_index: int
    zombie: Optional[UnitObservation] = None
    plants: list[UnitObservation] = field(default_factory=list)
    has_zombie_env: bool = False
    has_plant_env: bool = False


@dataclass
class HandCardObservation:
    """Detected card in the Plant player's hand."""

    index: int
    center_x: int
    center_y: int
    badge_x: int
    badge_y: int
    cost: int
    is_playable: bool
    is_unit_card: bool
    attack: int = 0
    health: int = 0
    spec: Optional[CardSpec] = None
    art_crop_bgr: Optional[np.ndarray] = None


@dataclass
class MulliganSlot:
    """One of the 4 cards shown during opening Mulligan."""

    slot_index: int
    card_x: int
    card_y: int
    redraw_x: int
    redraw_y: int
    cost: int
    attack: int
    health: int
    is_unit: bool
    has_redraw_button: bool


@dataclass
class GameObservation:
    """Complete structured snapshot extracted from a single game frame."""

    screen: ScreenKind
    width: int
    height: int
    ocr_boxes: list[OcrBox] = field(default_factory=list)
    active_side: str = "plants"
    player_sun: Optional[int] = None
    player_hp: Optional[int] = None
    opponent_hp: Optional[int] = None
    opponent_brains: Optional[int] = None
    opponent_block_segments: int = 0
    opponent_blocks_remaining: int = 3
    lanes: list[LaneObservation] = field(default_factory=list)
    hand: list[HandCardObservation] = field(default_factory=list)
    mulligan_cards: list[MulliganSlot] = field(default_factory=list)
    is_ranked_tab_active: bool = False
    is_plants_selected: bool = False
    selected_deck_text: str = ""
    deck_candidates: list[tuple[str, int, int]] = field(default_factory=list)
    prompt_text: str = ""
    action_buttons: dict[str, tuple[int, int]] = field(default_factory=dict)


def _norm_box(img_w: int, img_h: int, nx1: int, ny1: int, nx2: int, ny2: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(img_w - 1, int(round((nx1 / 1000.0) * max(1, img_w - 1)))))
    y1 = max(0, min(img_h - 1, int(round((ny1 / 1000.0) * max(1, img_h - 1)))))
    x2 = max(x1 + 1, min(img_w, int(round((nx2 / 1000.0) * max(1, img_w)))))
    y2 = max(y1 + 1, min(img_h, int(round((ny2 / 1000.0) * max(1, img_h)))))
    return x1, y1, x2, y2


def _crop_norm(bgr: np.ndarray, nx1: int, ny1: int, nx2: int, ny2: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = _norm_box(w, h, nx1, ny1, nx2, ny2)
    return bgr[y1:y2, x1:x2]


def _hsv_fraction(crop_bgr: np.ndarray, lower: tuple[int, int, int], upper: tuple[int, int, int]) -> float:
    if crop_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    return float(np.count_nonzero(mask)) / float(mask.size)


def _mean_v(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2]))


def _is_green_button_region(bgr: np.ndarray, nx1: int, ny1: int, nx2: int, ny2: int, min_ratio: float = 0.36) -> bool:
    crop = _crop_norm(bgr, nx1, ny1, nx2, ny2)
    return _hsv_fraction(crop, (38, 110, 100), (85, 255, 255)) >= min_ratio


def _is_yellow_button_region(bgr: np.ndarray, nx1: int, ny1: int, nx2: int, ny2: int, min_ratio: float = 0.35) -> bool:
    crop = _crop_norm(bgr, nx1, ny1, nx2, ny2)
    return _hsv_fraction(crop, (16, 120, 130), (38, 255, 255)) >= min_ratio


def _has_red_heart(bgr: np.ndarray, nx1: int, ny1: int, nx2: int, ny2: int) -> bool:
    crop = _crop_norm(bgr, nx1, ny1, nx2, ny2)
    r1 = _hsv_fraction(crop, (0, 165, 140), (7, 255, 255))
    r2 = _hsv_fraction(crop, (170, 165, 140), (180, 255, 255))
    return (r1 + r2) >= 0.045


def _parse_int_from_text(text: str) -> Optional[int]:
    cleaned = (
        text.strip()
        .replace("O", "0")
        .replace("o", "0")
        .replace("I", "1")
        .replace("l", "1")
        .replace("S", "5")
    )
    m = re.search(r"\d+", cleaned)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def _prep_digit_crop(crop_bgr: np.ndarray, *, dark_digits: bool) -> np.ndarray:
    """Upscale 3x and isolate adaptive high-contrast digit glyphs for batched text_rec."""
    if crop_bgr.size == 0:
        return np.full((64, 128, 3), 255, dtype=np.uint8)
    up = cv2.resize(crop_bgr, (max(1, crop_bgr.shape[1] * 3), max(1, crop_bgr.shape[0] * 3)), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    vmax = max(100.0, float(np.percentile(hsv[:, :, 2], 92)))
    if dark_digits:
        mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, int(vmax * 0.44)]))
    else:
        mask = cv2.inRange(hsv, np.array([0, 0, int(vmax * 0.75)]), np.array([180, 95, 255]))
    bw = cv2.cvtColor(cv2.bitwise_not(mask), cv2.COLOR_GRAY2BGR)
    return cv2.copyMakeBorder(bw, 20, 20, 50, 50, cv2.BORDER_CONSTANT, value=(255, 255, 255))


class PerceptionEngine:
    """Extracts screen state, HUD numbers, 5-lane board, and hand cards from screenshots."""

    def __init__(
        self,
        *,
        art_cache: Optional[CardArtCache] = None,
        ocr_engine: Optional[Any] = None,
        enable_ocr: bool = True,
    ) -> None:
        self.art_cache = art_cache or CardArtCache()
        self._ocr = ocr_engine
        self._enable_ocr = enable_ocr

    def _get_ocr(self) -> Optional[Any]:
        if not self._enable_ocr:
            return None
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        return self._ocr

    def _run_ocr(self, bgr: np.ndarray, *, y_offset_px: int = 0, full_h: Optional[int] = None) -> list[OcrBox]:
        ocr = self._get_ocr()
        if ocr is None or bgr.size == 0:
            return []
        try:
            res, _ = ocr(bgr)
        except Exception as exc:
            logger.debug("RapidOCR failed on frame: %s", exc)
            return []
        if not res:
            return []

        h, w = bgr.shape[:2]
        norm_h = full_h if full_h is not None else h
        boxes: list[OcrBox] = []
        for item in res:
            if not item or len(item) < 3:
                continue
            poly, text, score = item[0], str(item[1]), float(item[2])
            xs = [pt[0] for pt in poly]
            ys = [pt[1] + y_offset_px for pt in poly]
            x1 = int(round((min(xs) / max(1, w - 1)) * 1000))
            x2 = int(round((max(xs) / max(1, w - 1)) * 1000))
            y1 = int(round((min(ys) / max(1, norm_h - 1)) * 1000))
            y2 = int(round((max(ys) / max(1, norm_h - 1)) * 1000))
            boxes.append(
                OcrBox(
                    text=text.strip(),
                    score=score,
                    nx=(x1 + x2) // 2,
                    ny=(y1 + y2) // 2,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return boxes

    def _read_roi_int(self, bgr: np.ndarray, nx1: int, ny1: int, nx2: int, ny2: int, *, dark_digits: bool = False) -> Optional[int]:
        crop = _crop_norm(bgr, nx1, ny1, nx2, ny2)
        if crop.size == 0:
            return None
        ocr = self._get_ocr()
        if ocr is None:
            return None
        padded = _prep_digit_crop(crop, dark_digits=dark_digits)
        try:
            res, _ = ocr(padded)
        except Exception:
            res = None
        if res:
            for item in res:
                val = _parse_int_from_text(str(item[1]))
                if val is not None:
                    return val
        return None

    def _read_digits_batch(self, crops_with_mode: list[tuple[np.ndarray, bool]]) -> list[Optional[int]]:
        """Read multiple digit ROIs in a single batched RapidOCR `text_rec` call (~0.35s)."""
        if not crops_with_mode:
            return []
        ocr = self._get_ocr()
        if ocr is None:
            return [None] * len(crops_with_mode)

        prepared = [_prep_digit_crop(c, dark_digits=d) for c, d in crops_with_mode]
        if hasattr(ocr, "text_rec"):
            try:
                res, _ = ocr.text_rec(prepared)
                parsed: list[Optional[int]] = []
                for item in res:
                    txt = str(item[0]) if item else ""
                    parsed.append(_parse_int_from_text(txt))
                if len(parsed) == len(crops_with_mode):
                    # Fallback on raw upscaled crops for colored/buffed/anti-hero digits that HSV mask dropped
                    missing = [i for i, v in enumerate(parsed) if v is None and not crops_with_mode[i][1] and crops_with_mode[i][0].size > 0]
                    if missing:
                        raw_pads = []
                        for i in missing:
                            c = crops_with_mode[i][0]
                            up = cv2.resize(c, (max(1, c.shape[1] * 3), max(1, c.shape[0] * 3)), interpolation=cv2.INTER_CUBIC)
                            raw_pads.append(cv2.copyMakeBorder(up, 16, 16, 32, 32, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
                        fb_res, _ = ocr.text_rec(raw_pads)
                        for idx, item in zip(missing, fb_res):
                            txt = str(item[0]) if item else ""
                            parsed[idx] = _parse_int_from_text(txt)
                    return parsed
            except Exception as exc:
                logger.debug("Batched text_rec failed, falling back: %s", exc)

        results: list[Optional[int]] = []
        for padded in prepared:
            val: Optional[int] = None
            try:
                res, _ = ocr(padded)
                if res:
                    val = _parse_int_from_text(str(res[0][1]))
            except Exception:
                pass
            results.append(val)
        return results

    def _detect_board_hud(self, bgr: np.ndarray) -> bool:
        player_heart = _has_red_heart(bgr, 215, 710, 305, 775)
        opp_heart = _has_red_heart(bgr, 705, 58, 798, 128)
        return player_heart or opp_heart

    def _is_zombie_side(self, bgr: np.ndarray) -> bool:
        """Return True when the bottom-left player resource icon is a pink Brain (Zombies)."""
        res_crop = _crop_norm(bgr, 38, 708, 140, 782)
        pink_ratio = _hsv_fraction(res_crop, (140, 80, 115), (176, 255, 255))
        yellow_ratio = _hsv_fraction(res_crop, (16, 110, 130), (38, 255, 255))
        return pink_ratio >= 0.14 and pink_ratio > yellow_ratio

    def _is_plant_play_wheel_active(self, bgr: np.ndarray) -> bool:
        center_crop = _crop_norm(bgr, 812, 722, 892, 795)
        center_yellow = _hsv_fraction(center_crop, (16, 90, 140), (42, 255, 255))
        wedge_crop = _crop_norm(bgr, 792, 682, 842, 718)
        wedge_green = _hsv_fraction(wedge_crop, (36, 100, 110), (88, 255, 255))
        return center_yellow >= 0.25 or (_mean_v(center_crop) >= 145 and wedge_green >= 0.25)

    def _detect_zombie_active_phase(self, bgr: np.ndarray) -> Optional[ScreenKind]:
        """Detect whether it is Zombie Play Phase or Zombie Tricks Phase when playing Zombies."""
        center_crop = _crop_norm(bgr, 812, 722, 892, 795)
        if _mean_v(center_crop) < 130.0:
            return None
        # Wedge 1 (left, 735..785, 695..735): Purple Skull = Zombie Play Phase
        skull_wedge = _crop_norm(bgr, 735, 695, 785, 735)
        skull_purple = _hsv_fraction(skull_wedge, (125, 80, 110), (175, 255, 255))
        # Wedge 3 (right-mid, 855..905, 682..718): Question Mark = Zombie Tricks Phase
        tricks_wedge = _crop_norm(bgr, 855, 682, 905, 718)
        tricks_lit = _hsv_fraction(tricks_wedge, (90, 80, 120), (165, 255, 255))
        if tricks_lit >= 0.20 and tricks_lit >= skull_purple:
            return ScreenKind.ZOMBIE_TRICKS_TURN
        if skull_purple >= 0.20:
            return ScreenKind.ZOMBIE_PLAY_TURN
        return None

    def _has_plants_play_banner(self, bgr: np.ndarray) -> bool:
        banner = _crop_norm(bgr, 560, 545, 920, 680)
        return _hsv_fraction(banner, (38, 120, 120), (86, 255, 255)) >= 0.14

    def _extract_buttons(self, boxes: list[OcrBox]) -> dict[str, tuple[int, int]]:
        buttons: dict[str, tuple[int, int]] = {}
        for b in boxes:
            t = b.text.lower()
            if not t:
                continue
            for key in (
                "play",
                "battle",
                "let's rock",
                "lets rock",
                "continue",
                "tap to continue",
                "next",
                "claim",
                "collect",
                "ok",
                "done",
                "retry",
                "reconnect",
                "keep",
                "close",
                "no thanks",
                "skip",
                "ranked",
            ):
                if key in t:
                    buttons.setdefault(key, (b.nx, b.ny))
        return buttons

    def _classify_board_screen(self, bgr: np.ndarray) -> tuple[ScreenKind, list[OcrBox], dict[str, tuple[int, int]], str]:
        """Fast classification when in-game board HUD is present (avoids full-frame OCR)."""
        if self._is_zombie_side(bgr):
            z_phase = self._detect_zombie_active_phase(bgr)
            if z_phase is not None:
                return z_phase, [], {"end_turn": (852, 758)}, ""
        elif self._is_plant_play_wheel_active(bgr):
            return ScreenKind.PLANT_PLAY_TURN, [], {"end_turn": (852, 758)}, ""

        # Check compact lower choice strip (y: 760..920) & upper prompt strip (y: 110..240) only if bright UI exists
        h = bgr.shape[0]
        lower_green = _is_green_button_region(bgr, 120, 760, 880, 920, min_ratio=0.14)
        lower_blue = _hsv_fraction(_crop_norm(bgr, 120, 760, 880, 920), (95, 110, 110), (130, 255, 255)) >= 0.14
        lower_yellow = _is_yellow_button_region(bgr, 320, 845, 680, 925, min_ratio=0.04)
        upper_bright = _mean_v(_crop_norm(bgr, 180, 130, 820, 225)) >= 110.0

        boxes: list[OcrBox] = []
        if lower_green or lower_blue or lower_yellow:
            y_off = int(round(0.75 * h))
            boxes.extend(self._run_ocr(_crop_norm(bgr, 0, 750, 1000, 940), y_offset_px=y_off, full_h=h))
        if upper_bright:
            y_off_u = int(round(0.11 * h))
            boxes.extend(self._run_ocr(_crop_norm(bgr, 100, 110, 900, 250), y_offset_px=y_off_u, full_h=h))

        buttons = self._extract_buttons(boxes)
        joined = " | ".join(b.text.lower() for b in boxes if b.text)

        if "keep" in buttons and buttons["keep"][1] >= 700:
            y_off_mid = int(round(0.26 * h))
            mid_boxes = self._run_ocr(_crop_norm(bgr, 150, 260, 850, 580), y_offset_px=y_off_mid, full_h=h)
            boxes.extend(mid_boxes)
            prompt_text = " ".join(b.text for b in sorted(mid_boxes, key=lambda x: (x.ny, x.nx)) if b.text)
            return ScreenKind.SUPERPOWER_BLOCK_CHOICE, boxes, buttons, prompt_text
        for b in boxes:
            tl = b.text.lower()
            if b.ny < 680 and any(w in tl for w in ("choose ", "select ", "tap a ", "pick a ")):
                return ScreenKind.CHOICE_OR_TARGET_PROMPT, boxes, buttons, b.text
        if any(k in joined for k in ("victory", "you win")):
            return ScreenKind.VICTORY_SCREEN, boxes, buttons, ""
        if any(k in joined for k in ("defeat", "you lose")):
            return ScreenKind.DEFEAT_SCREEN, boxes, buttons, ""

        return ScreenKind.OPPONENT_OR_COMBAT, boxes, buttons, ""

    def _classify_non_board_screen(
        self,
        bgr: np.ndarray,
        boxes: list[OcrBox],
    ) -> tuple[ScreenKind, dict[str, tuple[int, int]], str]:
        lower_texts = [(b.text.lower(), b) for b in boxes if b.text]
        joined = " | ".join(t for t, _ in lower_texts)
        buttons = self._extract_buttons(boxes)

        if "choose a deck" in joined or "create custom deck" in joined:
            return ScreenKind.DECK_SELECTOR, buttons, ""

        if any(k in joined for k in ("victory", "you win", "earned ")) and "star" in joined:
            return ScreenKind.VICTORY_SCREEN, buttons, ""

        if any(k in joined for k in ("open store", "google play", "app store")) and "ranked match" not in joined:
            return ScreenKind.AD_OR_POPUP, buttons, ""

        if (
            "ranked match" in joined
            or "tap to change deck" in joined
            or ("play" in buttons and any(k in joined for k in ("casual", "ranked", "league")))
            or _is_green_button_region(bgr, 260, 892, 740, 965, min_ratio=0.40)
        ):
            buttons.setdefault("play", (500, 930))
            return ScreenKind.RANKED_LOBBY, buttons, ""

        if (
            any(k in joined for k in ("plant missions", "zombie missions", "weekly event"))
            or ("battle" in buttons and buttons["battle"][1] > 650)
            or _is_yellow_button_region(bgr, 120, 695, 880, 845, min_ratio=0.38)
        ):
            buttons.setdefault("battle", (500, 760))
            return ScreenKind.HOME_MENU, buttons, ""

        if (
            "redraw" in joined
            or "starting cards" in joined
            or "let's rock" in joined
            or "lets rock" in joined
            or (
                _is_green_button_region(bgr, 315, 742, 685, 840, min_ratio=0.40)
                and _is_green_button_region(bgr, 225, 395, 295, 450, min_ratio=0.25)
            )
        ):
            buttons.setdefault("let's rock", (500, 790))
            return ScreenKind.MULLIGAN, buttons, ""

        center_v = _mean_v(_crop_norm(bgr, 100, 100, 900, 820))
        if (
            any(k in joined for k in ("searching", "finding", "loading", "waiting for opponent", "connecting"))
            or center_v < 28.0
        ):
            return ScreenKind.MATCHMAKING_OR_LOADING, buttons, ""

        if any(k in joined for k in ("victory", "you win")):
            return ScreenKind.VICTORY_SCREEN, buttons, ""
        if any(k in joined for k in ("defeat", "you lose")):
            return ScreenKind.DEFEAT_SCREEN, buttons, ""
        if any(k in joined for k in ("tap to continue", "continue", "collect", "claim", "rank up", "reconnect", "retry")):
            return ScreenKind.REWARD_OR_CONTINUE, buttons, ""
        if any(k in joined for k in ("no thanks", "close", "skip", "special offer", "watch ad", "free gems")):
            return ScreenKind.AD_OR_POPUP, buttons, ""

        return ScreenKind.UNKNOWN, buttons, ""

    def _detect_unit_slot_rois(
        self,
        bgr: np.ndarray,
        nx_center: int,
        ny1: int,
        ny2: int,
    ) -> Optional[dict[str, Any]]:
        """Detect presence & stat badge ROIs for a unit slot without running OCR yet."""
        nx1 = max(0, nx_center - 92)
        nx2 = min(1000, nx_center + 92)
        slot = _crop_norm(bgr, nx1, ny1, nx2, ny2)
        if slot.size == 0:
            return None

        hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, np.array([38, 120, 115]), np.array([86, 255, 255]))
        red_mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 165, 140]), np.array([7, 255, 255])),
            cv2.inRange(hsv, np.array([170, 165, 140]), np.array([180, 255, 255])),
        )

        h_s, w_s = slot.shape[:2]
        badge_region_y = int(h_s * 0.42)
        red_ratio = float(np.count_nonzero(red_mask[badge_region_y:, :])) / max(1, red_mask[badge_region_y:, :].size)
        green_ratio = float(np.count_nonzero(green_mask[badge_region_y:, :])) / max(1, green_mask[badge_region_y:, :].size)

        if red_ratio < 0.025:
            if ny1 < 350:
                gray_stone = cv2.inRange(hsv, np.array([90, 10, 75]), np.array([130, 80, 175]))
                if float(np.count_nonzero(gray_stone)) / float(gray_stone.size) > 0.24:
                    return {"is_gravestone": True}
            return None

        ys_r, xs_r = np.where(red_mask[badge_region_y:, :] > 0)
        hy_norm = ny1 + int(((badge_region_y + float(np.mean(ys_r))) / max(1, h_s)) * (ny2 - ny1))
        hx_norm = nx1 + int((float(np.mean(xs_r)) / max(1, w_s)) * (nx2 - nx1))

        is_wall = green_ratio < 0.012
        ax_norm = hx_norm - 48
        ay_norm = hy_norm
        if not is_wall:
            ys_g, xs_g = np.where(green_mask[badge_region_y:, :] > 0)
            cand_ay = ny1 + int(((badge_region_y + float(np.mean(ys_g))) / max(1, h_s)) * (ny2 - ny1))
            cand_ax = nx1 + int((float(np.mean(xs_g)) / max(1, w_s)) * (nx2 - nx1))
            # Only trust green centroid if it is aligned with the heart row (not a green plant head above)
            if abs(cand_ay - hy_norm) <= 15 and 22 <= (hx_norm - cand_ax) <= 75:
                ax_norm, ay_norm = cand_ax, cand_ay

        ice_ratio = _hsv_fraction(slot[:badge_region_y, :], (88, 95, 165), (112, 255, 255))
        return {
            "is_gravestone": False,
            "is_wall": is_wall,
            "frozen": ice_ratio >= 0.16,
            "health_roi": (hx_norm - 24, hy_norm - 18, hx_norm + 24, hy_norm + 18),
            "attack_roi": (ax_norm - 24, ay_norm - 18, ax_norm + 24, ay_norm + 18),
        }

    def _scan_hand_candidates(self, bgr: np.ndarray, *, is_zombie_side: bool = False) -> list[dict[str, Any]]:
        """Detect Sunburst (Plants) or Brain (Zombies) cost badges strictly by area, aspect, and row."""
        hand_crop = _crop_norm(bgr, 80, 795, 940, 995)
        if hand_crop.size == 0:
            return []

        h_full, w_full = bgr.shape[:2]
        x_off, y_off, _, _ = _norm_box(w_full, h_full, 80, 795, 940, 995)
        hsv = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2HSV)

        if is_zombie_side:
            badge_mask = cv2.inRange(hsv, np.array([140, 80, 100]), np.array([176, 255, 255]))
        else:
            badge_mask = cv2.inRange(hsv, np.array([15, 110, 105]), np.array([38, 255, 255]))
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(badge_mask)

        scale = (w_full * h_full) / (720.0 * 1280.0)
        w_scale = w_full / 720.0
        min_area = max(140, int(580 * scale))
        max_area = max(500, int(1250 * scale))
        min_dim = max(12, int(31 * w_scale))
        max_dim = max(30, int(48 * w_scale))

        raw_badges: list[tuple[int, int, float]] = []
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            if not (min_area <= area <= max_area):
                continue
            if not (min_dim <= bw <= max_dim and min_dim <= bh <= max_dim):
                continue
            aspect = bw / float(max(1, bh))
            if not (0.78 <= aspect <= 1.28):
                continue

            cx_px = int(round(centroids[label_id][0])) + x_off
            cy_px = int(round(centroids[label_id][1])) + y_off
            bx = int(round((cx_px / max(1, w_full - 1)) * 1000))
            by = int(round((cy_px / max(1, h_full - 1)) * 1000))
            if not (812 <= by <= 942):
                continue

            lx, ly = int(stats[label_id, cv2.CC_STAT_LEFT]), int(stats[label_id, cv2.CC_STAT_TOP])
            badge_mean_v = float(np.mean(hsv[ly : ly + bh, lx : lx + bw, 2]))
            raw_badges.append((bx, by, badge_mean_v))

        deduped: list[tuple[int, int, float]] = []
        for bx, by, br in sorted(raw_badges, key=lambda c: (c[1] // 45, c[0])):
            if any(abs(bx - ex) < 55 and abs(by - ey) < 35 for ex, ey, _ in deduped):
                continue
            deduped.append((bx, by, br))

        cards: list[dict[str, Any]] = []
        for idx, (bx, by, badge_mean_v) in enumerate(deduped):
            card_cx = max(70, min(930, bx - 82))
            card_cy = max(820, min(950, by + 28))

            stat_crop = _crop_norm(bgr, max(0, bx - 120), by + 25, min(1000, bx + 15), min(999, by + 76))
            has_red = _has_red_heart(bgr, max(0, bx - 80), by + 25, min(1000, bx + 15), min(999, by + 76))
            has_green = _hsv_fraction(stat_crop, (38, 100, 90), (86, 255, 255)) >= 0.03
            is_unit = has_red

            art_crop = _crop_norm(bgr, max(0, bx - 175), by + 2, max(1, bx - 20), min(995, by + 62))
            spec = self.art_cache.lookup(art_crop)

            cards.append(
                {
                    "index": idx,
                    "center_x": card_cx,
                    "center_y": card_cy,
                    "badge_x": bx,
                    "badge_y": by,
                    "is_playable": badge_mean_v >= 132.0,
                    "is_unit": is_unit,
                    "has_green": has_green,
                    "spec": spec,
                    "art_crop_bgr": art_crop,
                    "cost_roi": (bx - 14, by - 13, bx + 14, by + 13),
                    "health_roi": (bx - 40, by + 32, bx + 6, min(999, by + 72)) if is_unit else None,
                    "attack_roi": (bx - 92, by + 32, bx - 40, min(999, by + 72)) if (is_unit and has_green) else None,
                }
            )
        return cards

    def _populate_board_and_hand(self, bgr: np.ndarray, obs: GameObservation, *, scan_hand: bool) -> None:
        """Collect all HUD, Lane, and Hand digit ROIs and evaluate them in ONE batched OCR call."""
        batch: list[tuple[np.ndarray, bool]] = []

        def _queue(nx1: int, ny1: int, nx2: int, ny2: int, dark: bool) -> int:
            idx = len(batch)
            batch.append((_crop_norm(bgr, nx1, ny1, nx2, ny2), dark))
            return idx

        sun_i = _queue(62, 720, 118, 768, True)
        php_i = _queue(228, 720, 290, 766, False)
        ohp_i = _queue(720, 70, 785, 115, False)
        obr_i = _queue(882, 74, 948, 122, True)

        lane_specs: list[dict[str, Any]] = []
        for idx, cx in enumerate(LANE_CENTERS_X):
            z_det = self._detect_unit_slot_rois(bgr, cx, 185, 345)
            f_det = self._detect_unit_slot_rois(bgr, cx, 380, 505)
            b_det = self._detect_unit_slot_rois(bgr, cx, 495, 672)

            for det in (z_det, f_det, b_det):
                if det is not None and not det.get("is_gravestone"):
                    hr = det["health_roi"]
                    det["health_idx"] = _queue(*hr, False)
                    ar = det["attack_roi"]
                    det["attack_idx"] = _queue(*ar, False) if ar is not None else None
            lane_specs.append({"idx": idx, "z": z_det, "f": f_det, "b": b_det})

        hand_specs: list[dict[str, Any]] = []
        if scan_hand:
            hand_specs = self._scan_hand_candidates(bgr, is_zombie_side=(obs.active_side == "zombies"))
            for h_item in hand_specs:
                h_item["cost_idx"] = _queue(*h_item["cost_roi"], True)
                h_item["health_idx"] = _queue(*h_item["health_roi"], False) if h_item["health_roi"] else None
                h_item["attack_idx"] = _queue(*h_item["attack_roi"], False) if h_item["attack_roi"] else None

        vals = self._read_digits_batch(batch)

        obs.player_sun = vals[sun_i]
        obs.player_hp = vals[php_i]
        obs.opponent_hp = vals[ohp_i]
        obs.opponent_brains = vals[obr_i]

        def _build_unit(det: Optional[dict[str, Any]]) -> Optional[UnitObservation]:
            if det is None:
                return None
            if det.get("is_gravestone"):
                return UnitObservation(attack=2, health=3, is_gravestone=True)
            health = vals[det["health_idx"]] or 1
            ocr_atk = vals[det["attack_idx"]] if det["attack_idx"] is not None else None
            is_wall = bool(det["is_wall"]) and ocr_atk is None
            atk = 0 if is_wall else (ocr_atk if ocr_atk is not None else 1)
            return UnitObservation(
                attack=atk,
                health=health,
                frozen=bool(det["frozen"]),
                is_gravestone=False,
                is_wall=is_wall,
            )

        lanes: list[LaneObservation] = []
        for ls in lane_specs:
            zombie = _build_unit(ls["z"])
            plants: list[UnitObservation] = []
            front = _build_unit(ls["f"])
            back = _build_unit(ls["b"])
            if front is not None:
                plants.append(front)
            if back is not None:
                if front is None or abs(front.health - back.health) > 0 or back.attack != front.attack:
                    plants.append(back)
            lanes.append(LaneObservation(lane_index=ls["idx"], zombie=zombie, plants=plants))
        obs.lanes = lanes

        hand: list[HandCardObservation] = []
        for h_item in hand_specs:
            cost = vals[h_item["cost_idx"]]
            if cost is None:
                cost = 1
            playable = bool(h_item["is_playable"])
            if obs.player_sun is not None and cost > obs.player_sun:
                playable = False
            atk = (
                (vals[h_item["attack_idx"]] or 1)
                if h_item["attack_idx"] is not None
                else (1 if h_item["is_unit"] and h_item["has_green"] else 0)
            )
            hp = (vals[h_item["health_idx"]] or 1) if h_item["health_idx"] is not None else 0
            hand.append(
                HandCardObservation(
                    index=h_item["index"],
                    center_x=h_item["center_x"],
                    center_y=h_item["center_y"],
                    badge_x=h_item["badge_x"],
                    badge_y=h_item["badge_y"],
                    cost=cost,
                    is_playable=playable,
                    is_unit_card=h_item["is_unit"],
                    attack=atk,
                    health=hp,
                    spec=h_item["spec"],
                    art_crop_bgr=h_item["art_crop_bgr"],
                )
            )
        obs.hand = hand

    def _scan_mulligan(self, bgr: np.ndarray) -> list[MulliganSlot]:
        slots_meta = (
            (0, 260, 320, 260, 422, 398, 282),
            (1, 725, 320, 725, 422, 855, 282),
            (2, 260, 530, 260, 632, 398, 492),
            (3, 725, 530, 725, 632, 855, 492),
        )
        batch: list[tuple[np.ndarray, bool]] = []
        meta_info: list[dict[str, Any]] = []

        for idx, cx, cy, rx, ry, bx, by in slots_meta:
            cost_i = len(batch)
            batch.append((_crop_norm(bgr, bx - 22, by - 20, bx + 22, by + 20), True))
            has_redraw = _is_green_button_region(bgr, rx - 35, ry - 25, rx + 35, ry + 25, min_ratio=0.22)
            has_red = _has_red_heart(bgr, cx - 20, cy + 15, cx + 110, cy + 75)
            hp_i = None
            atk_i = None
            if has_red:
                hp_i = len(batch)
                batch.append((_crop_norm(bgr, cx + 45, cy + 20, cx + 105, cy + 70), False))
                atk_i = len(batch)
                batch.append((_crop_norm(bgr, cx - 10, cy + 20, cx + 50, cy + 70), False))
            meta_info.append(
                {
                    "idx": idx,
                    "cx": cx,
                    "cy": cy,
                    "rx": rx,
                    "ry": ry,
                    "cost_i": cost_i,
                    "hp_i": hp_i,
                    "atk_i": atk_i,
                    "has_red": has_red,
                    "has_redraw": has_redraw,
                }
            )

        vals = self._read_digits_batch(batch)
        results: list[MulliganSlot] = []
        for m in meta_info:
            cost = vals[m["cost_i"]]
            if cost is None:
                cost = 2
            hp = (vals[m["hp_i"]] or 1) if m["hp_i"] is not None else 0
            atk = (vals[m["atk_i"]] or 1) if m["atk_i"] is not None else 0
            results.append(
                MulliganSlot(
                    slot_index=m["idx"],
                    card_x=m["cx"],
                    card_y=m["cy"],
                    redraw_x=m["rx"],
                    redraw_y=m["ry"],
                    cost=cost,
                    attack=atk,
                    health=hp,
                    is_unit=m["has_red"],
                    has_redraw_button=m["has_redraw"],
                )
            )
        return results

    def read_tooltip_card(
        self,
        image: Image.Image,
        *,
        fallback_cost: int = 1,
        fallback_attack: int = 0,
        fallback_health: int = 0,
        is_unit_hint: bool = True,
    ) -> CardSpec:
        """Read an open card inspection popup via RapidOCR and convert to CardSpec."""
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        boxes = self._run_ocr(bgr)
        lines = [b.text for b in sorted(boxes, key=lambda x: (x.ny, x.nx)) if 220 <= b.ny <= 680]
        return parse_card_from_tooltip_ocr(
            lines,
            fallback_cost=fallback_cost,
            fallback_attack=fallback_attack,
            fallback_health=fallback_health,
            is_unit_hint=is_unit_hint,
        )

    def _find_corner_close_icon(self, bgr: np.ndarray) -> Optional[tuple[int, int]]:
        """Detect an icon-only X / close button in the 4 screen corners (for ads/popups)."""
        corners = (
            (920, 20, 995, 110),  # Top-right (most common ad X)
            (5, 20, 80, 110),     # Top-left
        )
        for nx1, ny1, nx2, ny2 in corners:
            crop = _crop_norm(bgr, nx1, ny1, nx2, ny2)
            if crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 80, 200)
            edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
            bright_ratio = float(np.count_nonzero(gray >= 215)) / float(gray.size)
            if 0.03 <= edge_ratio <= 0.35 and 0.02 <= bright_ratio <= 0.45:
                return ((nx1 + nx2) // 2, (ny1 + ny2) // 2)
        return None

    def observe(self, image: Image.Image) -> GameObservation:
        """Analyze a screenshot into a complete structured GameObservation."""
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        # PvZ Heroes gameplay and menus are always portrait; landscape means an ad/external overlay.
        if w > h:
            buttons: dict[str, tuple[int, int]] = {}
            close_pos = self._find_corner_close_icon(bgr)
            if close_pos is not None:
                buttons["ad_close"] = close_pos
            return GameObservation(
                screen=ScreenKind.AD_OR_POPUP,
                width=w,
                height=h,
                action_buttons=buttons,
            )

        # Fast-path in-game board states without running full-frame RapidOCR detector
        if self._detect_board_hud(bgr):
            screen, boxes, buttons, prompt_text = self._classify_board_screen(bgr)
            active_side = "zombies" if self._is_zombie_side(bgr) else "plants"
            obs = GameObservation(
                screen=screen,
                width=w,
                height=h,
                ocr_boxes=boxes,
                active_side=active_side,
                prompt_text=prompt_text,
                action_buttons=buttons,
            )
            if screen in (
                ScreenKind.PLANT_PLAY_TURN,
                ScreenKind.ZOMBIE_PLAY_TURN,
                ScreenKind.ZOMBIE_TRICKS_TURN,
                ScreenKind.SUPERPOWER_BLOCK_CHOICE,
                ScreenKind.CHOICE_OR_TARGET_PROMPT,
                ScreenKind.OPPONENT_OR_COMBAT,
            ):
                self._populate_board_and_hand(
                    bgr,
                    obs,
                    scan_hand=(
                        screen
                        in (
                            ScreenKind.PLANT_PLAY_TURN,
                            ScreenKind.ZOMBIE_PLAY_TURN,
                            ScreenKind.ZOMBIE_TRICKS_TURN,
                        )
                    ),
                )
            return obs

        # Fast-path pure dark loading screens without running OCR
        if _mean_v(_crop_norm(bgr, 100, 100, 900, 820)) < 28.0:
            return GameObservation(
                screen=ScreenKind.MATCHMAKING_OR_LOADING,
                width=w,
                height=h,
            )

        boxes = self._run_ocr(bgr)
        screen, buttons, prompt_text = self._classify_non_board_screen(bgr, boxes)

        obs = GameObservation(
            screen=screen,
            width=w,
            height=h,
            ocr_boxes=boxes,
            prompt_text=prompt_text,
            action_buttons=buttons,
        )

        if screen == ScreenKind.RANKED_LOBBY:
            ranked_white = _hsv_fraction(_crop_norm(bgr, 525, 118, 885, 178), (0, 0, 210), (180, 45, 255))
            casual_white = _hsv_fraction(_crop_norm(bgr, 145, 118, 468, 178), (0, 0, 210), (180, 45, 255))
            obs.is_ranked_tab_active = ranked_white >= casual_white
            plants_glow = _mean_v(_crop_norm(bgr, 345, 515, 485, 608))
            zombies_glow = _mean_v(_crop_norm(bgr, 515, 515, 655, 608))
            obs.is_plants_selected = plants_glow >= zombies_glow
            deck_lines = [b.text for b in boxes if 330 <= b.nx <= 670 and 720 <= b.ny <= 830]
            obs.selected_deck_text = " ".join(deck_lines).strip()

        elif screen == ScreenKind.DECK_SELECTOR:
            obs.deck_candidates = [
                (b.text, b.nx, b.ny)
                for b in boxes
                if b.text and 180 <= b.ny <= 880
            ]

        elif screen == ScreenKind.MULLIGAN:
            obs.mulligan_cards = self._scan_mulligan(bgr)

        return obs
