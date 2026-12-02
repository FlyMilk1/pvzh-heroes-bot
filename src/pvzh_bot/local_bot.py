"""Closed-loop local CV + Neural OCR + Expectimax tactical bot for PvZ Heroes."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageDraw
from rich.console import Console

from pvzh_bot.config import BotConfig
from pvzh_bot.device.base import DeviceController
from pvzh_bot.engine.cards import (
    KNOWN_ZOMBIE_CARDS,
    CardSpec,
    compute_art_signature,
    parse_card_from_tooltip_ocr,
)
from pvzh_bot.engine.perception import (
    LANE_CENTERS_X,
    GameObservation,
    PerceptionEngine,
    ScreenKind,
)
from pvzh_bot.engine.solver import (
    FRIENDLY_TARGET_Y,
    PLANT_DROP_Y,
    ZOMBIE_TARGET_Y,
    PlannedAction,
    TacticalSolver,
)
from pvzh_bot.vision import _load_font, frames_are_similar, norm_to_pixel


logger = logging.getLogger(__name__)

# Safe popup dismissal targets (top-right X, top-left X, bottom continue/no-thanks)
AD_DISMISS_TARGETS = (
    (965, 58),
    (35, 58),
    (930, 70),
    (70, 70),
    (500, 880),
)

_SAFE_DISMISS_WORDS = ("no thanks", "close", "skip", "continue", "tap to continue", "next", "claim", "collect", "ok", "done", "retry", "reconnect")
_FORBIDDEN_WORDS = ("shop", "buy", "gems", "packs", "concede", "watch ad", "free gems", "get", "install", "play now", "download")


@dataclass(frozen=True)
class LocalStepResult:
    """Result of one local CV observe -> decide -> act cycle."""

    step_index: int
    screen_state: str
    action_summary: str


def classify_screen(img: Image.Image) -> str:
    """Classify the current PvZ Heroes screen (fast RGB/HSV mode for compatibility)."""
    engine = PerceptionEngine(enable_ocr=False)
    return engine.observe(img).screen.value


def _annotate_cv_frame(
    img: Image.Image,
    obs: GameObservation,
    step_index: int,
    summary: str,
    plan: Optional[PlannedAction] = None,
) -> Image.Image:
    annotated = img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    font = _load_font(14)

    # Top telemetry bar
    draw.rectangle([0, 0, w, 34], fill=(12, 16, 26))
    res_label = "Brains" if obs.active_side == "zombies" else "Sun"
    banner = (
        f"Step {step_index} | {obs.screen.value} | {res_label}={obs.player_sun} "
        f"HP={obs.player_hp}/{obs.opponent_hp} | Hand={len(obs.hand)} | {summary[:56]}"
    )
    draw.text((8, 8), banner, fill=(240, 248, 255), font=font)

    # Draw detected lane units
    top_prefix = "P" if obs.active_side == "zombies" else "Z"
    bot_prefix = "Z" if obs.active_side == "zombies" else "P"
    for lane in obs.lanes:
        lx = LANE_CENTERS_X[lane.lane_index]
        if lane.zombie is not None:
            zx, zy = norm_to_pixel(lx, ZOMBIE_TARGET_Y, w, h)
            label = "GRAVE" if lane.zombie.is_gravestone else f"{top_prefix} {lane.zombie.attack}/{lane.zombie.health}"
            if lane.zombie.frozen:
                label += " [ICE]"
            draw.rectangle([zx - 34, zy - 14, zx + 34, zy + 14], outline=(255, 90, 90), width=2)
            draw.text((zx - 30, zy - 10), label, fill=(255, 190, 190), font=font)
        for p_idx, p in enumerate(lane.plants):
            px, py = norm_to_pixel(lx, 440 + p_idx * 95, w, h)
            draw.rectangle([px - 34, py - 14, px + 34, py + 14], outline=(80, 255, 120), width=2)
            draw.text((px - 28, py - 10), f"{bot_prefix} {p.attack}/{p.health}", fill=(180, 255, 190), font=font)

    # Draw detected hand cards
    for card in obs.hand:
        cx, cy = norm_to_pixel(card.center_x, card.center_y, w, h)
        color = (70, 255, 120) if card.is_playable else (160, 160, 160)
        draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], outline=color, width=2)
        name_tag = card.spec.name[:12] if card.spec else f"c{card.cost}"
        draw.text((cx - 26, cy + 12), name_tag, fill=color, font=font)

    # Draw planned action
    if plan is not None and plan.kind in ("DRAG", "TAP", "END_TURN", "INSPECT_CARD"):
        sx, sy = norm_to_pixel(plan.x1, plan.y1, w, h)
        draw.ellipse([sx - 12, sy - 12, sx + 12, sy + 12], outline=(0, 220, 255), width=3)
        if plan.kind == "DRAG":
            ex, ey = norm_to_pixel(plan.x2, plan.y2, w, h)
            draw.line([(sx, sy), (ex, ey)], fill=(0, 220, 255), width=4)
            draw.ellipse([ex - 12, ey - 12, ex + 12, ey + 12], outline=(255, 220, 0), width=3)

    return annotated


class LocalPvzhBot:
    """Closed-loop local CV + Neural OCR + Expectimax bot for PvZ Heroes ranked play."""

    def __init__(
        self,
        config: BotConfig,
        device: DeviceController,
        *,
        console: Optional[Console] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        perception: Optional[PerceptionEngine] = None,
        solver: Optional[TacticalSolver] = None,
        preferred_side: str = "plants",
        target_deck: Optional[str] = None,
        target_win_streak: int = 0,
        max_matches: int = 0,
    ) -> None:
        self.config = config
        self.device = device
        self.console = console or Console()
        self._sleep = sleep_fn
        self.preferred_side = preferred_side.lower()
        self.perception = perception or PerceptionEngine(preferred_side=self.preferred_side)
        self.solver = solver or TacticalSolver()
        self.target_deck = target_deck
        self.target_win_streak = max(0, int(target_win_streak))
        self.max_matches = max(0, int(max_matches))

        now = datetime.now(timezone.utc)
        self.session_id = f"local_{now.strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = Path(config.logging.runs_dir) / self.session_id
        self.frames_dir = self.session_dir / "frames"
        self.events_path = self.session_dir / "events.jsonl"
        self.summary_path = self.session_dir / "summary.json"

        self._step_index = 0
        self._matches_completed = 0
        self._wins = 0
        self._losses = 0
        self._win_streak = 0
        self._in_match = False
        self._ever_queued_or_played = False
        self._match_recorded = False
        self._mulligan_done = False
        self._deck_verified = False

        self._last_frame: Optional[Image.Image] = None
        self._stuck_frames = 0
        self._failed_targets_this_turn: set[tuple[int, int]] = set()
        self._card_fail_counts: dict[int, int] = {}
        self._inspected_slots_this_turn: set[int] = set()
        self._inspected_art_hashes: set[str] = set()
        self._board_friendly_specs: dict[int, list[CardSpec]] = {}
        self._board_env_specs: dict[int, CardSpec] = {}

    def _prepare_session_dir(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if self.config.vision.save_screenshots:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    def _write_summary(self, status: str = "running") -> None:
        payload = {
            "session_id": self.session_id,
            "mode": "local_cv_ocr_solver",
            "preferred_side": self.preferred_side,
            "target_deck": self.target_deck,
            "matches_completed": self._matches_completed,
            "wins": self._wins,
            "losses": self._losses,
            "win_streak": self._win_streak,
            "target_win_streak": self.target_win_streak,
            "total_steps": self._step_index,
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _append_event(self, event: dict[str, object]) -> None:
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _tap_norm(self, nx: int, ny: int, width: int, height: int) -> None:
        px, py = norm_to_pixel(nx, ny, width, height)
        if not self.config.gameplay.dry_run:
            self.device.tap(px, py)

    def _tap_hold_norm(self, nx: int, ny: int, width: int, height: int) -> None:
        px, py = norm_to_pixel(nx, ny, width, height)
        if not self.config.gameplay.dry_run:
            self.device.tap_and_hold(px, py, duration_ms=350)

    def _drag_norm(
        self,
        nx1: int,
        ny1: int,
        nx2: int,
        ny2: int,
        width: int,
        height: int,
    ) -> None:
        sx, sy = norm_to_pixel(nx1, ny1, width, height)
        ex, ey = norm_to_pixel(nx2, ny2, width, height)
        if not self.config.gameplay.dry_run:
            self.device.drag(
                sx,
                sy,
                ex,
                ey,
                duration_ms=max(600, self.config.gameplay.default_drag_duration_ms),
            )

    def _reset_turn_state(self) -> None:
        self._failed_targets_this_turn.clear()
        self._card_fail_counts.clear()
        self._inspected_slots_this_turn.clear()

    def _sync_and_attach_board_specs(self, obs: GameObservation) -> None:
        """Align remembered friendly unit/environment CardSpecs with visible board slots."""
        for lane in obs.lanes:
            idx = lane.lane_index
            lane.env_spec = self._board_env_specs.get(idx)
            if not lane.plants:
                self._board_friendly_specs.pop(idx, None)
                continue
            known = self._board_friendly_specs.get(idx)
            if not known:
                continue
            if len(known) > len(lane.plants):
                known = known[-len(lane.plants) :]
                self._board_friendly_specs[idx] = known
            for offset in range(min(len(known), len(lane.plants))):
                lane.plants[-(offset + 1)].spec = known[-(offset + 1)]

    def _record_board_play(self, played_spec: CardSpec, target_lane: int) -> None:
        if not (0 <= target_lane < 5):
            return
        if played_spec.kind == "environment":
            self._board_env_specs[target_lane] = played_spec
            return
        if played_spec.kind in ("plant", "zombie") or played_spec.target_type == "zombie_lane":
            stored_spec = played_spec
            if played_spec.name.lower() == "beam me up":
                stored_spec = KNOWN_ZOMBIE_CARDS.get("space cadet", played_spec)
            lane_list = self._board_friendly_specs.setdefault(target_lane, [])
            fusion_idx = next((i for i, s in enumerate(lane_list) if s.fusion), None)
            if fusion_idx is not None:
                lane_list.pop(fusion_idx)
            lane_list.append(stored_spec)

    def _handle_ranked_lobby(self, obs: GameObservation) -> str:
        self._match_recorded = False
        self._mulligan_done = False
        self._board_friendly_specs.clear()
        self._board_env_specs.clear()
        self._reset_turn_state()

        if not obs.is_ranked_tab_active:
            tx, ty = obs.action_buttons.get("ranked", (700, 148))
            self._tap_norm(tx, ty, obs.width, obs.height)
            return f"select Ranked tab ({tx}, {ty})"

        if self.preferred_side == "plants" and not obs.is_plants_selected:
            self._tap_norm(412, 565, obs.width, obs.height)
            return "select Plants side (412, 565)"
        if self.preferred_side == "zombies" and obs.is_plants_selected:
            self._tap_norm(590, 565, obs.width, obs.height)
            return "select Zombies side (590, 565)"

        if (
            self.target_deck
            and not self._deck_verified
            and self.target_deck.lower() not in obs.selected_deck_text.lower()
        ):
            self._tap_norm(500, 750, obs.width, obs.height)
            return f"open Deck Selector to find '{self.target_deck}' (500, 750)"

        px, py = obs.action_buttons.get("play", (500, 930))
        self._tap_norm(px, py, obs.width, obs.height)
        self._ever_queued_or_played = True
        return f"tap Ranked PLAY ({px}, {py})"

    def _handle_deck_selector(self, obs: GameObservation) -> str:
        if self.target_deck:
            needle = self.target_deck.lower()
            for text, nx, ny in obs.deck_candidates:
                if needle in text.lower():
                    self._tap_norm(nx, ny, obs.width, obs.height)
                    self._deck_verified = True
                    return f"select deck '{text}' ({nx}, {ny})"

        # Fallback: mark verified so we don't loop if deck text was occluded or missing
        self._deck_verified = True
        self._tap_norm(65, 945, obs.width, obs.height)
        return "exit Deck Selector (65, 945)"

    def _handle_mulligan(self, obs: GameObservation) -> str:
        self._match_recorded = False
        self._board_friendly_specs.clear()
        self._board_env_specs.clear()
        self._reset_turn_state()

        if not self._mulligan_done and obs.mulligan_cards:
            redraws = self.solver.choose_mulligan_redraws(obs.mulligan_cards)
            for rx, ry in redraws:
                self._tap_norm(rx, ry, obs.width, obs.height)
                self._sleep(0.35)
            self._mulligan_done = True
            rx, ry = obs.action_buttons.get("let's rock", (500, 790))
            self._tap_norm(rx, ry, obs.width, obs.height)
            return f"mulligan redraw {len(redraws)} card(s) + Let's Rock! ({rx}, {ry})"

        rx, ry = obs.action_buttons.get("let's rock", (500, 790))
        self._tap_norm(rx, ry, obs.width, obs.height)
        return f"tap Let's Rock! ({rx}, {ry})"

    def _handle_plant_turn(self, img: Image.Image, obs: GameObservation) -> tuple[str, Optional[PlannedAction]]:
        self._sync_and_attach_board_specs(obs)
        effective_inspected = set(self._inspected_slots_this_turn)
        for c in obs.hand:
            if c.art_crop_bgr is not None:
                dhash, _ = compute_art_signature(c.art_crop_bgr)
                if dhash in self._inspected_art_hashes:
                    effective_inspected.add(c.index)

        plan = self.solver.choose_play(
            obs,
            failed_targets=self._failed_targets_this_turn,
            inspected_slots=effective_inspected,
        )

        if plan.kind == "INSPECT_CARD" and plan.card_index is not None:
            self._inspected_slots_this_turn.add(plan.card_index)
            card = next((c for c in obs.hand if c.index == plan.card_index), None)
            if card is not None and not self.config.gameplay.dry_run:
                if card.art_crop_bgr is not None:
                    dhash, _ = compute_art_signature(card.art_crop_bgr)
                    self._inspected_art_hashes.add(dhash)
                self._tap_norm(plan.x1, plan.y1, obs.width, obs.height)
                self._sleep(0.55)
                tip_img = self.device.capture_screen()
                spec = self.perception.read_tooltip_card(
                    tip_img,
                    fallback_cost=card.cost,
                    fallback_attack=card.attack,
                    fallback_health=card.health,
                    is_unit_hint=card.is_unit_card,
                )
                if card.art_crop_bgr is not None:
                    self.perception.art_cache.put(card.art_crop_bgr, spec)
                self._tap_norm(500, 180, obs.width, obs.height)
                return f"inspected & cached '{spec.name}' (cost {spec.cost})", plan
            return plan.reason, plan

        if plan.kind == "DRAG":
            self._drag_norm(plan.x1, plan.y1, plan.x2, plan.y2, obs.width, obs.height)
            if not self.config.gameplay.dry_run:
                self._sleep(1.25)
                after_img = self.device.capture_screen()
                after_obs = self.perception.observe(after_img)
                board_changed = (
                    after_obs.screen != obs.screen
                    or after_obs.player_sun != obs.player_sun
                    or len(after_obs.hand) != len(obs.hand)
                    or not frames_are_similar(img, after_img, threshold=0.025)
                )
                if not board_changed and plan.card_index is not None and plan.target_lane is not None:
                    self._failed_targets_this_turn.add((plan.card_index, plan.target_lane))
                    fails = self._card_fail_counts.get(plan.card_index, 0) + 1
                    self._card_fail_counts[plan.card_index] = fails
                    if fails >= 2:
                        for lane_idx in (-1, 0, 1, 2, 3, 4):
                            self._failed_targets_this_turn.add((plan.card_index, lane_idx))
                    return f"FAILED drag (retrying/skipping slot #{plan.card_index}): {plan.reason}", plan
            if plan.card_index is not None and plan.target_lane is not None:
                played_card = next((c for c in obs.hand if c.index == plan.card_index), None)
                if played_card is not None and played_card.spec is not None:
                    self._record_board_play(played_card.spec, plan.target_lane)
            return plan.reason, plan

        if plan.kind == "END_TURN":
            self._tap_norm(plan.x1, plan.y1, obs.width, obs.height)
            self._reset_turn_state()
            if not self.config.gameplay.dry_run:
                self._sleep(0.9)
            return plan.reason, plan

        return "wait", plan

    def _is_game_foreground(self) -> bool:
        if hasattr(self.device, "is_game_in_foreground"):
            try:
                return bool(self.device.is_game_in_foreground(self.config.device.package_name))
            except Exception:
                return True
        return True

    def _recover_game_foreground(self, *, press_back_first: bool = True) -> str:
        """Recover from Play Store / browser / Android launcher back to PvZ Heroes."""
        if self.config.gameplay.dry_run:
            return "recover foreground (dry-run)"
        if press_back_first:
            self.device.press_back()
            self._sleep(0.9)
            if self._is_game_foreground():
                return "recovered to PvZ Heroes via back()"
        self.device.ensure_game_running(self.config.device.package_name)
        self._sleep(1.5)
        return "refocused PvZ Heroes via ensure_game_running"

    def _dismiss_safe_popup(self, obs: GameObservation) -> str:
        joined_ocr = " | ".join(b.text.lower() for b in obs.ocr_boxes if b.text)
        outside_app = (
            any(k in joined_ocr for k in ("google play", "search for games", "system apps", "contains ads"))
            or not self._is_game_foreground()
        )
        if outside_app and obs.screen == ScreenKind.AD_OR_POPUP and not self.config.gameplay.dry_run:
            on_store = any(k in joined_ocr for k in ("google play", "install", "contains ads"))
            return self._recover_game_foreground(press_back_first=on_store)

        # On ad screens, wait 5s and capture a fresh screenshot so countdown X / >> buttons appear.
        target_obs = obs
        if obs.screen == ScreenKind.AD_OR_POPUP and not self.config.gameplay.dry_run:
            self._sleep(5.0)
            fresh_img = self.device.capture_screen()
            if self.config.vision.save_screenshots:
                fresh_path = self.frames_dir / f"step_{self._step_index:04d}_ad_after_5s.jpg"
                fresh_img.convert("RGB").save(fresh_path, format="JPEG", quality=85)
            target_obs = self.perception.observe(fresh_img)
            self._last_frame = fresh_img
            fresh_ocr = " | ".join(b.text.lower() for b in target_obs.ocr_boxes if b.text)
            if any(k in fresh_ocr for k in ("google play", "search for games", "system apps")) or not self._is_game_foreground():
                return self._recover_game_foreground(press_back_first=("google play" in fresh_ocr))

        def _after_ad_tap_recover(msg: str) -> str:
            if obs.screen == ScreenKind.AD_OR_POPUP and not self.config.gameplay.dry_run:
                self._sleep(1.1)
                if not self._is_game_foreground():
                    rec = self._recover_game_foreground(press_back_first=True)
                    return f"{msg} -> {rec}"
            return msg

        # 1. X / >> close icon detected anywhere in corners or via OCR
        if "ad_close" in target_obs.action_buttons:
            cx, cy = target_obs.action_buttons["ad_close"]
            self._tap_norm(cx, cy, target_obs.width, target_obs.height)
            return _after_ad_tap_recover(f"ad close X ({cx}, {cy})")

        for box in target_obs.ocr_boxes:
            txt = box.text.strip().lower()
            if txt in ("x", "×", "✕", "✖", "[x]", "(x)", ">>", "»"):
                self._tap_norm(box.nx, box.ny, target_obs.width, target_obs.height)
                return _after_ad_tap_recover(f"ad close OCR '{box.text}' ({box.nx}, {box.ny})")

        # 2. Check OCR boxes for safe dismiss buttons (never shop/buy/gems/packs/watch ad/get/install)
        for box in target_obs.ocr_boxes:
            txt = box.text.strip().lower()
            if not txt or any(bad in txt for bad in _FORBIDDEN_WORDS):
                continue
            if any(good in txt for good in _SAFE_DISMISS_WORDS):
                self._tap_norm(box.nx, box.ny, target_obs.width, target_obs.height)
                return _after_ad_tap_recover(f"dismiss popup '{box.text}' ({box.nx}, {box.ny})")

        # 3. Fallback geometric rotation / Android back
        cycle = max(0, self._stuck_frames) % (len(AD_DISMISS_TARGETS) + 1)
        if cycle == 0:
            if not self.config.gameplay.dry_run:
                self.device.press_back()
            return _after_ad_tap_recover("popup dismiss: back()")
        tx, ty = AD_DISMISS_TARGETS[cycle - 1]
        self._tap_norm(tx, ty, target_obs.width, target_obs.height)
        return _after_ad_tap_recover(f"popup dismiss: tap ({tx}, {ty})")

    def step(self) -> LocalStepResult:
        """Observe one frame, classify screen, and execute optimal tactical action."""
        self._prepare_session_dir()
        self._step_index += 1

        img = self.device.capture_screen()
        obs = self.perception.observe(img)

        if self._last_frame is not None and frames_are_similar(self._last_frame, img):
            self._stuck_frames += 1
        else:
            self._stuck_frames = 0
        self._last_frame = img

        plan: Optional[PlannedAction] = None

        if obs.screen in (
            ScreenKind.MULLIGAN,
            ScreenKind.PLANT_PLAY_TURN,
            ScreenKind.ZOMBIE_PLAY_TURN,
            ScreenKind.ZOMBIE_TRICKS_TURN,
            ScreenKind.OPPONENT_OR_COMBAT,
            ScreenKind.SUPERPOWER_BLOCK_CHOICE,
        ):
            self._in_match = True
            self._ever_queued_or_played = True
        elif obs.screen in (ScreenKind.RANKED_LOBBY, ScreenKind.HOME_MENU) and self._in_match:
            if not self._match_recorded:
                self._match_recorded = True
                self._matches_completed += 1
                self._win_streak = 0
            self._in_match = False

        if (
            obs.screen in (ScreenKind.RANKED_LOBBY, ScreenKind.HOME_MENU)
            and self.max_matches > 0
            and self._matches_completed >= self.max_matches
        ):
            summary = "match completed; pausing before next queue"
        elif obs.screen == ScreenKind.HOME_MENU:
            bx, by = obs.action_buttons.get("battle", (500, 760))
            self._tap_norm(bx, by, obs.width, obs.height)
            summary = f"tap BATTLE ({bx}, {by})"

        elif obs.screen == ScreenKind.RANKED_LOBBY:
            summary = self._handle_ranked_lobby(obs)

        elif obs.screen == ScreenKind.DECK_SELECTOR:
            summary = self._handle_deck_selector(obs)

        elif obs.screen == ScreenKind.MATCHMAKING_OR_LOADING:
            # Never fire back() or cancel during matchmaking/loading!
            summary = "wait (matchmaking / loading)"

        elif obs.screen == ScreenKind.MULLIGAN:
            summary = self._handle_mulligan(obs)

        elif obs.screen in (
            ScreenKind.PLANT_PLAY_TURN,
            ScreenKind.ZOMBIE_PLAY_TURN,
            ScreenKind.ZOMBIE_TRICKS_TURN,
        ):
            summary, plan = self._handle_plant_turn(img, obs)

        elif obs.screen == ScreenKind.OPPONENT_OR_COMBAT:
            self._reset_turn_state()
            summary = "wait (opponent turn / combat)"

        elif obs.screen == ScreenKind.SUPERPOWER_BLOCK_CHOICE:
            self._sync_and_attach_board_specs(obs)
            lines = [obs.prompt_text] if obs.prompt_text else [b.text for b in obs.ocr_boxes if 220 <= b.ny <= 620]
            spec = parse_card_from_tooltip_ocr(lines, fallback_cost=1, is_unit_hint=False, side=obs.active_side)
            plan = self.solver.choose_superpower_block_action(obs, spec)
            self._drag_norm(plan.x1, plan.y1, plan.x2, plan.y2, obs.width, obs.height)
            summary = plan.reason

        elif obs.screen == ScreenKind.CHOICE_OR_TARGET_PROMPT:
            prompt_l = obs.prompt_text.lower()
            if obs.active_side == "zombies":
                if "move" in prompt_l or "lane" in prompt_l:
                    open_empty = [
                        l.lane_index for l in obs.lanes[:4]
                        if not l.plants and l.zombie is None
                    ]
                    open_any = [l.lane_index for l in obs.lanes[:4] if not l.plants]
                    idx = open_empty[0] if open_empty else (open_any[0] if open_any else 2)
                    tx = LANE_CENTERS_X[idx]
                    self._tap_norm(tx, FRIENDLY_TARGET_Y, obs.width, obs.height)
                    summary = f"move/choose Lane {idx + 1}"
                elif "zombie" in prompt_l and any(l.plants for l in obs.lanes):
                    f_lanes = [l for l in obs.lanes if l.plants]
                    best_f = max(f_lanes, key=lambda l: sum(u.attack + u.health for u in l.plants))
                    tx = LANE_CENTERS_X[best_f.lane_index]
                    self._tap_norm(tx, FRIENDLY_TARGET_Y, obs.width, obs.height)
                    summary = f"target friendly Zombie in Lane {best_f.lane_index + 1}"
                elif any(l.zombie is not None for l in obs.lanes):
                    e_lanes = [l for l in obs.lanes if l.zombie is not None]
                    best_e = max(e_lanes, key=lambda l: l.zombie.attack + l.zombie.health)  # type: ignore[union-attr]
                    tx = LANE_CENTERS_X[best_e.lane_index]
                    self._tap_norm(tx, ZOMBIE_TARGET_Y, obs.width, obs.height)
                    summary = f"target enemy Plant in Lane {best_e.lane_index + 1}"
                else:
                    tx = LANE_CENTERS_X[2]
                    self._tap_norm(tx, FRIENDLY_TARGET_Y, obs.width, obs.height)
                    summary = "target Lane 3"
            else:
                z_lanes = [l for l in obs.lanes if l.zombie is not None]
                if z_lanes:
                    best_z = max(z_lanes, key=lambda l: l.zombie.attack + l.zombie.health)  # type: ignore[union-attr]
                    tx = LANE_CENTERS_X[best_z.lane_index]
                    self._tap_norm(tx, ZOMBIE_TARGET_Y, obs.width, obs.height)
                    summary = f"target Zombie in Lane {best_z.lane_index + 1}"
                else:
                    p_lanes = [l for l in obs.lanes if l.plants]
                    idx = p_lanes[0].lane_index if p_lanes else 2
                    tx = LANE_CENTERS_X[idx]
                    self._tap_norm(tx, FRIENDLY_TARGET_Y, obs.width, obs.height)
                    summary = f"target Lane {idx + 1}"

        elif obs.screen in (ScreenKind.VICTORY_SCREEN, ScreenKind.DEFEAT_SCREEN, ScreenKind.REWARD_OR_CONTINUE):
            if (
                self._ever_queued_or_played
                and not self._match_recorded
                and obs.screen in (ScreenKind.VICTORY_SCREEN, ScreenKind.DEFEAT_SCREEN)
            ):
                self._match_recorded = True
                self._in_match = False
                self._board_friendly_specs.clear()
                self._board_env_specs.clear()
                self._matches_completed += 1
                if obs.screen == ScreenKind.VICTORY_SCREEN:
                    self._wins += 1
                    self._win_streak += 1
                else:
                    self._losses += 1
                    self._win_streak = 0
            if (
                self._ever_queued_or_played
                and self.max_matches > 0
                and self._matches_completed >= self.max_matches
            ):
                summary = f"match ended ({obs.screen.value}); pausing immediately before next queue"
            else:
                summary = self._dismiss_safe_popup(obs)

        elif obs.screen == ScreenKind.AD_OR_POPUP:
            summary = self._dismiss_safe_popup(obs)

        else:  # ScreenKind.UNKNOWN
            if self._stuck_frames >= 4 and not self.config.gameplay.dry_run and not self._is_game_foreground():
                summary = self._recover_game_foreground(press_back_first=True)
            elif self._stuck_frames >= 12:
                summary = self._dismiss_safe_popup(obs)
            else:
                summary = "wait (unknown / transition)"

        if self.config.vision.save_screenshots:
            annotated = _annotate_cv_frame(img, obs, self._step_index, summary, plan=plan)
            frame_path = self.frames_dir / f"step_{self._step_index:04d}_{obs.screen.value}.jpg"
            annotated.save(frame_path, format="JPEG", quality=85)

        self._append_event(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "step_index": self._step_index,
                "screen": obs.screen.value,
                "player_sun": obs.player_sun,
                "player_hp": obs.player_hp,
                "opponent_hp": obs.opponent_hp,
                "hand_count": len(obs.hand),
                "summary": summary,
            }
        )
        self._write_summary("running")

        self.console.print(
            f"[cyan]Local Step {self._step_index:04d}[/cyan] "
            f"[bold]{obs.screen.value}[/bold] "
            f"(sun={obs.player_sun}, hp={obs.player_hp}/{obs.opponent_hp}, hand={len(obs.hand)}) "
            f"-> {summary}"
        )
        return LocalStepResult(
            step_index=self._step_index,
            screen_state=obs.screen.value,
            action_summary=summary,
        )

    def run(
        self,
        *,
        max_steps: int = 0,
        target_win_streak: Optional[int] = None,
        max_matches: Optional[int] = None,
    ) -> None:
        """Run the local CV + OCR + Solver bot continuously until interrupted or goal reached."""
        goal_streak = self.target_win_streak if target_win_streak is None else max(0, int(target_win_streak))
        goal_matches = self.max_matches if max_matches is None else max(0, int(max_matches))
        self.target_win_streak = goal_streak
        self.max_matches = goal_matches
        self._prepare_session_dir()
        info = self.device.connect()
        self.console.print(
            f"[bold green]Local PvZ Heroes CV/OCR/Solver Bot[/bold green] | "
            f"Device: {info.backend}:{info.identifier} ({info.width}x{info.height}) | "
            f"Side={self.preferred_side} | Deck={self.target_deck or 'current'} | "
            f"TargetStreak={goal_streak or 'unlimited'} | MaxMatches={goal_matches or 'unlimited'} | "
            f"Dry-Run={self.config.gameplay.dry_run}"
        )
        self.console.print(f"[dim]Session telemetry: {self.session_dir.resolve()}[/dim]")
        if self.config.device.auto_launch_game and not self.config.gameplay.dry_run:
            self.device.ensure_game_running(self.config.device.package_name)
            self._sleep(1.5)

        status = "completed"
        try:
            while True:
                if max_steps > 0 and self._step_index >= max_steps:
                    break
                res = self.step()
                if goal_streak > 0 and self._win_streak >= goal_streak:
                    self.console.print(
                        f"[bold green]Target win streak reached: {self._win_streak} win(s) in a row![/bold green]"
                    )
                    break
                if goal_matches > 0 and self._matches_completed >= goal_matches:
                    self.console.print(
                        f"[bold green]Completed {self._matches_completed} match(es) "
                        f"({self._wins}W-{self._losses}L). Pausing for review.[/bold green]"
                    )
                    break
                if res.screen_state in (
                    ScreenKind.OPPONENT_OR_COMBAT.value,
                    ScreenKind.PLANT_PLAY_TURN.value,
                    ScreenKind.ZOMBIE_PLAY_TURN.value,
                    ScreenKind.ZOMBIE_TRICKS_TURN.value,
                ):
                    self._sleep(0.6)
                else:
                    self._sleep(1.2)
        except KeyboardInterrupt:
            status = "interrupted"
            self.console.print("\n[yellow]Local bot stopped by user (Ctrl+C).[/yellow]")
        finally:
            self._write_summary(status)
