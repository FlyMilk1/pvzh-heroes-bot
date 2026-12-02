"""Expectimax combat simulator and tactical turn planner for PvZ Heroes Plants."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Optional

from pvzh_bot.engine.cards import CardSpec
from pvzh_bot.engine.perception import (
    LANE_CENTERS_X,
    GameObservation,
    HandCardObservation,
    LaneObservation,
    MulliganSlot,
    UnitObservation,
)


ActionKind = Literal["DRAG", "TAP", "INSPECT_CARD", "END_TURN", "WAIT"]

PLANT_DROP_Y = 630
ZOMBIE_TARGET_Y = 265
FRIENDLY_TARGET_Y = 630


@dataclass(frozen=True)
class PlannedAction:
    """Concrete controller action chosen by TacticalSolver."""

    kind: ActionKind
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    card_index: Optional[int] = None
    target_lane: Optional[int] = None
    reason: str = ""
    score: float = 0.0


@dataclass
class _SimUnit:
    attack: int
    health: int
    frozen: bool = False
    is_gravestone: bool = False
    amphibious: bool = False
    team_up: bool = False
    double_strike: bool = False
    bullseye: bool = False
    strikethrough: bool = False
    splash_damage: int = 0
    torchwood: bool = False
    pea_tribe: bool = False
    scaling_priority: int = 0
    is_newly_played: bool = False


@dataclass
class _SimLane:
    lane_index: int
    zombie: Optional[_SimUnit] = None
    plants: list[_SimUnit] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.plants is None:
            self.plants = []


@dataclass(frozen=True)
class CombatOutcome:
    """Result of simulating all 5 lanes left-to-right."""

    player_hp_end: int
    opp_hp_expected_end: int
    opp_hp_worst_case_end: int
    guaranteed_lethal: bool
    zombies_killed_value: float
    plants_lost_value: float
    surviving_plant_power: int
    surviving_scaling_value: float


def _clone_sim_lanes(lanes: list[LaneObservation]) -> list[_SimLane]:
    cloned: list[_SimLane] = []
    for lane in lanes:
        z = (
            _SimUnit(
                attack=lane.zombie.attack,
                health=lane.zombie.health,
                frozen=lane.zombie.frozen,
                is_gravestone=lane.zombie.is_gravestone,
            )
            if lane.zombie is not None
            else None
        )
        ps = [
            _SimUnit(
                attack=p.attack,
                health=p.health,
                frozen=p.frozen,
                team_up=p.is_wall,
            )
            for p in lane.plants
        ]
        cloned.append(_SimLane(lane_index=lane.lane_index, zombie=z, plants=ps))
    return cloned


def simulate_combat(
    sim_lanes: list[_SimLane],
    *,
    player_hp: int,
    opponent_hp: int,
    opponent_blocks_remaining: int = 3,
    opponent_block_segments: int = 0,
) -> CombatOutcome:
    """Simulate PvZ Heroes combat from Lane 0 (Heights) -> Lane 4 (Water)."""
    p_hp = player_hp
    opp_exp = float(opponent_hp)
    opp_worst = opponent_hp
    blocks_left = opponent_blocks_remaining
    segs_worst = opponent_block_segments

    zombies_killed_val = 0.0
    plants_lost_val = 0.0

    def _apply_hero_hit(dmg: int, bullseye: bool) -> None:
        nonlocal opp_exp, opp_worst, blocks_left, segs_worst
        if dmg <= 0:
            return
        if bullseye or blocks_left <= 0:
            opp_exp -= dmg
            opp_worst -= dmg
            return
        # Average block charge is 2 segments; worst-case lethal assumes 3 segments per hit
        segs_worst += 3
        if segs_worst >= 8:
            segs_worst -= 8
            blocks_left -= 1
            # Worst-case blocked; expected value loses ~1/3 of hit to block
            opp_exp -= dmg * 0.65
        else:
            opp_exp -= dmg
            opp_worst -= dmg

    for idx, lane in enumerate(sim_lanes):
        if opp_worst <= 0 or p_hp <= 0:
            break

        z = lane.zombie
        ps = [p for p in lane.plants if p.health > 0]
        torchwood_buff = 2 if any(p.torchwood for p in ps) else 0

        # Plants attack (and Double-Strike if surviving)
        # Note: in PvZ Heroes, Plant and Zombie in a lane strike simultaneously, then Double Strike triggers.
        total_plant_dmg_to_zombie = 0
        for p in ps:
            eff_atk = p.attack + (torchwood_buff if p.pea_tribe else 0)
            if eff_atk <= 0:
                continue
            if z is not None and z.health > 0:
                if z.is_gravestone:
                    if p.strikethrough:
                        _apply_hero_hit(eff_atk, p.bullseye)
                    # Gravestone absorbs non-strikethrough plant attack
                else:
                    total_plant_dmg_to_zombie += eff_atk
                    if p.strikethrough:
                        _apply_hero_hit(eff_atk, p.bullseye)
                    if p.splash_damage > 0:
                        for adj_idx in (idx - 1, idx + 1):
                            if 0 <= adj_idx < len(sim_lanes):
                                adj_z = sim_lanes[adj_idx].zombie
                                if adj_z is not None and not adj_z.is_gravestone and adj_z.health > 0:
                                    adj_z.health -= p.splash_damage
            else:
                _apply_hero_hit(eff_atk, p.bullseye)

        # Zombie attacks frontmost plant or Player Hero
        z_atk = z.attack if (z is not None and not z.frozen and not z.is_gravestone and z.health > 0) else 0
        if z is not None and not z.is_gravestone and total_plant_dmg_to_zombie > 0:
            z.health -= total_plant_dmg_to_zombie
            if z.health <= 0:
                zombies_killed_val += (z.attack + max(1, z.health + total_plant_dmg_to_zombie))

        if z_atk > 0:
            if ps:
                front = ps[0]
                orig_val = front.attack + front.health + (2 if front.scaling_priority > 0 else 0)
                front.health -= z_atk
                if front.health <= 0:
                    plants_lost_val += orig_val
            else:
                p_hp -= z_atk

        # Double Strike bonus attack for surviving Double Strike plants
        for p in ps:
            if p.health <= 0 or not p.double_strike:
                continue
            eff_atk = p.attack + (torchwood_buff if p.pea_tribe else 0)
            if eff_atk <= 0:
                continue
            if z is not None and z.health > 0 and not z.is_gravestone:
                z.health -= eff_atk
                if z.health <= 0:
                    zombies_killed_val += z.attack + 2
                if p.strikethrough:
                    _apply_hero_hit(eff_atk, p.bullseye)
            elif z is None or z.health <= 0:
                _apply_hero_hit(eff_atk, p.bullseye)

    # Account for splash kills that didn't get counted inline
    surviving_power = 0
    surviving_scaling = 0.0
    for lane in sim_lanes:
        for p in lane.plants:
            if p.health > 0:
                surviving_power += p.attack * (2 if p.double_strike else 1)
                if p.scaling_priority > 0:
                    surviving_scaling += float(p.scaling_priority)

    return CombatOutcome(
        player_hp_end=p_hp,
        opp_hp_expected_end=int(round(opp_exp)),
        opp_hp_worst_case_end=opp_worst,
        guaranteed_lethal=opp_worst <= 0,
        zombies_killed_value=zombies_killed_val,
        plants_lost_value=plants_lost_val,
        surviving_plant_power=surviving_power,
        surviving_scaling_value=surviving_scaling,
    )


def _effective_spec(card: HandCardObservation) -> CardSpec:
    if card.spec is not None:
        return card.spec
    if card.is_unit_card:
        return CardSpec(
            name=f"Plant({card.attack}/{card.health})",
            cost=card.cost,
            kind="plant",
            attack=card.attack,
            health=card.health,
            target_type="plant_lane",
        )
    return CardSpec(
        name=f"UnknownTrick({card.cost})",
        cost=card.cost,
        kind="trick",
        target_type="untargeted_trick",
    )


class TacticalSolver:
    """Evaluates Mulligan, card inspections, plays, and combat math."""

    def choose_mulligan_redraws(self, slots: list[MulliganSlot]) -> list[tuple[int, int]]:
        """Return (redraw_x, redraw_y) coordinates for cards that hurt opening curve."""
        cheap_units = sum(1 for s in slots if s.is_unit and s.cost <= 2)
        kept_mid = 0
        redraws: list[tuple[int, int]] = []

        for slot in slots:
            if not slot.has_redraw_button:
                continue
            # Redraw 5+ cost bricks unconditionally
            if slot.cost >= 5:
                redraws.append((slot.redraw_x, slot.redraw_y))
            elif slot.cost == 4:
                # Keep at most one 4-drop curve-topper ONLY if we already have early plays
                if cheap_units >= 2 and kept_mid == 0:
                    kept_mid += 1
                else:
                    redraws.append((slot.redraw_x, slot.redraw_y))
            elif not slot.is_unit and slot.cost >= 2:
                # Redraw reactive 2-3+ cost tricks in opening hand
                redraws.append((slot.redraw_x, slot.redraw_y))

        return redraws

    def _can_play_unit_in_lane(self, spec: CardSpec, lane: LaneObservation) -> bool:
        if lane.lane_index == 4 and not spec.amphibious:
            return False
        if spec.kind == "zombie":
            return len(lane.plants) == 0  # Zombies never have Team-Up
        if len(lane.plants) >= 2:
            return False
        if len(lane.plants) == 1:
            if not spec.team_up and not lane.plants[0].is_wall:
                return False
        return True

    def _apply_candidate_to_sim(
        self,
        sim_lanes: list[_SimLane],
        spec: CardSpec,
        target_lane_idx: int,
    ) -> bool:
        """Apply a candidate card to cloned simulation lanes. Returns False if illegal/no-op."""
        lane = sim_lanes[target_lane_idx]

        if spec.kind in ("plant", "zombie"):
            new_unit = _SimUnit(
                attack=spec.attack + (spec.heights_bonus if target_lane_idx == 0 else 0),
                health=max(1, spec.health + (spec.heights_bonus if target_lane_idx == 0 else 0)),
                amphibious=spec.amphibious,
                team_up=spec.team_up,
                double_strike=spec.double_strike,
                bullseye=spec.bullseye,
                strikethrough=spec.strikethrough,
                splash_damage=spec.splash_damage,
                torchwood=spec.torchwood,
                pea_tribe=spec.pea_tribe,
                scaling_priority=spec.scaling_priority,
                is_newly_played=True,
            )
            if spec.team_up and lane.plants:
                if new_unit.attack == 0:
                    lane.plants.insert(0, new_unit)
                else:
                    lane.plants.append(new_unit)
            else:
                lane.plants.append(new_unit)

            if spec.freeze_on_play and lane.zombie is not None and not lane.zombie.is_gravestone:
                lane.zombie.frozen = True
            if spec.bounce_on_play and lane.zombie is not None and not lane.zombie.is_gravestone:
                lane.zombie = None
            return True

        if spec.target_type == "middle_lane_blast":
            mid = sim_lanes[2]
            if mid.zombie is not None and not mid.zombie.is_gravestone:
                mid.zombie.health -= spec.direct_damage
                if mid.zombie.health <= 0:
                    mid.zombie = None
            elif mid.zombie is None:
                mid.plants.append(_SimUnit(attack=spec.direct_damage, health=1, is_newly_played=True))
            return True

        if spec.target_type in ("zombie_target", "enemy_unit_target"):
            if lane.zombie is None or lane.zombie.is_gravestone:
                return False
            if spec.freeze_on_play:
                if lane.zombie.frozen:
                    return False
                lane.zombie.frozen = True
                return True
            if spec.bounce_on_play:
                lane.zombie = None
                return True
            if spec.direct_damage > 0:
                lane.zombie.health -= spec.direct_damage
                if lane.zombie.health <= 0:
                    lane.zombie = None
                return True
            lane.zombie.attack = max(0, lane.zombie.attack - 2)
            return True

        if spec.target_type == "gravestone_target":
            if lane.zombie is None or not lane.zombie.is_gravestone:
                return False
            lane.zombie = None
            return True

        if spec.target_type in ("friendly_plant_target", "friendly_unit_target"):
            if not lane.plants:
                return False
            # Buff best attacking plant in lane
            target_p = max(lane.plants, key=lambda p: (p.attack, p.health))
            target_p.attack += spec.buff_attack
            target_p.health += spec.buff_health
            if spec.bonus_attack:
                # Model immediate bonus attack before Zombie strikes
                if lane.zombie is not None and not lane.zombie.is_gravestone:
                    lane.zombie.health -= target_p.attack
                    if lane.zombie.health <= 0:
                        lane.zombie = None
                elif lane.zombie is None:
                    lane.plants.append(_SimUnit(attack=target_p.attack, health=1, is_newly_played=True))
            return True

        if spec.target_type == "untargeted_trick":
            if spec.bounce_on_play:
                # Whirlwind bounces a random zombie; model expected removal of average threat
                active_z = [l for l in sim_lanes if l.zombie is not None and not l.zombie.is_gravestone]
                if not active_z:
                    return False
                # Conservative: assume it bounces the weakest/average zombie unless only 1 exists
                worst_case_lane = min(active_z, key=lambda l: l.zombie.attack + l.zombie.health)  # type: ignore[union-attr]
                worst_case_lane.zombie = None
                return True
            if spec.draw_cards > 0:
                return True
            return False

        if spec.target_type == "environment_lane":
            if spec.double_strike and lane.plants:
                lane.plants[0].double_strike = True
                return True
            return len(lane.plants) > 0

        return False

    def _score_candidate(
        self,
        *,
        obs: GameObservation,
        baseline: CombatOutcome,
        after: CombatOutcome,
        spec: CardSpec,
        target_lane: int,
        has_playable_unit: bool,
    ) -> float:
        score = 0.0

        # 1. Guaranteed Lethal overrides everything
        if after.guaranteed_lethal and not baseline.guaranteed_lethal:
            return 10000.0 - target_lane * 50.0

        # 2. Prevent opponent lethal this turn
        if baseline.player_hp_end <= 0 and after.player_hp_end > 0:
            score += 5000.0

        # 3. Direct Hero damage & HP preservation
        opp_dmg_gain = baseline.opp_hp_expected_end - after.opp_hp_expected_end
        hero_hp_saved = after.player_hp_end - baseline.player_hp_end
        score += opp_dmg_gain * 11.0 + hero_hp_saved * 14.0

        # 4. Combat trade value delta
        z_delta = after.zombies_killed_value - baseline.zombies_killed_value
        p_delta = after.plants_lost_value - baseline.plants_lost_value
        score += z_delta * 20.0 - p_delta * 18.0

        # 5. Board presence & scaling engine survival
        power_delta = after.surviving_plant_power - baseline.surviving_plant_power
        scaling_delta = after.surviving_scaling_value - baseline.surviving_scaling_value
        score += power_delta * 9.0 + scaling_delta * 14.0

        # Penalize feeding a high-priority scaling card directly into an unbeatable Zombie
        lane = obs.lanes[target_lane]
        if spec.kind == "plant":
            score += 18.0  # Tempo bonus for developing a unit
            if lane.zombie is None:
                score += 6.0
                if spec.scaling_priority >= 2:
                    score += 12.0  # Uncontested scaling lane!
            else:
                # Check if our newly played plant dies immediately without killing the zombie
                incoming_hp = spec.health + (spec.heights_bonus if target_lane == 0 else 0)
                incoming_atk = spec.attack + (spec.heights_bonus if target_lane == 0 else 0)
                if (
                    not lane.zombie.frozen
                    and not lane.zombie.is_gravestone
                    and lane.zombie.attack >= incoming_hp
                    and incoming_atk < lane.zombie.health
                    and baseline.player_hp_end > 0
                ):
                    score -= 28.0 + spec.scaling_priority * 8.0

            if target_lane == 0 and spec.heights_bonus > 0:
                score += 16.0
            if target_lane == 4 and spec.amphibious:
                score += 18.0
            if spec.torchwood and any(p for p in lane.plants):
                score += 15.0

        # 6. Smart Trick Gating (avoid wasting reactive tricks for zero value)
        if spec.kind == "trick":
            if spec.target_type == "middle_lane_blast":
                mid_z = obs.lanes[2].zombie
                if mid_z is not None and not mid_z.is_gravestone:
                    if mid_z.attack >= 3 or mid_z.health <= 5:
                        score += 22.0
                elif (obs.opponent_hp or 20) <= 10:
                    score += 18.0
                else:
                    score -= 10.0  # Save Precision Blast for meaningful damage/removal

            elif spec.bounce_on_play and spec.target_type == "untargeted_trick":
                # Whirlwind: don't waste on Turn 1 vs weak 1-2 drop if we have a unit to develop!
                active_z = [l.zombie for l in obs.lanes if l.zombie is not None and not l.zombie.is_gravestone]
                max_z_threat = max((z.attack + z.health for z in active_z), default=0)
                if has_playable_unit and max_z_threat <= 4:
                    score -= 35.0
                elif max_z_threat >= 6:
                    score += 20.0

            elif spec.freeze_on_play and spec.target_type == "zombie_target":
                if lane.zombie is None or lane.zombie.attack < 2:
                    score -= 20.0
                elif lane.plants:
                    score += 16.0  # Freeze + friendly trade is strong

            elif spec.draw_cards > 0:
                if has_playable_unit:
                    # Develop board before drawing unless no unit plays exist
                    score -= 20.0
                else:
                    score += 12.0 * spec.draw_cards

        return score

    def choose_play(
        self,
        obs: GameObservation,
        *,
        failed_targets: Optional[set[tuple[int, int]]] = None,
        inspected_slots: Optional[set[int]] = None,
    ) -> PlannedAction:
        """Select the highest-EV legal action for the current Plant Play turn."""
        failed = failed_targets or set()
        inspected = inspected_slots or set()

        playable = [c for c in obs.hand if c.is_playable]
        if not playable or (obs.player_sun is not None and obs.player_sun <= 0):
            return PlannedAction(kind="END_TURN", x1=852, y1=758, reason="No playable cards or 0 Sun")

        # Inspect unidentified Tricks / Superpowers once so we know exact targeting & abilities
        for card in playable:
            if card.spec is None and not card.is_unit_card and card.index not in inspected:
                return PlannedAction(
                    kind="INSPECT_CARD",
                    x1=card.center_x,
                    y1=card.center_y,
                    card_index=card.index,
                    reason=f"Inspect unknown card slot #{card.index} (cost {card.cost})",
                )

        p_hp = obs.player_hp if obs.player_hp is not None else 20
        opp_hp = obs.opponent_hp if obs.opponent_hp is not None else 20

        baseline = simulate_combat(
            _clone_sim_lanes(obs.lanes),
            player_hp=p_hp,
            opponent_hp=opp_hp,
            opponent_blocks_remaining=obs.opponent_blocks_remaining,
            opponent_block_segments=obs.opponent_block_segments,
        )

        has_playable_unit = any(_effective_spec(c).kind in ("plant", "zombie") for c in playable)
        best_action: Optional[PlannedAction] = None
        best_score = 4.0  # Minimum positive EV threshold (prevents wasting tricks for negative value)

        for card in playable:
            spec = _effective_spec(card)
            if obs.active_side == "zombies" and spec.kind == "plant":
                spec = replace(spec, kind="zombie", target_type="zombie_lane")

            # Enforce PvZ Heroes turn-phase legality!
            if obs.screen.value == "zombie_play" and spec.kind in ("trick", "environment"):
                continue
            if obs.screen.value == "zombie_tricks" and spec.kind == "zombie" and spec.target_type == "zombie_lane":
                continue

            candidate_lanes: list[int] = []

            if spec.kind in ("plant", "zombie"):
                candidate_lanes = [
                    idx for idx in range(5) if self._can_play_unit_in_lane(spec, obs.lanes[idx])
                ]
            elif spec.target_type == "middle_lane_blast":
                candidate_lanes = [2]
            elif spec.target_type in ("zombie_target", "enemy_unit_target"):
                candidate_lanes = [
                    idx
                    for idx, l in enumerate(obs.lanes)
                    if l.zombie is not None and not l.zombie.is_gravestone
                ]
            elif spec.target_type == "gravestone_target":
                candidate_lanes = [
                    idx
                    for idx, l in enumerate(obs.lanes)
                    if l.zombie is not None and l.zombie.is_gravestone
                ]
            elif spec.target_type in ("friendly_plant_target", "friendly_unit_target"):
                candidate_lanes = [idx for idx, l in enumerate(obs.lanes) if len(l.plants) > 0]
            elif spec.target_type == "environment_lane":
                candidate_lanes = [0, 1, 2, 3]
            elif spec.target_type == "untargeted_trick":
                candidate_lanes = [2]

            for lane_idx in candidate_lanes:
                if (card.index, lane_idx) in failed:
                    continue
                sim = _clone_sim_lanes(obs.lanes)
                if not self._apply_candidate_to_sim(sim, spec, lane_idx):
                    continue
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                )
                score = self._score_candidate(
                    obs=obs,
                    baseline=baseline,
                    after=after,
                    spec=spec,
                    target_lane=lane_idx,
                    has_playable_unit=has_playable_unit,
                )
                if score > best_score:
                    best_score = score
                    tx = LANE_CENTERS_X[lane_idx]
                    if spec.target_type in ("zombie_target", "enemy_unit_target", "gravestone_target"):
                        ty = ZOMBIE_TARGET_Y
                    elif spec.target_type in ("friendly_plant_target", "friendly_unit_target"):
                        ty = FRIENDLY_TARGET_Y
                    elif spec.target_type in ("untargeted_trick", "middle_lane_blast", "environment_lane"):
                        ty = 500
                    else:
                        ty = PLANT_DROP_Y
                    best_action = PlannedAction(
                        kind="DRAG",
                        x1=card.center_x,
                        y1=card.center_y,
                        x2=tx,
                        y2=ty,
                        card_index=card.index,
                        target_lane=lane_idx,
                        reason=f"Play {spec.name} (cost {spec.cost}) -> Lane {lane_idx + 1} [EV={score:.1f}]",
                        score=score,
                    )

        if best_action is not None:
            return best_action

        return PlannedAction(
            kind="END_TURN",
            x1=852,
            y1=758,
            reason="No positive-EV plays left -> End Turn",
        )

    def choose_superpower_block_action(
        self,
        obs: GameObservation,
        spec: CardSpec,
    ) -> PlannedAction:
        """Decide whether to PLAY (drag to board/target) or KEEP (drag to hand) a blocked Superpower."""
        card_x, card_y = 500, 520
        keep_action = PlannedAction(
            kind="DRAG",
            x1=card_x,
            y1=card_y,
            x2=500,
            y2=885,
            reason=f"Keep Superpower '{spec.name}' (drag to hand)",
        )

        p_hp = obs.player_hp if obs.player_hp is not None else 20
        opp_hp = obs.opponent_hp if obs.opponent_hp is not None else 20
        baseline = simulate_combat(
            _clone_sim_lanes(obs.lanes),
            player_hp=p_hp,
            opponent_hp=opp_hp,
            opponent_blocks_remaining=obs.opponent_blocks_remaining,
            opponent_block_segments=obs.opponent_block_segments,
        )

        if spec.target_type in ("zombie_target", "enemy_unit_target"):
            candidate_lanes = [
                idx
                for idx, l in enumerate(obs.lanes)
                if l.zombie is not None
                and not l.zombie.is_gravestone
                and not (spec.freeze_on_play and l.zombie.frozen)
            ]
            if not candidate_lanes:
                return keep_action
            best_lane = candidate_lanes[0]
            best_score = -1e9
            for lane_idx in candidate_lanes:
                sim = _clone_sim_lanes(obs.lanes)
                if not self._apply_candidate_to_sim(sim, spec, lane_idx):
                    continue
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                )
                score = self._score_candidate(
                    obs=obs,
                    baseline=baseline,
                    after=after,
                    spec=spec,
                    target_lane=lane_idx,
                    has_playable_unit=False,
                )
                if score > best_score:
                    best_score = score
                    best_lane = lane_idx
            if best_score > 0.0 or spec.draw_cards > 0:
                return PlannedAction(
                    kind="DRAG",
                    x1=card_x,
                    y1=card_y,
                    x2=LANE_CENTERS_X[best_lane],
                    y2=ZOMBIE_TARGET_Y,
                    target_lane=best_lane,
                    reason=f"Play Superpower '{spec.name}' -> Lane {best_lane + 1} [EV={best_score:.1f}]",
                    score=best_score,
                )
            return keep_action

        if spec.target_type in ("friendly_plant_target", "friendly_unit_target"):
            candidate_lanes = [idx for idx, l in enumerate(obs.lanes) if len(l.plants) > 0]
            if not candidate_lanes:
                return keep_action
            best_lane = candidate_lanes[0]
            best_score = -1e9
            for lane_idx in candidate_lanes:
                sim = _clone_sim_lanes(obs.lanes)
                if not self._apply_candidate_to_sim(sim, spec, lane_idx):
                    continue
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                )
                score = self._score_candidate(
                    obs=obs,
                    baseline=baseline,
                    after=after,
                    spec=spec,
                    target_lane=lane_idx,
                    has_playable_unit=False,
                )
                if score > best_score:
                    best_score = score
                    best_lane = lane_idx
            if best_score > 4.0:
                return PlannedAction(
                    kind="DRAG",
                    x1=card_x,
                    y1=card_y,
                    x2=LANE_CENTERS_X[best_lane],
                    y2=FRIENDLY_TARGET_Y,
                    target_lane=best_lane,
                    reason=f"Play Superpower '{spec.name}' -> Lane {best_lane + 1} [EV={best_score:.1f}]",
                    score=best_score,
                )
            return keep_action

        if spec.target_type == "middle_lane_blast":
            mid_z = obs.lanes[2].zombie
            if mid_z is not None and mid_z.is_gravestone:
                return keep_action
            return PlannedAction(
                kind="DRAG",
                x1=card_x,
                y1=card_y,
                x2=LANE_CENTERS_X[2],
                y2=300,
                target_lane=2,
                reason=f"Play Superpower '{spec.name}' -> Middle Lane (free 5 dmg)",
            )

        if spec.bounce_on_play:
            active_z = [l for l in obs.lanes if l.zombie is not None and not l.zombie.is_gravestone]
            if not active_z:
                return keep_action
            return PlannedAction(
                kind="DRAG",
                x1=card_x,
                y1=card_y,
                x2=500,
                y2=300,
                reason=f"Play Superpower '{spec.name}' (free bounce)",
            )

        if spec.draw_cards > 0 or spec.direct_damage > 0:
            return PlannedAction(
                kind="DRAG",
                x1=card_x,
                y1=card_y,
                x2=500,
                y2=300,
                reason=f"Play Superpower '{spec.name}' (free value)",
            )

        return keep_action
