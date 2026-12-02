"""Expectimax combat simulator and tactical turn planner for PvZ Heroes Plants & Zombies."""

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
)


ActionKind = Literal["DRAG", "TAP", "INSPECT_CARD", "END_TURN", "WAIT"]

PLANT_DROP_Y = 630
ZOMBIE_TARGET_Y = 265
FRIENDLY_TARGET_Y = 630
OPPONENT_HERO_X = 500
OPPONENT_HERO_Y = 85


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
    deadly: bool = False
    frenzy: bool = False
    armored: int = 0
    overshoot: int = 0
    anti_hero: int = 0
    splash_damage: int = 0
    torchwood: bool = False
    pea_tribe: bool = False
    scaling_priority: int = 0
    is_newly_played: bool = False
    spec: Optional[CardSpec] = None


@dataclass
class _SimLane:
    lane_index: int
    zombie: Optional[_SimUnit] = None
    plants: list[_SimUnit] = None  # type: ignore[assignment]
    env_spec: Optional[CardSpec] = None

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
                is_gravestone=p.is_gravestone,
                amphibious=p.spec.amphibious if p.spec else False,
                team_up=p.is_wall or (p.spec.team_up if p.spec else False),
                double_strike=p.spec.double_strike if p.spec else False,
                bullseye=p.spec.bullseye if p.spec else False,
                strikethrough=p.spec.strikethrough if p.spec else False,
                deadly=p.deadly or (p.spec.deadly if p.spec else False),
                frenzy=p.spec.frenzy if p.spec else False,
                armored=p.spec.armored if p.spec else 0,
                overshoot=p.spec.overshoot if p.spec else 0,
                anti_hero=p.spec.anti_hero if p.spec else 0,
                splash_damage=p.spec.splash_damage if p.spec else 0,
                torchwood=p.spec.torchwood if p.spec else False,
                pea_tribe=p.spec.pea_tribe if p.spec else False,
                scaling_priority=p.spec.scaling_priority if p.spec else 0,
                spec=p.spec,
            )
            for p in lane.plants
        ]
        cloned.append(_SimLane(lane_index=lane.lane_index, zombie=z, plants=ps, env_spec=lane.env_spec))
    return cloned


def simulate_combat(
    sim_lanes: list[_SimLane],
    *,
    player_hp: int,
    opponent_hp: int,
    opponent_blocks_remaining: int = 3,
    opponent_block_segments: int = 0,
    pre_opp_damage: int = 0,
    pre_player_heal: int = 0,
) -> CombatOutcome:
    """Simulate PvZ Heroes combat from Lane 0 (Heights) -> Lane 4 (Water).

    Perspective-neutral: `lane.plants` are friendly units (bottom row),
    and `lane.zombie` is the opponent's unit (top row).
    """
    p_hp = min(20, player_hp + max(0, pre_player_heal))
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

    if pre_opp_damage > 0:
        _apply_hero_hit(pre_opp_damage, False)

    for idx, lane in enumerate(sim_lanes):
        if opp_worst <= 0 or p_hp <= 0:
            break

        z = lane.zombie
        z_orig_val = (z.attack + max(1, z.health)) if z is not None else 0
        ps = [p for p in lane.plants if p.health > 0]
        torchwood_buff = 2 if any(p.torchwood for p in ps) else 0

        # Overshoot triggers before combat in the lane
        for p in ps:
            if p.overshoot > 0:
                _apply_hero_hit(p.overshoot, p.bullseye)

        # Friendly units attack (simultaneous with enemy unit in lane, then Double Strike / Frenzy)
        total_plant_dmg_to_zombie = 0
        any_deadly_hit = False
        for p in ps:
            is_unblocked = z is None or z.health <= 0
            eff_atk = p.attack + (torchwood_buff if p.pea_tribe else 0) + (p.anti_hero if is_unblocked else 0)
            if eff_atk <= 0:
                continue
            if z is not None and z.health > 0:
                if z.is_gravestone:
                    if p.strikethrough:
                        _apply_hero_hit(eff_atk, p.bullseye)
                    # Gravestone absorbs non-strikethrough attack
                else:
                    total_plant_dmg_to_zombie += eff_atk
                    if p.deadly:
                        any_deadly_hit = True
                    if p.strikethrough:
                        _apply_hero_hit(eff_atk, p.bullseye)
                    if p.splash_damage > 0:
                        for adj_idx in (idx - 1, idx + 1):
                            if 0 <= adj_idx < len(sim_lanes):
                                adj_z = sim_lanes[adj_idx].zombie
                                if adj_z is not None and not adj_z.is_gravestone and adj_z.health > 0:
                                    adj_z.health -= p.splash_damage
                                    if adj_z.health <= 0:
                                        zombies_killed_val += adj_z.attack + max(1, adj_z.health + p.splash_damage)
            else:
                _apply_hero_hit(eff_atk, p.bullseye)

        # Enemy unit attacks frontmost friendly unit or Player Hero
        z_atk = z.attack if (z is not None and not z.frozen and not z.is_gravestone and z.health > 0) else 0
        z_died = False
        if z is not None and not z.is_gravestone and (total_plant_dmg_to_zombie > 0 or any_deadly_hit):
            if any_deadly_hit:
                z.health = 0
            else:
                z.health -= total_plant_dmg_to_zombie
            if z.health <= 0:
                z_died = True
                zombies_killed_val += z_orig_val

        if z_atk > 0:
            if ps:
                front = ps[0]
                orig_val = front.attack + front.health + (2 if front.scaling_priority > 0 else 0)
                dmg_taken = max(0, z_atk - front.armored)
                front.health -= dmg_taken
                if front.health <= 0:
                    plants_lost_val += orig_val
            else:
                p_hp -= z_atk

        # Frenzy bonus attack if friendly unit destroyed the blocking enemy unit and survived
        if z_died:
            for p in ps:
                if p.health <= 0 or not p.frenzy:
                    continue
                eff_atk = p.attack + (torchwood_buff if p.pea_tribe else 0) + p.anti_hero
                if eff_atk > 0:
                    _apply_hero_hit(eff_atk, p.bullseye)

        # Double Strike bonus attack for surviving Double Strike units
        for p in ps:
            if p.health <= 0 or not p.double_strike:
                continue
            is_unblocked = z is None or z.health <= 0
            eff_atk = p.attack + (torchwood_buff if p.pea_tribe else 0) + (p.anti_hero if is_unblocked else 0)
            if eff_atk <= 0:
                continue
            if z is not None and z.health > 0 and not z.is_gravestone:
                if p.deadly:
                    z.health = 0
                else:
                    z.health -= eff_atk
                if z.health <= 0:
                    zombies_killed_val += z_orig_val
                if p.strikethrough:
                    _apply_hero_hit(eff_atk, p.bullseye)
            elif z is None or z.health <= 0:
                _apply_hero_hit(eff_atk, p.bullseye)

    surviving_power = 0
    surviving_scaling = 0.0
    for lane in sim_lanes:
        for p in lane.plants:
            if p.health > 0:
                eff_power = p.attack + (p.anti_hero // 2) + p.overshoot
                surviving_power += eff_power * (2 if p.double_strike else 1)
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
            elif slot.is_unit and slot.cost == 3 and cheap_units == 0 and slot.health <= 2:
                # Redraw fragile 3-cost units (e.g. Brain Vendor 2/1) when missing Turn 1-2 plays
                redraws.append((slot.redraw_x, slot.redraw_y))
            elif not slot.is_unit and slot.cost >= 2:
                # Redraw reactive 2-3+ cost tricks in opening hand
                redraws.append((slot.redraw_x, slot.redraw_y))

        return redraws

    def _lane_fusion_base(self, lane: LaneObservation) -> Optional[CardSpec]:
        for unit in lane.plants:
            if unit.spec is not None and unit.spec.fusion:
                return unit.spec
        return None

    def _can_play_unit_in_lane(self, spec: CardSpec, lane: LaneObservation) -> bool:
        fusion_base = self._lane_fusion_base(lane)
        if lane.lane_index == 4 and not spec.amphibious:
            if not (fusion_base is not None and fusion_base.fusion_grants_amphibious):
                return False
        if spec.kind == "zombie" or spec.target_type == "zombie_lane":
            return len(lane.plants) == 0 or fusion_base is not None
        if len(lane.plants) >= 2:
            return False
        if len(lane.plants) == 1:
            if fusion_base is not None:
                return True
            if not spec.team_up and not lane.plants[0].is_wall:
                return False
        return True

    def _apply_bonus_attack(self, attacker: _SimUnit, target_lane: _SimLane) -> int:
        """Simulate an immediate bonus attack in `target_lane` and return hero damage dealt."""
        eff_atk = attacker.attack + (attacker.anti_hero if target_lane.zombie is None else 0)
        if eff_atk <= 0:
            return 0
        if target_lane.zombie is not None and not target_lane.zombie.is_gravestone:
            if attacker.deadly:
                target_lane.zombie.health = 0
            else:
                target_lane.zombie.health -= eff_atk
            if target_lane.zombie.health <= 0:
                target_lane.zombie = None
                if attacker.frenzy:
                    return eff_atk
            elif attacker.strikethrough:
                return eff_atk
            return 0
        if target_lane.zombie is None:
            return eff_atk
        return 0

    def _apply_candidate_to_sim(
        self,
        sim_lanes: list[_SimLane],
        spec: CardSpec,
        target_lane_idx: int,
    ) -> Optional[tuple[int, int]]:
        """Apply a candidate card to cloned simulation lanes.

        Returns `(extra_opp_damage, extra_player_heal)` or `None` if illegal/no-op.
        """
        extra_opp_dmg = 0
        extra_heal = 0

        if target_lane_idx == -1:
            if spec.can_target_hero and spec.direct_damage > 0:
                return spec.direct_damage, spec.heal_hero
            return None

        lane = sim_lanes[target_lane_idx]

        if spec.kind in ("plant", "zombie") or spec.target_type == "zombie_lane":
            board_specs = [u.spec for l in sim_lanes for u in l.plants if u.spec is not None]
            carver_count = sum(1 for s in board_specs if s.name.lower() == "headstone carver")
            has_toxic_waste = any(s.name.lower() == "toxic waste imp" for s in board_specs)
            lane_env = lane.env_spec
            hides_in_grave = spec.gravestone or (lane_env is not None and lane_env.name.lower() == "graveyard")

            new_unit = _SimUnit(
                attack=spec.attack + (spec.heights_bonus if target_lane_idx == 0 else 0),
                health=max(1, spec.health + (spec.heights_bonus if target_lane_idx == 0 else 0)),
                amphibious=spec.amphibious,
                team_up=spec.team_up,
                double_strike=spec.double_strike,
                bullseye=spec.bullseye,
                strikethrough=spec.strikethrough,
                deadly=spec.deadly or (has_toxic_waste and "imp" in spec.tribes),
                frenzy=spec.frenzy,
                armored=spec.armored,
                overshoot=spec.overshoot,
                anti_hero=spec.anti_hero,
                splash_damage=spec.splash_damage,
                torchwood=spec.torchwood,
                pea_tribe=spec.pea_tribe,
                scaling_priority=spec.scaling_priority,
                is_newly_played=True,
                spec=spec,
            )
            if carver_count > 0 and hides_in_grave:
                new_unit.attack += carver_count
                new_unit.health += carver_count
            if lane_env is not None:
                new_unit.attack += lane_env.buff_attack
                new_unit.health += lane_env.buff_health

            fusion_idx = next(
                (i for i, u in enumerate(lane.plants) if u.spec is not None and u.spec.fusion),
                None,
            )
            fused_base: Optional[CardSpec] = None
            if fusion_idx is not None:
                fused_unit = lane.plants.pop(fusion_idx)
                fused_base = fused_unit.spec
                if fused_base is not None:
                    new_unit.attack += fused_base.fusion_buff_attack
                    new_unit.health += fused_base.fusion_buff_health
                    if fused_base.fusion_grants_amphibious:
                        new_unit.amphibious = True
                    if fused_base.fusion_frenzy:
                        new_unit.frenzy = True
                    if fused_base.fusion_overshoot > 0:
                        new_unit.overshoot = max(new_unit.overshoot, fused_base.fusion_overshoot)
                    if fused_base.fusion_destroy_enemy and lane.zombie is not None and not lane.zombie.is_gravestone:
                        lane.zombie = None

            if spec.team_up and lane.plants:
                if new_unit.attack == 0:
                    lane.plants.insert(0, new_unit)
                else:
                    lane.plants.append(new_unit)
            else:
                lane.plants.append(new_unit)

            if fused_base is not None and fused_base.fusion_bonus_attack:
                extra_opp_dmg += self._apply_bonus_attack(new_unit, lane)

            if spec.freeze_on_play and lane.zombie is not None and not lane.zombie.is_gravestone:
                lane.zombie.frozen = True
            if spec.bounce_on_play and lane.zombie is not None and not lane.zombie.is_gravestone:
                lane.zombie = None
            if spec.direct_damage > 0 and spec.kind == "zombie":
                if lane.zombie is not None and not lane.zombie.is_gravestone:
                    lane.zombie.health -= spec.direct_damage
                    if lane.zombie.health <= 0:
                        lane.zombie = None
                elif lane.zombie is None:
                    extra_opp_dmg += spec.direct_damage
            if spec.buff_attack > 0 and spec.buff_health > 0 and spec.kind == "zombie":
                # Loudmouth / Grow-Shroom style unit buffs
                other_lanes = [l for l in sim_lanes if l.lane_index != target_lane_idx and l.plants]
                if other_lanes:
                    best_ally = max((u for l in other_lanes for u in l.plants), key=lambda u: u.attack + u.health)
                    best_ally.attack += spec.buff_attack
                    best_ally.health += spec.buff_health
            return extra_opp_dmg, extra_heal

        if spec.target_type == "middle_lane_blast":
            mid = sim_lanes[2]
            if mid.zombie is not None and not mid.zombie.is_gravestone:
                mid.zombie.health -= spec.direct_damage
                if mid.zombie.health <= 0:
                    mid.zombie = None
            elif mid.zombie is None:
                extra_opp_dmg += spec.direct_damage
            return extra_opp_dmg, extra_heal

        if spec.target_type in ("zombie_target", "enemy_unit_target"):
            if lane.zombie is None or lane.zombie.is_gravestone:
                return None
            if spec.max_target_attack is not None and lane.zombie.attack > spec.max_target_attack:
                return None
            if spec.min_target_attack is not None and lane.zombie.attack < spec.min_target_attack:
                return None
            if spec.freeze_on_play:
                if lane.zombie.frozen:
                    return None
                lane.zombie.frozen = True
                return extra_opp_dmg, spec.heal_hero
            if spec.bounce_on_play:
                lane.zombie = None
                return extra_opp_dmg, spec.heal_hero
            if spec.direct_damage > 0:
                lane.zombie.health -= spec.direct_damage
                if lane.zombie.health <= 0:
                    lane.zombie = None
                return extra_opp_dmg, spec.heal_hero
            lane.zombie.attack = max(0, lane.zombie.attack - 2)
            return extra_opp_dmg, spec.heal_hero

        if spec.target_type == "gravestone_target":
            if lane.zombie is None or not lane.zombie.is_gravestone:
                return None
            lane.zombie = None
            return extra_opp_dmg, extra_heal

        if spec.target_type in ("friendly_plant_target", "friendly_unit_target"):
            if not lane.plants:
                return None
            target_p = max(lane.plants, key=lambda p: (p.attack, p.health))
            target_p.attack += spec.buff_attack
            target_p.health += spec.buff_health
            if spec.frenzy:
                target_p.frenzy = True
            if spec.deadly:
                target_p.deadly = True

            # Move to an open lane if blocked and spec allows moving (Carried Away / Smoke Bomb)
            active_lane = lane
            if spec.move_unit and lane.zombie is not None:
                max_lane = 5 if target_p.amphibious else 4
                open_lanes = [
                    sim_lanes[i]
                    for i in range(max_lane)
                    if i != target_lane_idx and not sim_lanes[i].plants and sim_lanes[i].zombie is None
                ]
                if open_lanes:
                    dest = open_lanes[0]
                    lane.plants.remove(target_p)
                    dest.plants.append(target_p)
                    active_lane = dest

            if spec.bonus_attack:
                extra_opp_dmg += self._apply_bonus_attack(target_p, active_lane)
            return extra_opp_dmg, extra_heal

        if spec.target_type == "untargeted_trick":
            if spec.name.lower() == "bad moon rising":
                friendly_count = sum(len(l.plants) for l in sim_lanes)
                if friendly_count == 0:
                    return None
                for l in sim_lanes:
                    if l.plants:
                        l.plants = [_SimUnit(attack=5, health=5, is_newly_played=True) for _ in l.plants]
                return extra_opp_dmg, extra_heal
            if spec.aoe_enemy:
                hit_any = False
                for l in sim_lanes:
                    if l.zombie is None or l.zombie.is_gravestone:
                        continue
                    if spec.max_target_attack is not None and l.zombie.attack > spec.max_target_attack:
                        continue
                    if spec.freeze_on_play and not l.zombie.frozen:
                        l.zombie.frozen = True
                        hit_any = True
                    elif spec.direct_damage > 0:
                        l.zombie.health -= spec.direct_damage
                        if l.zombie.health <= 0:
                            l.zombie = None
                        hit_any = True
                return (extra_opp_dmg, extra_heal) if hit_any else None
            if spec.team_buff:
                friendly_count = sum(len(l.plants) for l in sim_lanes)
                if friendly_count == 0 and spec.draw_cards == 0:
                    return None
                for l in sim_lanes:
                    for u in l.plants:
                        u.attack += spec.buff_attack
                        u.health += spec.buff_health
                        if spec.frenzy:
                            u.frenzy = True
                        if spec.deadly:
                            u.deadly = True
                return extra_opp_dmg, extra_heal
            if spec.bounce_on_play:
                active_z = [l for l in sim_lanes if l.zombie is not None and not l.zombie.is_gravestone]
                if not active_z:
                    return None
                worst_case_lane = min(active_z, key=lambda l: l.zombie.attack + l.zombie.health)  # type: ignore[union-attr]
                worst_case_lane.zombie = None
                return extra_opp_dmg, extra_heal
            if spec.heal_hero > 0:
                return extra_opp_dmg, spec.heal_hero
            if spec.draw_cards > 0 or spec.scaling_priority > 0:
                return extra_opp_dmg, extra_heal
            return None

        if spec.target_type == "environment_lane":
            changed = False
            if lane.plants:
                for u in lane.plants:
                    u.attack += spec.buff_attack
                    u.health += spec.buff_health
                    if spec.double_strike:
                        u.double_strike = True
                    if spec.strikethrough:
                        u.strikethrough = True
                    if spec.deadly:
                        u.deadly = True
                    if spec.frenzy:
                        u.frenzy = True
                    if spec.overshoot > 0:
                        u.overshoot = max(u.overshoot, spec.overshoot)
                changed = True
            if lane.zombie is not None and not lane.zombie.is_gravestone:
                if spec.freeze_on_play and not lane.zombie.frozen:
                    lane.zombie.frozen = True
                    changed = True
                if spec.direct_damage > 0:
                    lane.zombie.health -= spec.direct_damage
                    if lane.zombie.health <= 0:
                        lane.zombie = None
                    changed = True
            if spec.scaling_priority > 0 and target_lane_idx in (0, 1, 2, 3):
                # Medulla Nebula / Transformation Station: useful on empty or friendly lane
                return extra_opp_dmg, extra_heal
            return (extra_opp_dmg, extra_heal) if changed else None

        return None

    def _evaluate_synergy_bonus(
        self,
        *,
        obs: GameObservation,
        baseline: CombatOutcome,
        after: CombatOutcome,
        spec: CardSpec,
        target_lane: int,
        card_index: Optional[int],
    ) -> float:
        """Evaluate Fusion, Conjure aura, Gravestone, Ramp, and Tribal synergies."""
        bonus = 0.0
        is_unit_play = spec.kind in ("plant", "zombie") or spec.target_type == "zombie_lane"
        board_specs = [u.spec for l in obs.lanes for u in l.plants if u.spec is not None]
        other_hand = [
            c.spec
            for c in obs.hand
            if c.spec is not None and (card_index is None or c.index != card_index)
        ]

        # 1. Fusion worthiness when stacking onto an existing Fusion base unit
        fused_base = self._lane_fusion_base(obs.lanes[target_lane]) if target_lane >= 0 and is_unit_play else None
        conjure_aura_on_board = any(s.conjure_discount_aura for s in board_specs)
        if fused_base is not None:
            fused_obs_unit = next(
                (u for u in obs.lanes[target_lane].plants if u.spec is not None and u.spec.fusion),
                None,
            )
            if fused_base.fusion_conjure:
                bonus += 58.0 if conjure_aura_on_board else 38.0
                if (
                    fused_obs_unit is not None
                    and (fused_obs_unit.attack + fused_obs_unit.health) >= 9
                    and any(not l.plants and l.zombie is None for l in obs.lanes[:4])
                    and baseline.player_hp_end > 0
                ):
                    bonus -= 18.0
            if fused_base.fusion_bonus_attack:
                if (
                    spec.attack <= 1
                    and not after.guaranteed_lethal
                    and after.zombies_killed_value <= baseline.zombies_killed_value
                ):
                    bonus -= 25.0
                elif spec.attack >= 4:
                    bonus += 12.0
            if fused_base.fusion_grants_amphibious and target_lane == 4:
                bonus += 14.0
            if fused_base.fusion_destroy_enemy and obs.lanes[target_lane].zombie is not None:
                bonus += 15.0

        # 2. Conjure + Discount Aura (Dr. Spacetime / Captain Cucumber)
        if spec.conjures and conjure_aura_on_board:
            bonus += 18.0
        if spec.conjure_discount_aura:
            conjure_count = sum(1 for s in other_hand if s.conjures) + sum(1 for s in board_specs if s.conjures)
            bonus += 10.0 * min(3, conjure_count)

        # 3. Gravestone & Graveyard synergy
        if spec.gravestone_synergy:
            grave_hand = sum(1 for s in other_hand if s.gravestone)
            bonus += 12.0 * min(3, grave_hand)
            if spec.kind == "environment":
                has_non_grave_z = any(s.kind == "zombie" and not s.gravestone for s in other_hand)
                if has_non_grave_z or any(s.gravestone_synergy for s in board_specs):
                    bonus += 16.0
        if spec.gravestone and any(s.gravestone_synergy for s in board_specs):
            bonus += 14.0

        # 4. Environment / Medulla Nebula brain ramp
        if is_unit_play and target_lane >= 0:
            lane_env = obs.lanes[target_lane].env_spec
            if lane_env is not None and lane_env.ramp_brains > 0:
                bonus += 14.0 * lane_env.ramp_brains
                if any(s.cost >= 5 for s in other_hand):
                    bonus += 10.0

        # 5. Tribe synergy lords (Toxic Waste Imp, Imp Commander, Mustache Waxer, Podfather, etc.)
        if is_unit_play and spec.tribes:
            for bs in board_specs:
                if bs.tribe_synergy and bs.tribe_synergy in spec.tribes:
                    bonus += 14.0
        if spec.tribe_synergy:
            matches = sum(1 for s in board_specs if spec.tribe_synergy in s.tribes) + sum(
                1 for s in other_hand if spec.tribe_synergy in s.tribes
            )
            bonus += 10.0 * min(3, matches)

        # 6. Fusion base setup value
        if is_unit_play and spec.fusion:
            has_cheap_follow_up = any(
                (s.kind in ("plant", "zombie")) and s.cost <= 4 for s in other_hand
            )
            if has_cheap_follow_up or conjure_aura_on_board:
                bonus += 8.0

        return bonus

    def _score_candidate(
        self,
        *,
        obs: GameObservation,
        baseline: CombatOutcome,
        after: CombatOutcome,
        spec: CardSpec,
        target_lane: int,
        has_playable_unit: bool,
        card_index: Optional[int] = None,
    ) -> float:
        score = 0.0

        # 1. Guaranteed Lethal overrides everything
        if after.guaranteed_lethal and not baseline.guaranteed_lethal:
            return 10000.0 - max(0, target_lane) * 50.0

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

        # Penalize feeding a high-priority scaling card directly into an unbeatable enemy unit
        is_unit_play = spec.kind in ("plant", "zombie") or spec.target_type == "zombie_lane"
        if target_lane >= 0:
            lane = obs.lanes[target_lane]
        else:
            lane = LaneObservation(lane_index=2)

        if is_unit_play and target_lane >= 0:
            score += 18.0  # Tempo bonus for developing a unit
            if lane.zombie is None:
                score += 6.0
                if spec.scaling_priority >= 2:
                    score += 12.0  # Uncontested scaling lane!
                if spec.anti_hero > 0:
                    score += spec.anti_hero * 5.0
            else:
                # Check if our newly played unit dies immediately without killing the enemy unit
                incoming_hp = spec.health + (spec.heights_bonus if target_lane == 0 else 0)
                incoming_atk = spec.attack + (spec.heights_bonus if target_lane == 0 else 0)
                if (
                    not lane.zombie.frozen
                    and not lane.zombie.is_gravestone
                    and not spec.deadly
                    and not spec.gravestone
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

            # Zombie sequencing: play Headstone Carver before other Gravestones when affordable
            if (
                obs.active_side == "zombies"
                and spec.name.lower() == "headstone carver"
                and (obs.player_sun or 0) >= 3
                and any(c.is_playable and c.spec and c.spec.gravestone for c in obs.hand)
            ):
                score += 10.0

        # 6. Smart Trick / Environment Gating (avoid wasting reactive tricks for zero value)
        if spec.kind == "trick":
            if spec.name.lower() == "bad moon rising":
                friendly_units = [u for l in obs.lanes for u in l.plants]
                upgradeable = sum(1 for u in friendly_units if (u.attack + u.health) < 9)
                if len(friendly_units) >= 2 and upgradeable >= 2:
                    score += 35.0 + upgradeable * 10.0
                elif upgradeable == 0:
                    score -= 50.0
            elif spec.target_type == "middle_lane_blast":
                mid_z = obs.lanes[2].zombie
                if mid_z is not None and not mid_z.is_gravestone:
                    if mid_z.attack >= 3 or mid_z.health <= 5:
                        score += 22.0
                elif (obs.opponent_hp or 20) <= 10:
                    score += 18.0
                else:
                    score -= 10.0  # Save Precision Blast for meaningful damage/removal

            elif spec.bounce_on_play and spec.target_type == "untargeted_trick":
                # Whirlwind / Dolphinado: don't waste vs weak 1-2 drop if we have a unit to develop!
                active_z = [l.zombie for l in obs.lanes if l.zombie is not None and not l.zombie.is_gravestone]
                max_z_threat = max((z.attack + z.health for z in active_z), default=0)
                if has_playable_unit and max_z_threat <= 4:
                    score -= 35.0
                elif max_z_threat >= 6:
                    score += 20.0

            elif spec.freeze_on_play and spec.target_type in ("zombie_target", "enemy_unit_target"):
                if lane.zombie is None or lane.zombie.attack < 2:
                    score -= 20.0
                elif lane.plants:
                    score += 16.0  # Freeze + friendly trade is strong

            elif spec.target_type == "enemy_unit_target" and target_lane == -1:
                # Direct face burn (e.g. Bungee Plumber / Zombot's Wrath): save unless lethal or face pressure
                if (obs.opponent_hp or 20) <= spec.direct_damage + 2:
                    score += 40.0
                else:
                    score -= 8.0

            elif spec.team_buff:
                friendly_count = sum(len(l.plants) for l in obs.lanes)
                if friendly_count >= 2:
                    score += 12.0 * friendly_count
                elif friendly_count == 0 and spec.draw_cards == 0:
                    score -= 30.0
                if spec.draw_cards > 0 and friendly_count >= 1:
                    score += 11.0 * spec.draw_cards

            elif spec.draw_cards > 0 and spec.direct_damage == 0 and not spec.team_buff and not spec.freeze_on_play:
                if has_playable_unit:
                    # Develop board before pure draw tricks unless no unit plays exist
                    score -= 20.0
                else:
                    score += 11.0 * spec.draw_cards

            elif spec.heal_hero > 0 and spec.direct_damage == 0:
                if (obs.player_hp or 20) >= 17:
                    score -= 18.0
                else:
                    score += spec.heal_hero * 2.0

        elif spec.kind == "environment":
            if spec.scaling_priority >= 2:
                score += 10.0 if not lane.plants else 14.0
            if lane.plants and (spec.buff_attack > 0 or spec.strikethrough or spec.deadly or spec.overshoot > 0):
                score += 12.0
            elif not lane.plants and lane.zombie is None and spec.scaling_priority == 0:
                score -= 12.0

        score += self._evaluate_synergy_bonus(
            obs=obs,
            baseline=baseline,
            after=after,
            spec=spec,
            target_lane=target_lane,
            card_index=card_index,
        )
        return score

    def _is_legal_in_phase(self, obs: GameObservation, spec: CardSpec) -> bool:
        screen_val = obs.screen.value
        if screen_val == "zombie_play":
            return spec.kind == "zombie"
        if screen_val == "zombie_tricks":
            return spec.kind in ("trick", "environment")
        return True

    def choose_play(
        self,
        obs: GameObservation,
        *,
        failed_targets: Optional[set[tuple[int, int]]] = None,
        inspected_slots: Optional[set[int]] = None,
    ) -> PlannedAction:
        """Select the highest-EV legal action for the current Play / Tricks turn."""
        failed = failed_targets or set()
        inspected = inspected_slots or set()

        playable = [c for c in obs.hand if c.is_playable]
        if not playable or (obs.player_sun is not None and obs.player_sun <= 0):
            return PlannedAction(kind="END_TURN", x1=852, y1=758, reason="No playable cards or 0 Sun/Brains")

        # Inspect unidentified Tricks / Superpowers (and uncached Zombie cards) once so we know exact rules
        for card in playable:
            should_inspect = (
                card.spec is None
                and card.index not in inspected
                and (not card.is_unit_card or obs.active_side == "zombies")
            )
            if should_inspect:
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

        phase_playable_specs = [
            (_effective_spec(c), c)
            for c in playable
        ]
        if obs.active_side == "zombies":
            phase_playable_specs = [
                (replace(s, kind="zombie", target_type="zombie_lane") if s.kind == "plant" else s, c)
                for s, c in phase_playable_specs
            ]

        has_playable_unit = any(
            (s.kind in ("plant", "zombie") or s.target_type == "zombie_lane")
            and self._is_legal_in_phase(obs, s)
            for s, _ in phase_playable_specs
        )
        best_action: Optional[PlannedAction] = None
        best_score = 4.0  # Minimum positive EV threshold (prevents wasting tricks for negative value)

        for spec, card in phase_playable_specs:
            if not self._is_legal_in_phase(obs, spec):
                continue

            candidate_lanes: list[int] = []

            if spec.kind in ("plant", "zombie") or spec.target_type == "zombie_lane":
                candidate_lanes = [
                    idx for idx in range(5) if self._can_play_unit_in_lane(spec, obs.lanes[idx])
                ]
            elif spec.target_type == "middle_lane_blast":
                candidate_lanes = [2]
            elif spec.target_type in ("zombie_target", "enemy_unit_target"):
                candidate_lanes = [
                    idx
                    for idx, l in enumerate(obs.lanes)
                    if l.zombie is not None
                    and not l.zombie.is_gravestone
                    and (spec.max_target_attack is None or l.zombie.attack <= spec.max_target_attack)
                    and (spec.min_target_attack is None or l.zombie.attack >= spec.min_target_attack)
                ]
                if spec.can_target_hero:
                    candidate_lanes.append(-1)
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
                applied = self._apply_candidate_to_sim(sim, spec, lane_idx)
                if applied is None:
                    continue
                extra_opp_dmg, extra_heal = applied
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                    pre_opp_damage=extra_opp_dmg,
                    pre_player_heal=extra_heal,
                )
                score = self._score_candidate(
                    obs=obs,
                    baseline=baseline,
                    after=after,
                    spec=spec,
                    target_lane=lane_idx,
                    has_playable_unit=has_playable_unit,
                    card_index=card.index,
                )
                if score > best_score:
                    best_score = score
                    if lane_idx == -1:
                        tx, ty = OPPONENT_HERO_X, OPPONENT_HERO_Y
                        target_desc = "Opponent Hero"
                    else:
                        tx = LANE_CENTERS_X[lane_idx]
                        target_desc = f"Lane {lane_idx + 1}"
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
                        reason=f"Play {spec.name} (cost {spec.cost}) -> {target_desc} [EV={score:.1f}]",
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

        if spec.target_type == "zombie_lane":
            candidate_lanes = [idx for idx in range(5) if self._can_play_unit_in_lane(spec, obs.lanes[idx])]
            if not candidate_lanes:
                return keep_action
            best_lane = candidate_lanes[0]
            best_score = -1e9
            for lane_idx in candidate_lanes:
                sim = _clone_sim_lanes(obs.lanes)
                applied = self._apply_candidate_to_sim(sim, spec, lane_idx)
                if applied is None:
                    continue
                extra_opp_dmg, extra_heal = applied
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                    pre_opp_damage=extra_opp_dmg,
                    pre_player_heal=extra_heal,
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

        if spec.target_type in ("zombie_target", "enemy_unit_target"):
            candidate_lanes = [
                idx
                for idx, l in enumerate(obs.lanes)
                if l.zombie is not None
                and not l.zombie.is_gravestone
                and not (spec.freeze_on_play and l.zombie.frozen)
                and (spec.max_target_attack is None or l.zombie.attack <= spec.max_target_attack)
                and (spec.min_target_attack is None or l.zombie.attack >= spec.min_target_attack)
            ]
            if not candidate_lanes:
                return keep_action
            best_lane = candidate_lanes[0]
            best_score = -1e9
            for lane_idx in candidate_lanes:
                sim = _clone_sim_lanes(obs.lanes)
                applied = self._apply_candidate_to_sim(sim, spec, lane_idx)
                if applied is None:
                    continue
                extra_opp_dmg, extra_heal = applied
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                    pre_opp_damage=extra_opp_dmg,
                    pre_player_heal=extra_heal,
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
                applied = self._apply_candidate_to_sim(sim, spec, lane_idx)
                if applied is None:
                    continue
                extra_opp_dmg, extra_heal = applied
                after = simulate_combat(
                    sim,
                    player_hp=p_hp,
                    opponent_hp=opp_hp,
                    opponent_blocks_remaining=obs.opponent_blocks_remaining,
                    opponent_block_segments=obs.opponent_block_segments,
                    pre_opp_damage=extra_opp_dmg,
                    pre_player_heal=extra_heal,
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

        if spec.team_buff:
            if not any(l.plants for l in obs.lanes):
                return keep_action
            return PlannedAction(
                kind="DRAG",
                x1=card_x,
                y1=card_y,
                x2=500,
                y2=300,
                reason=f"Play Superpower '{spec.name}' (team buff)",
            )

        if spec.heal_hero > 0 and p_hp > 16 and spec.draw_cards == 0 and spec.direct_damage == 0:
            return keep_action

        if spec.draw_cards > 0 or spec.direct_damage > 0 or spec.heal_hero > 0:
            return PlannedAction(
                kind="DRAG",
                x1=card_x,
                y1=card_y,
                x2=500,
                y2=300,
                reason=f"Play Superpower '{spec.name}' (free value)",
            )

        return keep_action
