from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import pymunk

from ai2.game.combat.cast import ASSET_FRAMES_PER_ENGINE_FRAME, Cast, CastSpec
from ai2.game.combat.frame_effects import FrameChangeApplier
from ai2.game.physics.capsule import CapsuleCollider, move_data_to_world
from ai2.game.physics.kinematics import move_toward

if TYPE_CHECKING:
    from ai2.game.combat.combatant import Combatant
    from ai2.game.combat.frame_changes import CastFrameChanges, DealtPositionTarget, JsonDict
    from ai2.game.combat.hit_log import HitLog
    from ai2.game.combat.hitbox import CheckPoint, Hitbox

NO_POWER = -1
# Authored recovery durations are scaled by this factor to get engine frames.
RECOVERY_FRAME_DIVISOR = 1.426
# World height of a collision check point above which the move counts as having touched the ground.
GROUND_CONTACT_Y = 1.54

type Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class PowerSpec:
    """Parsed, immutable description of one power; the gravity-disabling keys of the move data are ignored."""

    casts: tuple[CastSpec, ...]
    power_id: int
    fixed_recovery: int
    recovery: int
    min_charge: int
    stun_time: int
    hit_angle_deg: float
    is_charge: bool
    damage_over_life_of_hitbox: bool
    target_all_hit_agents: bool
    transition_on_instant_hit: bool
    on_hit_velocity_set_active: bool
    allow_left_right_mobility: bool
    on_hit_velocity_set_magnitude: float
    on_hit_velocity_set_direction_deg: float
    hit_all_hit_agents: bool
    enable_floor_drag: bool
    on_hit_next_power_index: int
    on_miss_next_power_index: int
    on_ground_next_power_index: int

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        def frames(key: str) -> int:
            return data.get(key, 0) // ASSET_FRAMES_PER_ENGINE_FRAME

        return cls(
            casts=tuple(CastSpec.from_json(cast) for cast in data["casts"]),
            power_id=data.get("powerID", -1),
            fixed_recovery=frames("fixedRecovery"),
            recovery=frames("recovery"),
            min_charge=frames("minCharge"),
            stun_time=frames("stunTime"),
            hit_angle_deg=data.get("hitAngleDeg", 0.0),
            is_charge=data.get("isCharge", False),
            damage_over_life_of_hitbox=data.get("damageOverLifeOfHitbox", False),
            target_all_hit_agents=data.get("targetAllHitAgents", False),
            transition_on_instant_hit=data.get("transitionOnInstantHit", False),
            on_hit_velocity_set_active=data.get("onHitVelocitySetActive", False),
            allow_left_right_mobility=data.get("allowLeftRightMobility", False),
            on_hit_velocity_set_magnitude=data.get("onHitVelocitySetMagnitude", 0.0),
            on_hit_velocity_set_direction_deg=data.get("onHitVelocitySetDirectionDeg", 0.0),
            hit_all_hit_agents=data.get("hitAllHitAgents", False),
            enable_floor_drag=data.get("enableFloorDrag", False),
            on_hit_next_power_index=data.get("onHitNextPowerIndex", NO_POWER),
            on_miss_next_power_index=data.get("onMissNextPowerIndex", NO_POWER),
            on_ground_next_power_index=data.get("onGroundNextPowerIndex", NO_POWER),
        )

    @property
    def last_power(self) -> bool:
        return self.on_hit_next_power_index == NO_POWER and self.on_miss_next_power_index == NO_POWER

    @property
    def recovery_frames(self) -> int:
        return self.fixed_recovery + math.floor(self.recovery / RECOVERY_FRAME_DIVISOR)


@dataclass(frozen=True, slots=True)
class _Strike:
    """What one frame of a cast deals to anything it hits."""

    cast_spec: CastSpec
    cast_damage: float
    damage_to_deal: float
    hit_vector: Vec3


def _index_if_set(index: int) -> int | None:
    return index if index != NO_POWER else None


class Power:
    """A power being played: its spec plus per-run state (current cast, hits, recovery progress)."""

    def __init__(self, spec: PowerSpec, caster: Combatant, hits: HitLog) -> None:
        self._spec = spec
        self._caster = caster
        self._hits = hits
        self._effects = FrameChangeApplier(caster, hits)
        self._casts = [Cast(cast) for cast in spec.casts]
        self._cast_idx = 0
        self._total_frame_count = 0
        self._frames_into_recovery = 0
        self._hit_anyone = False
        # Where the current frame's change pulls hit agents to, if it has one.
        self._dealt_position_target: DealtPositionTarget | None = None
        self._agents_hit_this_power: list[Combatant] = []
        self._is_switching_casts = True

    @property
    def power_id(self) -> int:
        return self._spec.power_id

    @property
    def in_startup(self) -> bool:
        """Whether the current cast has not started its attack yet."""
        return self._casts[self._cast_idx].in_startup

    def do_power(
        self, holding_key: bool, is_holding_move_type: bool, direction: float
    ) -> tuple[bool, int | None]:
        """Advance one frame; returns (move finished, index of the power to switch to or None)."""
        spec = self._spec
        done = False
        next_power = None

        if self._charge_released(holding_key):
            next_power = _index_if_set(spec.on_miss_next_power_index)
        else:
            done, next_power = self._play_cast_frame(is_holding_move_type, direction)

        self._total_frame_count += 1
        return done, next_power

    def _charge_released(self, holding_key: bool) -> bool:
        spec = self._spec
        is_past_min_charge = self._total_frame_count > spec.min_charge
        is_past_max_charge = self._total_frame_count > spec.casts[-1].startup_frames
        return spec.is_charge and ((not holding_key and is_past_min_charge) or is_past_max_charge)

    def _play_cast_frame(self, is_holding_move_type: bool, direction: float) -> tuple[bool, int | None]:
        spec = self._spec
        caster = self._caster
        current_cast = self._casts[self._cast_idx]
        cast_spec = current_cast.spec
        changes = current_cast.get_frame_changes(current_cast.frame_idx)
        hit_vector = self._update_hit_vector(changes, cast_spec)

        in_startup = current_cast.in_startup
        is_in_attack_frames = current_cast.frame_idx < (cast_spec.startup_frames + cast_spec.attack_frames)
        in_attack = (not in_startup) and (is_in_attack_frames or cast_spec.must_be_held)

        cast_damage = cast_spec.base_damage
        if spec.damage_over_life_of_hitbox and cast_spec.attack_frames != 0:
            damage_to_deal = cast_damage / cast_spec.attack_frames
        else:
            damage_to_deal = cast_damage

        strike = _Strike(cast_spec, cast_damage, damage_to_deal, hit_vector)
        if spec.hit_all_hit_agents:
            self._hit_all_agents(strike)

        if spec.allow_left_right_mobility:
            vx = move_toward(caster.body.velocity.x, direction * caster.move_speed, caster.in_air_ease)
            caster.body.velocity = pymunk.Vec2d(vx, caster.body.velocity.y)
        self._effects.apply(
            changes, spec.enable_floor_drag, self._dealt_position_target, spec.target_all_hit_agents
        )

        done = False
        next_power = None
        transitioning_to_next_power = False
        if in_startup:
            caster.clear_hitboxes_to_draw()
        elif in_attack:
            transitioning_to_next_power, next_power = self._play_attack_frame(strike, is_holding_move_type)

        current_cast.advance()

        in_recovery = (not transitioning_to_next_power) and (not in_attack) and (not in_startup)
        if in_recovery:
            caster.clear_hitboxes_to_draw()
            if self._cast_idx == len(self._casts) - 1:
                done, next_power = self._advance_recovery()
            else:
                self._cast_idx += 1
                self._is_switching_casts = True
        return done, next_power

    def _update_hit_vector(self, changes: CastFrameChanges | None, cast_spec: CastSpec) -> Vec3:
        target = changes.dealt_position_target if changes is not None else None
        if target is not None and target.active:
            self._dealt_position_target = target
            return (0.0, 0.0, 0.0)

        self._dealt_position_target = None
        hit_angle_deg = (
            cast_spec.hit_angle_deg if cast_spec.hit_angle_deg != 0.0 else self._spec.hit_angle_deg
        )
        return (
            math.cos(math.radians(hit_angle_deg)) * int(self._caster.facing),
            -math.sin(math.radians(hit_angle_deg)),
            0.0,
        )

    @staticmethod
    def _force_magnitude(cast_spec: CastSpec, hit_agent: Combatant, cast_damage: float) -> float:
        total_damage = hit_agent.damage + cast_damage
        return cast_spec.fixed_force + cast_spec.variable_force * (
            total_damage / 70 + (total_damage**2) / 12000
        )

    def _hit_all_agents(self, strike: _Strike) -> None:
        for hit_agent in self._hits.agents:
            if not hit_agent.is_vulnerable():
                continue
            if hit_agent in self._agents_hit_this_power:
                continue

            self._agents_hit_this_power.append(hit_agent)
            force_magnitude = self._force_magnitude(strike.cast_spec, hit_agent, strike.cast_damage)
            hit_agent.apply_damage(
                strike.damage_to_deal,
                self._spec.stun_time,
                (strike.hit_vector[0] * force_magnitude, strike.hit_vector[1] * force_magnitude),
            )

    def _play_attack_frame(self, strike: _Strike, is_holding_move_type: bool) -> tuple[bool, int | None]:
        """Run the attack-phase checks; returns (transitioning, index of the next power)."""
        spec = self._spec
        cast_spec = strike.cast_spec
        self._caster.show_hitboxes(cast_spec.hitboxes)

        collided = False
        if self._is_switching_casts:
            self._is_switching_casts = False
        elif cast_spec.collision_check_points:
            # Only the last check point decides whether the move touched the ground.
            collided = self._world_position(cast_spec.collision_check_points[-1])[1] > GROUND_CONTACT_Y

        transitioning = False
        next_power = None
        if cast_spec.must_be_held and not is_holding_move_type:
            transitioning = True
            next_power = _index_if_set(spec.on_miss_next_power_index)
        if collided:
            transitioning = True
            if spec.on_ground_next_power_index != NO_POWER:
                next_power = spec.on_ground_next_power_index
            elif spec.on_miss_next_power_index != NO_POWER:
                next_power = spec.on_miss_next_power_index

        hitbox_hit = self._apply_hitbox_hits(strike)

        if hitbox_hit and spec.transition_on_instant_hit:
            after_hit = self._next_after_hit()
            if after_hit is not None:
                next_power = after_hit
        if self._cast_idx == len(self._casts) - 1 and spec.last_power:
            self._frames_into_recovery += 1
        return transitioning, next_power

    def _world_position(self, offset_data: CheckPoint | Hitbox) -> tuple[float, float]:
        offset = move_data_to_world(offset_data.x_offset, offset_data.y_offset)
        position = self._caster.body.position
        return position[0] + offset[0] * int(self._caster.facing), position[1] + offset[1]

    def _apply_hitbox_hits(self, strike: _Strike) -> bool:
        spec = self._spec
        caster = self._caster
        opponent = caster.opponent
        hitbox_hit = False
        damaged_this_frame = False
        cast_spec = strike.cast_spec
        damage_to_deal = strike.damage_to_deal
        hit_vector = strike.hit_vector
        for hitbox in cast_spec.hitboxes:
            hitbox_pos = self._world_position(hitbox)
            hitbox_size = move_data_to_world(hitbox.width, hitbox.height)
            hitbox_collider = CapsuleCollider(center=hitbox_pos, width=hitbox_size[0], height=hitbox_size[1])
            intersects = opponent.hurtbox_collider.intersects(hitbox_collider)
            if not (intersects and opponent.is_vulnerable()):
                continue

            hitbox_hit = True
            if not self._hit_anyone and spec.on_hit_velocity_set_active:
                angle = math.radians(spec.on_hit_velocity_set_direction_deg)
                # The y component omits the magnitude and the sign: upstream behaviour the golden replay
                # depends on.
                caster.body.velocity = pymunk.Vec2d(
                    math.cos(angle) * spec.on_hit_velocity_set_magnitude, math.sin(angle)
                )
            self._hit_anyone = True
            force_magnitude = self._force_magnitude(strike.cast_spec, opponent, strike.cast_damage)
            if not damaged_this_frame:
                if spec.damage_over_life_of_hitbox:
                    per_frame_force = force_magnitude / cast_spec.attack_frames
                    opponent.apply_damage(
                        damage_to_deal,
                        spec.stun_time,
                        (hit_vector[0] * per_frame_force, hit_vector[1] * per_frame_force),
                    )
                damaged_this_frame = True
            if opponent not in self._agents_hit_this_power:
                if not spec.damage_over_life_of_hitbox:
                    opponent.apply_damage(
                        damage_to_deal,
                        spec.stun_time,
                        (hit_vector[0] * force_magnitude, hit_vector[1] * force_magnitude),
                    )
                self._agents_hit_this_power.append(opponent)
            self._hits.register(opponent)
        return hitbox_hit

    def _next_after_hit(self) -> int | None:
        spec = self._spec
        if spec.on_hit_next_power_index != NO_POWER:
            return spec.on_hit_next_power_index
        return _index_if_set(spec.on_miss_next_power_index)

    def _advance_recovery(self) -> tuple[bool, int | None]:
        """Recovery of the final cast: count frames, then finish or choose the next power."""
        if self._frames_into_recovery < self._spec.recovery_frames:
            self._frames_into_recovery += 1
            return False, None
        if self._spec.last_power:
            return True, None
        if self._hit_anyone:
            return False, self._next_after_hit()
        return False, _index_if_set(self._spec.on_miss_next_power_index)
