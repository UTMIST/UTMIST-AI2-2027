from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING

import pymunk

from ai2.game.physics.capsule import move_data_to_world
from ai2.game.physics.kinematics import move_toward

if TYPE_CHECKING:
    from collections.abc import Callable

    from ai2.game.combat.combatant import Combatant
    from ai2.game.combat.frame_changes import CastFrameChanges, DealtPositionTarget, HitPosSetXY, VelocityXY
    from ai2.game.combat.hit_log import HitLog


def _replace(_current: float, value: float) -> float:
    return value


class FrameChangeApplier:
    """Applies the per-frame velocity, position and hurtbox changes a cast's data asks for."""

    def __init__(self, caster: Combatant, hits: HitLog) -> None:
        self._caster = caster
        self._hits = hits

    def apply(
        self,
        changes: CastFrameChanges | None,
        enable_floor_drag: bool,
        position_target: DealtPositionTarget | None,
        target_all_hit_agents: bool,
    ) -> None:
        body = self._caster.body
        if enable_floor_drag:
            vel_x = move_toward(body.velocity.x, 0, self._caster.in_air_ease)
            body.velocity = pymunk.Vec2d(vel_x, body.velocity.y)

        if changes is None:
            return

        facing = int(self._caster.facing)
        self._pull_hit_agents_to_target(position_target, target_all_hit_agents, facing)
        self._change_caster_velocity(changes, facing)
        self._change_hit_agents(changes, facing)

    def _change_caster_velocity(self, changes: CastFrameChanges, facing: int) -> None:
        body = self._caster.body
        velocity_set = changes.caster_velocity_set
        if velocity_set is not None and velocity_set.active:
            angle_rad = math.radians(velocity_set.direction_deg)
            vel = (
                math.cos(angle_rad) * velocity_set.magnitude,
                -math.sin(angle_rad) * velocity_set.magnitude,
            )
            body.velocity = pymunk.Vec2d(vel[0] * facing, vel[1])

        damp = changes.caster_velocity_damp_xy
        if damp is not None:
            vx, vy = body.velocity
            if damp.active_x:
                vx *= damp.damp_x
            if damp.active_y:
                vy *= damp.damp_y
            body.velocity = pymunk.Vec2d(vx, vy)

        if changes.caster_velocity_set_xy is not None:
            self._change_velocity(body, changes.caster_velocity_set_xy, _replace, facing)
        if changes.caster_velocity_add_xy is not None:
            self._change_velocity(body, changes.caster_velocity_add_xy, operator.add, facing)

    def _change_hit_agents(self, changes: CastFrameChanges, facing: int) -> None:
        if changes.hit_velocity_set_xy is not None:
            for agent in self._hits.agents:
                self._change_velocity(agent.body, changes.hit_velocity_set_xy, _replace, facing)
        if changes.hit_velocity_add_xy is not None:
            for agent in self._hits.agents:
                self._change_velocity(agent.body, changes.hit_velocity_add_xy, operator.add, facing)
        if changes.hit_pos_set_xy is not None:
            self._teleport_hit_agents(changes.hit_pos_set_xy, facing)

    def _pull_hit_agents_to_target(
        self, target: DealtPositionTarget | None, target_all_hit_agents: bool, facing: int
    ) -> None:
        if target is None:
            return
        offset = move_data_to_world(target.x_offset, target.y_offset)
        target_x, target_y = offset[0] * facing, offset[1]
        mult = target.mult
        caster_pos = self._caster.body.position
        if target_all_hit_agents:
            agents = self._hits.agents
        elif self._hits.first is not None:
            agents = (self._hits.first,)
        else:
            return
        for agent in agents:
            agent_pos = agent.body.position
            agent.set_position_target_vel(
                (
                    mult * (caster_pos[0] + target_x - agent_pos[0]),
                    mult * (caster_pos[1] + target_y - agent_pos[1]),
                )
            )

    @staticmethod
    def _change_velocity(
        body: pymunk.Body, change: VelocityXY, combine: Callable[[float, float], float], facing: int
    ) -> None:
        vx, vy = body.velocity
        if change.active_x:
            vx = combine(vx, change.magnitude_x * facing)
        if change.active_y:
            vy = combine(vy, change.magnitude_y)
        body.velocity = pymunk.Vec2d(vx, vy)

    def _teleport_hit_agents(self, change: HitPosSetXY, facing: int) -> None:
        offset = move_data_to_world(change.position_x, change.position_y)
        target_x, target_y = offset[0] * facing, offset[1]
        caster_pos = self._caster.body.position
        for agent in self._hits.agents:
            px, py = agent.body.position
            if change.active_x:
                px = caster_pos[0] + target_x
            if change.active_y:
                py = caster_pos[1] + target_y
            agent.body.position = pymunk.Vec2d(px, py)
