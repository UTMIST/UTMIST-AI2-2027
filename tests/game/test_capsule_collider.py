import pymunk

from ai2.game.physics import CapsuleCollider


def _circle(x: float, y: float, diameter: float) -> CapsuleCollider:
    return CapsuleCollider(center=(x, y), width=diameter, height=diameter)


def _tall_capsule(x: float, y: float) -> CapsuleCollider:
    return CapsuleCollider(center=(x, y), width=2, height=10)


def test_circles_overlap_when_closer_than_their_radii_sum() -> None:
    assert _circle(0, 0, 4).intersects(_circle(2.5, 0, 2))
    assert not _circle(0, 0, 4).intersects(_circle(4, 0, 2))


def test_capsules_overlap_through_their_bodies() -> None:
    assert _tall_capsule(0, 0).intersects(_tall_capsule(1, 0))
    assert not _tall_capsule(0, 0).intersects(_tall_capsule(10, 0))


def test_circle_touches_a_capsule_body_but_not_beyond_its_caps() -> None:
    assert _tall_capsule(0, 0).intersects(_circle(1.5, 0, 2))
    assert not _tall_capsule(0, 0).intersects(_circle(3, 0, 2))


def test_moving_a_circle_to_a_pymunk_vector_recomputes_the_overlap() -> None:
    circle = _circle(0, 0, 4)
    other = _circle(10, 0, 4)
    assert not circle.intersects(other)

    circle.move_to(pymunk.Vec2d(8, 0))

    assert circle.intersects(other)
