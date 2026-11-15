def move_toward(current: float, target: float, delta: float) -> float:
    """Move `current` toward `target` by `delta` without overshooting; a negative `delta` moves away."""
    if current == target:
        return target

    diff = target - current
    direction = diff / abs(diff)

    if delta >= 0:
        candidate = current + delta * direction
        if direction > 0:
            return min(candidate, target)
        return max(candidate, target)
    return current - abs(delta) * direction
