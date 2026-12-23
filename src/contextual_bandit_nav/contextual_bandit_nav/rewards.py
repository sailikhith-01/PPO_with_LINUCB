from .config import ACTIONS


def calculate_reward(front, left, right, action_taken, actions=ACTIONS):
    """Computes reward from sanitized (pre-dropout) sector distances."""
    linear_x, angular_z = actions[action_taken]
    min_side = min(left, right)

    # True frontal obstacle / near-collision
    if front < 0.22:
        return -10.0

    # Front is fairly open, but a pillar/wall is close on one side
    if front >= 0.60 and min_side < 0.35:
        return 0.5 if abs(angular_z) > 0.2 else -0.5

    # Tighter overall corridor
    if min(front, min_side) < 0.35:
        return 1.0 if abs(angular_z) > 0.2 else -1.5

    # Safe open space: reward forward progress
    return linear_x * 10.0