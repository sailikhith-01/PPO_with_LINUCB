from .config import (
    ACTIONS,
    COLLISION_FRONT_DIST,
    COLLISION_PENALTY,
    CORRIDOR_STRAIGHT_PENALTY,
    CORRIDOR_TURN_REWARD,
    ESCAPE_ARM_INDEX,
    ESCAPE_ARM_REWARD,
    FORWARD_REWARD_SCALE,
    OPEN_FRONT_THRESHOLD,
    SIDE_CLEARANCE_THRESHOLD,
    SIDE_STRAIGHT_PENALTY,
    SIDE_TURN_REWARD,
    TIGHT_SIDE_THRESHOLD,
    TURN_ANGULAR_THRESHOLD,
    WALL_HUG_PENALTY,
)


def calculate_reward(
    front, left, right, action_taken, actions=ACTIONS, post_obstacle=False
):
    linear_x, angular_z = actions[action_taken]
    min_side = min(left, right)
    is_turning = abs(angular_z) > TURN_ANGULAR_THRESHOLD

    if front < COLLISION_FRONT_DIST:
        return COLLISION_PENALTY

    # Right after an obstacle, reward smart recovery instead of slamming Arm 0
    if post_obstacle:
        if action_taken == ESCAPE_ARM_INDEX:
            return -0.5 if front < 0.35 else -2.5
        if action_taken in (2, 3):  # Left or Right turn toward more clearance
            better_side = left if action_taken == 2 else right
            worse_side = right if action_taken == 2 else left
            return 1.8 if better_side > worse_side + 0.08 else 0.8
        if action_taken == 1:  # Slow Forward to probe out of clutter
            return 1.2 if front >= 0.45 else 0.2
        if action_taken == 0:  # Fast Forward right after obstacle is risky
            return -1.5 if front < 0.85 else 0.6

    if action_taken == ESCAPE_ARM_INDEX:
        return ESCAPE_ARM_REWARD

    if min_side < TIGHT_SIDE_THRESHOLD:
        return WALL_HUG_PENALTY if not is_turning else WALL_HUG_PENALTY * 0.5

    if front >= OPEN_FRONT_THRESHOLD and min_side < SIDE_CLEARANCE_THRESHOLD:
        return SIDE_TURN_REWARD if is_turning else SIDE_STRAIGHT_PENALTY

    if min(front, min_side) < SIDE_CLEARANCE_THRESHOLD:
        return CORRIDOR_TURN_REWARD if is_turning else CORRIDOR_STRAIGHT_PENALTY

    return linear_x * FORWARD_REWARD_SCALE