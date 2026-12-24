import os

# Actions: (linear_x, angular_z)
ACTIONS = [
    (0.22, 0.0),    # Arm 0: Fast Forward
    (0.10, 0.0),    # Arm 1: Slow Forward
    (0.05, 0.85),   # Arm 2: Turn Left
    (0.05, -0.85),  # Arm 3: Turn Right
    (-0.12, 0.65),  # Arm 4: Reverse + Pivot (wall escape)
]

N_ARMS = len(ACTIONS)
N_FEATURES = 4  # [bias, front_dist, left_dist, right_dist]

# LiDAR & normalization settings
MAX_RANGE = 3.5
MIN_RANGE = 0.05
FRONT_SECTOR_WIDTH = 30
SIDE_SECTOR_INNER = 30
SIDE_SECTOR_OUTER = 110
SECTOR_PERCENTILE = 10.0

# Safety override
ESCAPE_ARM_INDEX = 4
SAFETY_OVERRIDE_FRONT_DIST = 0.24

# Post-obstacle / recovery behavior
OBSTACLE_TRIGGER_DIST = 0.45       # Entering "just encountered an obstacle" state
ESCAPE_HOLD_STEPS = 4              # Minimum ticks to hold reverse/pivot after override
POST_ESCAPE_COOLDOWN_STEPS = 6     # Window where LinUCB is evaluated in recovery mode
WALL_LOOP_PENALTY_STREAK = 25      # Penalize repetitive single-arm / wall-edge streaks

# Keep LinUCB from going 100% greedy forever
MIN_ALPHA = 0.35
ALPHA_DECAY = 0.9995               # Or keep fixed if doing ablations

# LinUCB hyperparameters
DEFAULT_ALPHA = 1.6

# Reward & clearance thresholds
COLLISION_FRONT_DIST = 0.22
OPEN_FRONT_THRESHOLD = 0.60
SIDE_CLEARANCE_THRESHOLD = 0.35
TIGHT_SIDE_THRESHOLD = 0.26
TURN_ANGULAR_THRESHOLD = 0.20

# Reward weights
COLLISION_PENALTY = -10.0
ESCAPE_ARM_REWARD = -2.0
WALL_HUG_PENALTY = -1.2
SIDE_TURN_REWARD = 0.20
SIDE_STRAIGHT_PENALTY = -0.5
CORRIDOR_TURN_REWARD = 0.25
CORRIDOR_STRAIGHT_PENALTY = -1.5
FORWARD_REWARD_SCALE = 10.0

# Default sensor noise injection (for ablations)
DEFAULT_NOISE_STD = 0.03
DEFAULT_DROPOUT_PROB = 0.02

# Paths
WS_DIR = os.path.expanduser('~/ros2_ws')
LOG_DIR = os.path.join(WS_DIR, 'logs')
MODEL_DIR = os.path.join(WS_DIR, 'models')
CSV_FILENAME = 'bandit_data.csv'
MODEL_FILENAME = 'bandit_model.pkl'