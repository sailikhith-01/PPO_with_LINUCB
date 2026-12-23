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

# LinUCB hyperparameters
DEFAULT_ALPHA = 1.3

# Default sensor noise injection (for ablations)
DEFAULT_NOISE_STD = 0.03
DEFAULT_DROPOUT_PROB = 0.02

# Paths
WS_DIR = os.path.expanduser('~/ros2_ws')
LOG_DIR = os.path.join(WS_DIR, 'logs')
MODEL_DIR = os.path.join(WS_DIR, 'models')
CSV_FILENAME = 'bandit_data.csv'
MODEL_FILENAME = 'bandit_model.pkl'