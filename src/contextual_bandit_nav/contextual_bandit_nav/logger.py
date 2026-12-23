import csv
import os


class TelemetryLogger:
    """Appends per-step navigation and reward telemetry to CSV."""

    HEADERS = [
        'step', 'front_dist', 'left_dist', 'right_dist',
        'action', 'reward', 'cumulative_reward',
    ]

    def __init__(self, csv_path):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode='w', newline='') as f:
                csv.writer(f).writerow(self.HEADERS)

    def log_step(self, step, front, left, right, action, reward, cumulative_reward):
        with open(self.csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                step,
                round(front, 3),
                round(left, 3),
                round(right, 3),
                action,
                round(reward, 3),
                round(cumulative_reward, 3),
            ])