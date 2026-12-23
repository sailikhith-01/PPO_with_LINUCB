#!/usr/bin/env python3
import csv
import math
import os
import pickle
import numpy as np

import rclpy #ROS Client Library for PYthon
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TwistStamped


class ContextualBanditNav(Node):
    def __init__(self):
        super().__init__('contextual_bandit_nav')

        # ROS 2 Publishers & Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10
        )
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        # Actions: (linear_x, angular_z)
        self.actions = [
            (0.22, 0.0),    # Arm 0: Fast Forward
            (0.10, 0.0),    # Arm 1: Slow Forward
            (0.05, 0.85),   # Arm 2: Turn Left
            (0.05, -0.85),  # Arm 3: Turn Right
            (-0.12, 0.65),  # Arm 4: Reverse + Pivot (wall escape)
        ]
        self.n_arms = len(self.actions)
        self.n_features = 4  # [bias, front_dist, left_dist, right_dist]

        # LinUCB Hyperparameters
        self.alpha = 1.3

        # Paths for CSV Logs & Model Saving
        self.ws_dir = os.path.expanduser('~/ros2_ws')
        self.log_dir = os.path.join(self.ws_dir, 'logs')
        self.model_dir = os.path.join(self.ws_dir, 'models')
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        self.csv_path = os.path.join(self.log_dir, 'bandit_data.csv')
        self.model_path = os.path.join(self.model_dir, 'bandit_model.pkl')

        # Initialize or Load LinUCB matrices (A and b for each arm)
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                saved = pickle.load(f)
                self.A = saved['A']
                self.b = saved['b']
            self.get_logger().info(f'Loaded existing model from {self.model_path}')
        else:
            self.A = [np.identity(self.n_features) for _ in range(self.n_arms)]
            self.b = [np.zeros((self.n_features, 1)) for _ in range(self.n_arms)]
            self.get_logger().info('Initialized new LinUCB model.')

        # Initialize CSV log file
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'step', 'front_dist', 'left_dist', 'right_dist',
                    'action', 'reward', 'cumulative_reward'
                ])

        # Tracking variables for online learning loop
        self.prev_context = None
        self.prev_action = None
        self.step_count = 0
        self.cumulative_reward = 0.0

        # Noise Injection Config
        self.noise_std = 0.0       # Gaussian noise std (meters)
        self.dropout_prob = 0.0    # 2% chance of false/invalid reading

        self.get_logger().info('Contextual Bandit Navigation Node Started (TwistStamped)!')

    def sanitize_ranges(self, ranges):
        cleaned = []
        for r in ranges:
            if math.isnan(r) or math.isinf(r):
                cleaned.append(3.5)
            else:
                cleaned.append(float(np.clip(r, 0.05, 3.5)))
        return cleaned

    def add_sensor_noise(self, ranges):
        """Injects realistic sensor noise and false values into LiDAR scan."""
        noisy = []
        for r in ranges:
            if np.random.rand() < self.dropout_prob:
                noisy.append(float(np.random.choice([0.05, 3.5])))
            else:
                val = r + np.random.normal(0.0, self.noise_std)
                noisy.append(float(np.clip(val, 0.05, 3.5)))
        return noisy

    def extract_sectors(self, ranges):
        """Extracts normalized [bias, front, left, right] vector + sector distances."""
        n = len(ranges)
        if n == 0:
            return np.array([[1.0], [1.0], [1.0], [1.0]]), 3.5, 3.5, 3.5

        front_idx = list(range(0, min(30, n))) + list(range(max(0, n - 30), n))
        left_idx = list(range(min(30, n), min(110, n)))
        right_idx = list(range(max(0, n - 110), max(0, n - 30)))

        def sector_dist(idxs):
            vals = [ranges[i] for i in idxs if i < n]
            if not vals:
                return 3.5
            return float(np.percentile(vals, 10))

        front = sector_dist(front_idx)
        left = sector_dist(left_idx)
        right = sector_dist(right_idx)

        x = np.array([
            [1.0],
            [front / 3.5],
            [left / 3.5],
            [right / 3.5],
        ])
        return x, front, left, right

    def choose_action(self, x):
        """LinUCB action selection."""
        p_values = []
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            ucb = float((theta.T @ x) + self.alpha * np.sqrt(x.T @ A_inv @ x))
            p_values.append(ucb)
        return int(np.argmax(p_values))

    def calculate_reward(self, front, left, right, action_taken):
        """Computes reward from sanitized (pre-dropout) sector distances."""
        linear_x, angular_z = self.actions[action_taken]
        min_side = min(left, right)

        # True frontal obstacle / near-collision
        if front < 0.22:
            return -10.0

        # Front is fairly open, but a pillar/wall is close on one side
        if front >= 0.60 and min_side < 0.35:
            if abs(angular_z) > 0.2:
                return 0.5
            return -0.5

        # Tighter overall corridor
        if min(front, min_side) < 0.35:
            return 1.0 if abs(angular_z) > 0.2 else -1.5

        # Safe open space: reward forward progress
        return linear_x * 10.0

    def update_model(self, action, x, reward):
        """Online update of LinUCB matrices."""
        self.A[action] += x @ x.T
        self.b[action] += reward * x

    def log_to_csv(self, front, left, right, action, reward):
        with open(self.csv_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                self.step_count, round(front, 3), round(left, 3),
                round(right, 3), action, round(reward, 3),
                round(self.cumulative_reward, 3)
            ])

    def save_model(self):
        with open(self.model_path, 'wb') as f:
            pickle.dump({'A': self.A, 'b': self.b}, f)
        self.get_logger().info(f'Saved trained model to {self.model_path}')

    def publish_cmd(self, linear_x, angular_z):
        if not rclpy.ok():
            return
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(linear_x)
        msg.twist.angular.z = float(angular_z)
        try:
            self.cmd_pub.publish(msg)
        except Exception:
            pass

    def scan_callback(self, msg):
        clean_ranges = self.sanitize_ranges(msg.ranges)
        _, clean_front, clean_left, clean_right = self.extract_sectors(clean_ranges)

        noisy_ranges = self.add_sensor_noise(clean_ranges)
        context, front, left, right = self.extract_sectors(noisy_ranges)
        
        if self.prev_context is not None and self.prev_action is not None:
            reward = self.calculate_reward(
                clean_front, clean_left, clean_right, self.prev_action
            )
            self.update_model(self.prev_action, self.prev_context, reward)

            self.step_count += 1
            self.cumulative_reward += reward
            self.log_to_csv(front, left, right, self.prev_action, reward)

            if self.step_count % 20 == 0:
                self.get_logger().info(
                    f'Step {self.step_count} | Front: {front:.2f}m | '
                    f'Action: {self.prev_action} | Reward: {reward:.2f} | '
                    f'Total: {self.cumulative_reward:.2f}'
                )
        
        # Safety override if pinned against a wall/obstacle
        if clean_front < 0.24:
            action = 4  # Reverse + Pivot escape arm
            lin_x, ang_z = self.actions[action]
            self.publish_cmd(lin_x, ang_z)
            # Still record a negative update on the previous action if it drove into the wall
            self.prev_context = None
            self.prev_action = None
            return

        action = self.choose_action(context)
        lin_x, ang_z = self.actions[action]
        self.publish_cmd(lin_x, ang_z)

        self.prev_context = context
        self.prev_action = action

    def stop_robot(self):
        self.publish_cmd(0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = ContextualBanditNav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down node...')
    finally:
        try:
            if rclpy.ok():
                node.stop_robot()
        except Exception:
            pass
        node.save_model()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
