#!/usr/bin/env python3
import csv
import math
import os
import pickle
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


class ContextualBanditNav(Node):
    def __init__(self):
        super().__init__('contextual_bandit_nav')

        # ROS 2 Publishers & Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10
        )
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Actions: (linear_x, angular_z)
        self.actions = [
            (0.22, 0.0),   # Arm 0: Fast Forward
            (0.10, 0.0),   # Arm 1: Slow Forward
            (0.08, 0.6),   # Arm 2: Turn Left
            (0.08, -0.6),  # Arm 3: Turn Right
        ]
        self.n_arms = len(self.actions)
        self.n_features = 4  # [bias, front_dist, left_dist, right_dist]

        # LinUCB Hyperparameters
        self.alpha = 0.5  # Exploration parameter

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
        self.noise_std = 0.05       # Gaussian noise standard deviation (meters)
        self.dropout_prob = 0.05    # 5% chance of false/invalid reading

        self.get_logger().info('Contextual Bandit Navigation Node Started!')

    def add_sensor_noise(self, ranges):
        """Injects realistic sensor noise and false values into LiDAR scan."""
        noisy = []
        for r in ranges:
            if math.isnan(r) or math.isinf(r):
                noisy.append(3.5)
                continue

            # Random dropout / false value
            if np.random.rand() < self.dropout_prob:
                noisy.append(float(np.random.choice([0.05, 3.5])))
            else:
                val = r + np.random.normal(0.0, self.noise_std)
                noisy.append(float(np.clip(val, 0.05, 3.5)))
        return noisy

    def extract_context(self, ranges):
        """Extracts normalized [bias, front, left, right] vector from 360° scan."""
        n = len(ranges)
        if n == 0:
            return np.array([[1.0], [1.0], [1.0], [1.0]])

        # Divide angles for TurtleBot3 LiDAR (0 deg = front)
        front_idx = list(range(0, min(30, n))) + list(range(max(0, n - 30), n))
        left_idx = list(range(min(30, n), min(110, n)))
        right_idx = list(range(max(0, n - 110), max(0, n - 30)))

        front = min([ranges[i] for i in front_idx]) if front_idx else 3.5
        left = min([ranges[i] for i in left_idx]) if left_idx else 3.5
        right = min([ranges[i] for i in right_idx]) if right_idx else 3.5

        # Normalize distances to [0, 1] range (max range = 3.5m)
        x = np.array([
            [1.0],            # Bias term
            [front / 3.5],
            [left / 3.5],
            [right / 3.5]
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
        """Computes reward based on safety (obstacle clearance) and forward progress."""
        min_dist = min(front, left, right)
        linear_x, angular_z = self.actions[action_taken]

        if min_dist < 0.22:
            # Collision or very close to obstacle
            return -10.0
        elif min_dist < 0.40:
            # Danger zone: reward turning away, penalize moving fast
            return 1.0 if abs(angular_z) > 0 else -3.0
        else:
            # Safe zone: reward forward speed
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

    def scan_callback(self, msg):
        # 1. Add noise / false values to raw LiDAR scan
        noisy_ranges = self.add_sensor_noise(msg.ranges)

        # 2. Extract context vector
        context, front, left, right = self.extract_context(noisy_ranges)

        # 3. If previous step exists, compute reward & update model online
        if self.prev_context is not None and self.prev_action is not None:
            reward = self.calculate_reward(front, left, right, self.prev_action)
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

        # 4. Choose next action using LinUCB
        action = self.choose_action(context)

        # 5. Publish velocity command to robot
        twist = Twist()
        twist.linear.x = float(self.actions[action][0])
        twist.angular.z = float(self.actions[action][1])
        self.cmd_pub.publish(twist)

        # Save for next iteration update
        self.prev_context = context
        self.prev_action = action

    def stop_robot(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = ContextualBanditNav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down node...')
    finally:
        node.stop_robot()
        node.save_model()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
