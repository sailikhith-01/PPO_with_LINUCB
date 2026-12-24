#!/usr/bin/env python3
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TwistStamped

from .config import (
    ACTIONS,
    CSV_FILENAME,
    DEFAULT_ALPHA,
    DEFAULT_DROPOUT_PROB,
    DEFAULT_NOISE_STD,
    ESCAPE_ARM_INDEX,
    LOG_DIR,
    MAX_RANGE,
    MODEL_DIR,
    MODEL_FILENAME,
    N_ARMS,
    N_FEATURES,
    SAFETY_OVERRIDE_FRONT_DIST,
)
from .linucb import LinUCBModel
from .logger import TelemetryLogger
from .rewards import calculate_reward
from .sensors import add_sensor_noise, extract_sectors, sanitize_ranges


class ContextualBanditNav(Node):
    def __init__(self):
        super().__init__('contextual_bandit_nav')

        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10
        )
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        self.actions = ACTIONS
        self.noise_std = DEFAULT_NOISE_STD
        self.dropout_prob = DEFAULT_DROPOUT_PROB

        self.csv_path = os.path.join(LOG_DIR, CSV_FILENAME)
        self.model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)

        self.model = LinUCBModel(
            n_arms=N_ARMS,
            n_features=N_FEATURES,
            alpha=DEFAULT_ALPHA,
        )
        if self.model.load_if_compatible(self.model_path):
            self.get_logger().info(f'Loaded existing model from {self.model_path}')
        else:
            if os.path.exists(self.model_path):
                self.get_logger().warn(
                    'Existing model shape mismatch; initialized fresh LinUCB model.'
                )
            else:
                self.get_logger().info('Initialized new LinUCB model.')

        self.logger_csv = TelemetryLogger(self.csv_path)

        self.prev_context = None
        self.prev_action = None
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.escape_ticks_remaining = 0
        self.post_obstacle_ticks = 0
        self.last_was_obstacle = False

        self.get_logger().info(
            'Contextual Bandit Navigation Node Started (modular TwistStamped)!'
        )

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
        clean_ranges = sanitize_ranges(msg.ranges, max_range=MAX_RANGE)
        _, clean_front, clean_left, clean_right = extract_sectors(
            clean_ranges, max_range=MAX_RANGE
        )

        noisy_ranges = add_sensor_noise(
            clean_ranges,
            noise_std=self.noise_std,
            dropout_prob=self.dropout_prob,
            max_range=MAX_RANGE,
        )
        context, front, left, right = extract_sectors(
            noisy_ranges, max_range=MAX_RANGE
        )

        if self.prev_context is not None and self.prev_action is not None:
            reward = calculate_reward(
                clean_front, clean_left, clean_right, self.prev_action, self.actions
            )
            self.model.update(self.prev_action, self.prev_context, reward)

            self.step_count += 1
            self.cumulative_reward += reward
            self.logger_csv.log_step(
                self.step_count,
                front,
                left,
                right,
                self.prev_action,
                reward,
                self.cumulative_reward,
            )

            if self.step_count % 20 == 0:
                self.get_logger().info(
                    f'Step {self.step_count} | Front: {front:.2f}m | '
                    f'Action: {self.prev_action} | Reward: {reward:.2f} | '
                    f'Total: {self.cumulative_reward:.2f}'
                )

        if clean_front < SAFETY_OVERRIDE_FRONT_DIST:
            lin_x, ang_z = self.actions[ESCAPE_ARM_INDEX]
            self.publish_cmd(lin_x, ang_z)
            self.prev_context = None
            self.prev_action = None
            return

        action = self.model.choose_action(context)
        lin_x, ang_z = self.actions[action]
        self.publish_cmd(lin_x, ang_z)

        self.prev_context = context
        self.prev_action = action

    def stop_robot(self):
        self.publish_cmd(0.0, 0.0)

    def save_model(self):
        self.model.save(self.model_path)
        if rclpy.ok():
            self.get_logger().info(f'Saved trained model to {self.model_path}')


def main(args=None):
    rclpy.init(args=args)
    node = ContextualBanditNav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok():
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