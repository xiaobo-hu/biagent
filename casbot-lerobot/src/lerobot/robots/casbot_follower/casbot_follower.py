#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time
from functools import cached_property
from typing import Any
from pathlib import Path

import numpy as np

from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.robots.utils import convert_to_scalar, load_function_from_string

from ..robot import Robot
from .casbot_ros2 import (
    Ros2RobotOperator,
    Ros2RobotConfig,
    ROS2CameraConfig,
    StateCommandConfig,
)
from .config_casbot_follower import CasbotFollowerConfig

logger = logging.getLogger(__name__)


class CasbotFollower(Robot):
    """Casbot Follower robot with ROS2 integration.
    
    This class provides a LeRobot-compatible interface to a Casbot robot
    controlled via ROS2. It uses the Ros2RobotOperator for all ROS2 communication.
    """
    
    config_class = CasbotFollowerConfig
    name = "casbot_follower"

    def __init__(self, config: CasbotFollowerConfig):
        config_dir = Path(__file__).parent
        yaml_path = config_dir / "casbot_w1.yaml"
        config = config.from_yaml_file(yaml_path)
        
        super().__init__(config)
        self.config = config
        
        # Create ROS2 operator configuration from config
        # Build camera configurations dynamically from config.cameras
        ros2_cameras = {}
        for cam_name, cam_config in config.cameras.items():
            if cam_config.topic:
                ros2_cameras[cam_name] = ROS2CameraConfig(
                    rgb_topic=cam_config.topic,
                    # Use CompressedImage by default for cameras
                    rgb_msg_module="sensor_msgs.msg",
                    rgb_msg_name="CompressedImage"
                )
            else:
                logger.warning(f"Camera '{cam_name}' has no ROS2 topic configured")
        
        # Build module configuration from config
        # Dynamically load command_builder if specified as string
        command_builder = None
        if config.command_builder:
            command_builder = load_function_from_string(
                config.command_builder, "command_builder"
            )
        
        # Dynamically load state_interpolator if specified
        state_interpolator = None
        if config.state_interpolator:
            state_interpolator = load_function_from_string(
                config.state_interpolator, "state_interpolator"
            )
        init_function = None
        if config.init_function:
            init_function = load_function_from_string(
                config.init_function, "init_function"
            )
        
        # Build module configuration from config (same as service: module + name pattern)
        ros2_modules = {
            config.module_name: StateCommandConfig(
                state_topic=config.state_topic,
                command_topic=config.command_topic,
                state_msg_module=config.state_msg_module,
                state_msg_name=config.state_msg_name,
                command_msg_module=config.command_msg_module,
                command_msg_name=config.command_msg_name,
                command_builder=command_builder,
                state_interpolator=state_interpolator,
            )
        }
        
        ros2_config = Ros2RobotConfig.create_modular_config(ros2_cameras, ros2_modules)
        if config.init_joint_positions is not None:
            ros2_config.init_pose = {config.module_name: config.init_joint_positions}
        if init_function is not None:
            ros2_config.init_function = {config.module_name: init_function}
        if config.init_config is not None:
            ros2_config.init_config = {config.module_name: config.init_config}
        
        # Create ROS2 operator
        self.ros_operator = Ros2RobotOperator(ros2_config)
        
        # Use motor names from config
        self.state_motors = {key: None for key in config.state_motors}
        self.action_motors = {key: None for key in config.action_motors}

        # Cameras are handled by ROS2, not LeRobot camera objects
        # But we still use config.cameras to get camera names and their properties
        self.cameras = {key: None for key in config.cameras.keys()}
        
        logger.info(f"{self} initialized with {len(self.state_motors)} state motors, {len(self.action_motors)} action motors, and {len(self.cameras)} cameras")

    @property
    def _state_motors_ft(self) -> dict[str, type]:
        """Motor position features."""
        return {f"{motor}.pos": float for motor in self.state_motors}
    
    @property
    def _action_motors_ft(self) -> dict[str, type]:
        """Motor position features."""
        return {f"{motor}.pos": float for motor in self.action_motors}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """Camera image features."""
        return {
            name: (cam_config.height, cam_config.width, 3)
            for name, cam_config in self.config.cameras.items()
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """All observation features (motors + cameras)."""
        return {**self._state_motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        """All action features (motor positions)."""
        return self._action_motors_ft

    def get_observation(self) -> dict[str, Any]:
        """Get current observation including motor states and camera images.
        
        Returns:
            dict: Observation dictionary with motor positions and camera images
            
        Raises:
            DeviceNotConnectedError: If robot is not connected
            RuntimeError: If failed to get observation after max retries
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        # Obtain frame from ROS2 operator with retries
        max_retries = self.config.max_retries
        retry_delay = self.config.retry_delay
        
        for attempt in range(max_retries):
            flag, result = self.ros_operator.get_frame()
            if flag:
                break
            if attempt < max_retries - 1:
                logger.warning(f"{self} failed to get observation, retrying ({attempt + 1}/{max_retries})...")
                time.sleep(retry_delay)
            else:
                logger.error(f"{self} failed to get observation after {max_retries} attempts.")
                raise RuntimeError(f"{self} failed to get valid frame after {max_retries} attempts")

        # Unpack result: (images, depth_images, module_states)
        images, depth_images, module_states = result
        robot_state = module_states.get(self.config.module_name)
        
        if robot_state is None:
            raise RuntimeError(f"{self} failed to get robot state from ROS2 module '{self.config.module_name}'")

        # Read motor positions
        start = time.perf_counter()
        
        # Create a mapping from joint name to position value
        # This handles cases where the order in robot_state differs from config.state_motors
        state_dict = dict(zip(robot_state.name, robot_state.position))
        
        # Map motor positions to observation dict using joint names
        obs_dict = {}
        for name in self.state_motors:
            if name in state_dict:
                obs_dict[f"{name}.pos"] = state_dict[name]
            else:
                logger.warning(f"{self} motor '{name}' not found in robot state, using 0.0")
                obs_dict[f"{name}.pos"] = 0.0
        
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # Capture images from cameras
        for name in self.cameras.keys():
            start = time.perf_counter()
            if name in images:
                obs_dict[name] = images[name]
            else:
                logger.warning(f"{self} camera {name} not found in ROS2 images")
                # Create a placeholder black image
                cam_config = self.config.cameras[name]
                obs_dict[name] = np.zeros((cam_config.height, cam_config.width, 3), dtype=np.uint8)
            
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {name}: {dt_ms:.1f}ms")

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Command robot to move to target joint configuration.

        Args:
            action: Dictionary with motor positions in format {motor_name.pos: value}

        Returns:
            The action sent to the motors (same format as input)

        Raises:
            DeviceNotConnectedError: If robot is not connected
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Convert action dict to goal positions, handling multiple value types
        goal_pos = {
            key.removesuffix(".pos"): convert_to_scalar(val)
            for key, val in action.items()
        }
        
        # Remove excluded keys from goal_pos (configured in YAML)
        for key in self.config.exclude_action_keys:
            goal_pos.pop(key, None)
        
        # Send command as dict - ROS2 operator will handle message conversion
        # logger.info(f"{goal_pos=}")
        self.ros_operator.send_command(self.config.module_name, goal_pos)
        
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}
    
    @property
    def is_connected(self) -> bool:
        """Check if robot is connected.
        
        Returns:
            bool: True if ROS2 operator is active, False otherwise
        """
        return self.ros_operator is not None

    def connect(self, calibrate: bool = True) -> None:
        """Connect to the robot.
        
        Args:
            calibrate: Whether to calibrate after connecting (not used for ROS2 robot)
        """
        logger.info(f"{self} connected.")

    def disconnect(self):
        """Disconnect from the robot and clean up ROS2 resources."""
        logger.info(f"{self} disconnecting...")
        
        if self.ros_operator is not None:
            self.ros_operator.close()
            self.ros_operator = None
        
        logger.info(f"{self} disconnected.")

    @property
    def is_calibrated(self) -> bool:
        """Check if robot is calibrated.
        
        Returns:
            bool: Always True for ROS2 robot (calibration handled externally)
        """
        return True

    def calibrate(self) -> None:
        """Calibrate the robot.
        
        Calibration is handled externally for ROS2 robot, so this is a no-op.
        """
        pass

    def configure(self) -> None:
        """Configure the robot.
        
        Configuration is handled by ROS2 parameters, so this is a no-op.
        """
        pass
    
    def reset(self) -> None:
        """Reset robot to initial pose.

        Raises:
            DeviceNotConnectedError: If robot is not connected
            RuntimeError: If the reset motion failed
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        module_name = self.config.module_name
        missing_requirements = []
        if self.config.init_joint_positions is None:
            missing_requirements.append("init_joint_positions")
        if self.config.init_function is None:
            missing_requirements.append("init_function")
        if self.config.init_config is None:
            missing_requirements.append("init_config")

        if missing_requirements:
            logger.warning(
                f"{self} cannot reset module '{module_name}' to initial pose. "
                f"Missing: {', '.join(missing_requirements)}"
            )
            return

        logger.info(f"{self} resetting to initial pose...")
        if not self.ros_operator.go_to_init_pose(module_name):
            raise RuntimeError(f"{self} failed to reset to initial pose")

        if self.config.reset_settle_time > 0:
            logger.info(f"{self} waiting {self.config.reset_settle_time}s for robot to settle...")
            time.sleep(self.config.reset_settle_time)

        logger.info(f"{self} reset complete.")