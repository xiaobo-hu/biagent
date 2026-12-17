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

import numpy as np

from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.async_inference.utils_no_torch import init_logging
from lerobot.robots.utils import convert_to_scalar

from ..robot import Robot # TODO
from .aloha_ros import RosOperator
from .config_aloha_follower import AlohaFollowerConfig

logger = logging.getLogger(__name__)


class AlohaFollower(Robot):
    config_class = AlohaFollowerConfig
    name = "aloha_follower"

    def __init__(self, config: AlohaFollowerConfig):
        super().__init__(config)
        self.config = config
        self.ros_operator = RosOperator()
        # Re-initialize logging after ROS node creation, as rospy.init_node() may override logging config
        # Use restore=True to restore the previous logging configuration (including log file)
        init_logging(restore=True)
        
        # Use motor names from config
        self.motors = {key: None for key in config.motors}

        # Cameras are handled by ROS, not LeRobot camera objects
        # But we still use config.cameras to get camera names and their properties
        self.cameras = {key: None for key in config.cameras.keys()}

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.motors}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            name: (cam_config.height, cam_config.width, 3) 
            for name, cam_config in self.config.cameras.items()
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        # Obtain frame from ROS operator with retries (using config parameters)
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

        (img_front, img_left, img_right, img_front_depth, img_left_depth, img_right_depth,
            puppet_arm_left, puppet_arm_right, robot_base) = result

        # Read arm position
        start = time.perf_counter()
        state = np.concatenate((np.array(puppet_arm_left.position), np.array(puppet_arm_right.position)), axis=0)
        obs_dict = {f"{name}.pos": state[index] for index, name in enumerate(self.motors)}
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # Capture images from cameras
        img_results = [img_front, img_left, img_right]
        for index, name in enumerate(self.cameras.keys()):
            start = time.perf_counter()
            obs_dict[name] = img_results[index]
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {name}: {dt_ms:.1f}ms")

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Command arm to move to a target joint configuration.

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

        # Split action into left and right arm (7 motors each: 6 joints + 1 gripper)
        action_array = np.array([val for val in goal_pos.values()])
        left_action = action_array[:7]
        right_action = action_array[7:]
        #print(left_action[6],right_action[6])
        if left_action[6]>=4:
           left_action[6]>=4.5
        # self.ros_operator.puppet_arm_publish_continuous(left_action, right_action, self.config.arm_steps_length)
        # print(f"Sending action {action} to Aloha Follower")
        self.ros_operator.puppet_arm_publish(left_action, right_action)
        
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}
    
    @property
    def is_connected(self) -> bool:
        """Check if robot is connected.
        
        Delegates to RosOperator to check if ROS node is still active.
        Returns False after Ctrl+C or when ROS shuts down.
        """
        return self.ros_operator is not None and self.ros_operator.is_ros_running()

    def connect(self, calibrate: bool = True) -> None:
        logger.info(f"{self} connected.")

    def disconnect(self):
        logger.info(f"{self} disconnected.")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass
