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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("aloha_follower")
@dataclass
class AlohaFollowerConfig(RobotConfig):
    """Configuration for Aloha Follower robot with ROS integration.
    
    This robot has:
    - 14 motors: 2 arms × (6 joints + 1 gripper)
    - 3 cameras: cam_high, cam_left_wrist, cam_right_wrist
    
    Note: Cameras are managed by ROS, but we still define CameraConfig for observation features.
    """
    id: str | None = "aloha"
    
    # Motor names for both arms (left then right)
    motors: tuple[str, ...] = (
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_angle",
        "left_wrist_rotate",
        "left_gripper",
        "right_waist",
        "right_shoulder",
        "right_elbow",
        "right_forearm_roll",
        "right_wrist_angle",
        "right_wrist_rotate",
        "right_gripper",
    )
    
    # Camera configuration with detailed parameters
    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "cam_high": CameraConfig(fps=30, width=640, height=480),
            "cam_left_wrist": CameraConfig(fps=30, width=640, height=480),
            "cam_right_wrist": CameraConfig(fps=30, width=640, height=480),
        }
    )

    # # Camera configuration with detailed parameters
    # cameras: dict[str, CameraConfig] = field(
    #     default_factory=lambda: {
    #         "casbot_camera_chest_color": CameraConfig(fps=30, width=640, height=480),
    #         "casbot_camera_left_hand_color": CameraConfig(fps=30, width=640, height=480),
    #         "casbot_camera_right_hand_color": CameraConfig(fps=30, width=640, height=480),
    #     }
    # )
    
    # Action step sizes for each motor (6 joints + 1 gripper per arm)
    arm_steps_length: tuple[float, ...] = (0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.2)
    
    # Retry configuration for observation retrieval
    #max_retries: int = 5
    #retry_delay: float = 0.01  # seconds

    max_retries: int = 50
    retry_delay: float = 0.1  # seconds
