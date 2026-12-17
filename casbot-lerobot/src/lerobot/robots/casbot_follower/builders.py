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

"""
Builder and validation functions for ROS2 service requests and responses.

This module contains reusable builder functions that construct ROS2 service
requests and validate responses. These functions are designed to be referenced
in YAML configuration files using the format "module.path:function_name".

Example:
    In casbot_w1.yaml:
    ```yaml
    command_builder: "lerobot.robots.casbot_follower.builders:build_joint_state_command"
    service_request_builder: "lerobot.robots.casbot_follower.builders:build_motion_unified_request"
    service_response_ok: "lerobot.robots.casbot_follower.builders:check_motion_unified_response"
    ```
"""

import logging
from typing import Any
import numpy as np

logger = logging.getLogger(__name__)


# =========================
# State Interpolator
# =========================

def interpolate_joint_state_custom(msg0: Any, msg1: Any, t0: float, t1: float, t: float) -> Any:
    """Custom JointState interpolator for testing YAML configuration.
    
    This is a standalone copy of the built-in interpolate_joint_state function,
    designed to be loaded from YAML configuration to test the state_interpolator
    mechanism. It performs linear interpolation on JointState position, velocity,
    and effort fields.
    
    Args:
        msg0: First JointState message (at time t0)
        msg1: Second JointState message (at time t1)
        t0: Timestamp of first message (seconds)
        t1: Timestamp of second message (seconds)
        t: Target timestamp for interpolation (seconds)
    
    Returns:
        Interpolated message at time t (same type as msg0)
    
    Example:
        In casbot_w1.yaml:
        ```yaml
        state_interpolator: "lerobot.robots.casbot_follower.builders:interpolate_joint_state_custom"
        ```
    
    Note:
        Uses runtime type inference to avoid hardcoded imports, making it
        compatible with any JointState-like message type.
    """
    def interpolate_array(a: np.ndarray, b: np.ndarray, ratio: float) -> np.ndarray:
        return a + ratio * (b - a)
    
    def pad_or_trim_array(values: list, n: int, fill_value: float = 0.0) -> np.ndarray:
        arr = np.array(list(values), dtype=np.float64)
        if len(arr) == n:
            return arr
        if len(arr) > n:
            return arr[:n]
        out = np.full((n,), fill_value, dtype=np.float64)
        out[:len(arr)] = arr
        return out
    
    # Infer message type from input (no hardcoded import needed)
    out = type(msg0)()
    out.header = type(msg0.header)()
    # Set interpolated timestamp to target time t
    out.header.stamp.sec = int(t)
    out.header.stamp.nanosec = int((t - int(t)) * 1e9)
    
    if t1 <= t0:
        out.name = list(msg0.name)
        out.position = list(msg0.position)
        out.velocity = list(msg0.velocity)
        out.effort = list(msg0.effort)
        return out
    
    ratio = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    
    # Infer dimensions
    n = max(len(msg0.position), len(msg1.position))
    
    pos0 = pad_or_trim_array(msg0.position, n)
    pos1 = pad_or_trim_array(msg1.position, n)
    out.position = interpolate_array(pos0, pos1, ratio).tolist()
    
    if msg0.velocity or msg1.velocity:
        vel0 = pad_or_trim_array(msg0.velocity, n)
        vel1 = pad_or_trim_array(msg1.velocity, n)
        out.velocity = interpolate_array(vel0, vel1, ratio).tolist()
    
    if msg0.effort or msg1.effort:
        eff0 = pad_or_trim_array(msg0.effort, n)
        eff1 = pad_or_trim_array(msg1.effort, n)
        out.effort = interpolate_array(eff0, eff1, ratio).tolist()
    
    out.name = list(msg0.name) if msg0.name else []
    
    logger.debug(f"Custom interpolation: t0={t0:.6f}, t={t:.6f}, t1={t1:.6f}, ratio={ratio:.3f}")
    
    return out


# =========================
# Command Builders
# =========================
from crb_ros_msg.msg import UpperJointData
from sensor_msgs.msg import JointState
from rclpy.clock import Clock
def build_joint_state_command_casbot02(msg_type: Any, command_dict: dict) -> Any:
    #print(f"********************** {command_dict}")
    UpperJointData_data = UpperJointData()
    cur_stamp = Clock().now().to_msg()
    UpperJointData_data.header.stamp = cur_stamp
    UpperJointData_data.time_ref = 1.0/ 25
    UpperJointData_data.vel_scale = 0.5
    UpperJointData_data.joint = JointState()
    UpperJointData_data.joint.header.stamp = cur_stamp
    UpperJointData_data.joint.name = list(command_dict.keys())

    all_infer_values = list(command_dict.values())
    UpperJointData_data.joint.position = [float(x_value) for x_value in all_infer_values]  # 单位: 弧度
    UpperJointData_data.joint.velocity = [float(0.0)] * len(UpperJointData_data.joint.name)  # 单位: rad/s
    UpperJointData_data.joint.effort = [float(0.0)] * len(UpperJointData_data.joint.name)  # 单位: Nm
    return UpperJointData_data


def build_joint_state_command(msg_type: Any, command_dict: dict) -> Any:
    """Build a JointState command message from a dictionary.
    
    This builder converts a dictionary of joint positions into a ROS2 JointState
    message. It's used for transparent command sending where the robot expects
    JointState messages on the command topic.
    
    Args:
        msg_type: The ROS2 message type class (e.g., JointState)
        command_dict: Dictionary mapping joint names to positions
                     Example: {"joint1": 0.5, "joint2": 1.0, "gripper": 0.0}
    
    Returns:
        A populated JointState message with:
            - name: List of joint names (sorted for consistency)
            - position: List of corresponding position values
    
    Example:
        >>> from sensor_msgs.msg import JointState
        >>> cmd = build_joint_state_command(JointState, {
        ...     "left_joint1": -0.5,
        ...     "right_joint1": 0.5,
        ...     "left_gripper": 0.0
        ... })
        >>> print(cmd.name)  # ['left_gripper', 'left_joint1', 'right_joint1']
        >>> print(cmd.position)  # [0.0, -0.5, 0.5]
    
    Note:
        Joint names are sorted alphabetically to ensure consistent ordering.
        This is important for reproducibility and debugging.
    """
    msg = msg_type()
    
    # Sort joint names for consistent ordering
    sorted_joints = sorted(command_dict.items())
    
    msg.name = [name for name, _ in sorted_joints]
    msg.position = [pos for _, pos in sorted_joints]
    
    logger.debug(f"Built command with {len(msg.name)} joints")
    
    return msg


def build_motion_unified_request(srv_type: Any, kwargs: dict) -> Any:
    """Build a MotionUnifiedControl service request.
    
    This builder constructs a motion control service request for the Casbot robot.
    It packages joint positions into the appropriate ROS2 service request format.

    Args:
        srv_type: The ROS2 service type class (e.g., MotionUnifiedControl)
        kwargs: Dictionary containing:
            - joint_positions (dict[str, float]): Mapping of joint names to target positions
            - func_name (str, optional): Motion function name, defaults to "Movej"

    Returns:
        A populated service request object ready to be sent

    Example:
        >>> request = build_motion_unified_request(
        ...     MotionUnifiedControl,
        ...     {
        ...         "joint_positions": {"joint1": 0.5, "joint2": 1.0},
        ...         "func_name": "Movej"
        ...     }
        ... )
    """
    request = srv_type.Request()
    request.motion_unified.func_name = kwargs.get("func_name", "Movej")
    joint_positions = kwargs["joint_positions"]
    request.motion_unified.joint_state.name = list(joint_positions.keys())
    request.motion_unified.joint_state.position = list(joint_positions.values())
    return request


def check_motion_unified_response(response: Any) -> bool:
    """Validate a MotionUnifiedControl service response.
    
    This validator checks if the motion control service call succeeded by
    examining the response's return code.

    Args:
        response: The ROS2 service response object

    Returns:
        bool: True if the service call succeeded (ret == 0), False otherwise

    Example:
        >>> response = client.call(request)
        >>> if check_motion_unified_response(response):
        ...     print("Motion command succeeded")
    """
    if response.ret != 0:
        logger.error(f"Motion service failed (ret={response.ret}): {response.message}")
        return False
    logger.info(f"Motion service succeeded: {response.message}")
    return True
