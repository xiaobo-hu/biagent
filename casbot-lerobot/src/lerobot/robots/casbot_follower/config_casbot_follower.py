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
from pathlib import Path
import logging
from typing import Any
import draccus

from lerobot.cameras import CameraConfig

from ..config import RobotConfig

logger = logging.getLogger(__name__)


@dataclass
class CasbotCameraConfig:
    """Camera configuration including both visual parameters and ROS2 topic."""
    fps: int
    width: int
    height: int
    topic: str
    
    def to_lerobot_config(self) -> CameraConfig:
        """Convert to LeRobot CameraConfig (for compatibility)."""
        return CameraConfig(fps=self.fps, width=self.width, height=self.height)


@RobotConfig.register_subclass("casbot_follower")
@dataclass
class CasbotFollowerConfig(RobotConfig):
    """Configuration for Casbot Follower robot with ROS2 integration."""
    
    # Note: keep consistent with observation.state names in meta/info.json
    state_motors: tuple[str, ...] = ()

    # Note: keep consistent with action names in meta/info.json
    action_motors: tuple[str, ...] = ()
    
    # Keys to exclude from action commands (e.g., read-only joints, virtual keys)
    exclude_action_keys: tuple[str, ...] = ()
    
    # Note: keep consistent with observation.images in meta/info.json
    cameras: dict[str, CasbotCameraConfig] = field(default_factory=dict)
    
    # Retry configuration for observation retrieval
    max_retries: int = 5
    retry_delay: float = 0.01  # seconds
    
    # ROS2 Module configuration
    # Module name for robot control (arms, base, etc.)
    module_name: str | None = None
    # ROS2 topics for module state and command
    state_topic: str | None = None
    command_topic: str | None = None
    # ROS2 message types (dynamic loading like service)
    state_msg_module: str | None = None
    state_msg_name: str | None = None
    command_msg_module: str | None = None
    command_msg_name: str | None = None
    # Custom command builder (optional, for dict -> message conversion)
    # Format: "module.path:function_name" e.g. "my_pkg.builders:build_cmd"
    command_builder: str | None = None
    # Custom state interpolator (optional, for custom message interpolation)
    # Format: "module.path:function_name" e.g. "my_pkg.builders:interpolate_custom_state"
    # Signature: (msg0, msg1, t0, t1, t) -> interpolated_msg
    state_interpolator: str | None = None

    # Reset/init pose executor for this follower's module.
    # Format: "module.path:function_name"
    # Signature: (operator, module_name, init_joint_positions, init_config) -> bool
    # The framework passes init_joint_positions to this function and expects True on success.
    init_function: str | None = None

    # Opaque init configuration passed directly to init_function.
    # The selected init_function is responsible for interpreting this configuration.
    init_config: dict[str, Any] | None = None
    
    # Initial pose for robot reset - should be provided via YAML
    # Provide EITHER init_state (tuple in state_motors order) OR init_joint_positions (explicit dict).
    # - init_state: Convenient for quick setup, values in state_motors order
    # - init_joint_positions: Explicit motor-to-position mapping for clarity
    # If init_state is set, init_joint_positions is built automatically in __post_init__.
    init_state: tuple[float, ...] | None = None
    init_joint_positions: dict[str, float] | None = None

    # Time to wait after reset command (seconds)
    reset_settle_time: float = 10.0

    def __post_init__(self):
        super().__post_init__()
        
        if self.init_state is not None:
            if self.init_joint_positions is not None:
                raise ValueError("Set either init_state or init_joint_positions, not both.")
            if len(self.init_state) != len(self.state_motors):
                raise ValueError(
                    f"init_state length ({len(self.init_state)}) "
                    f"must match state_motors length ({len(self.state_motors)})."
                )
            self.init_joint_positions = dict(zip(self.state_motors, self.init_state))
            logger.info(
                f"Built init_joint_positions from init_state ({len(self.init_joint_positions)} motors): "
                f"{', '.join(f'{k}={v:.4f}' for k, v in list(self.init_joint_positions.items())[:5])}..."
            )
        elif self.init_joint_positions is not None:
            logger.info(
                f"Using explicit init_joint_positions ({len(self.init_joint_positions)} motors): "
                f"{', '.join(f'{k}={v:.4f}' for k, v in list(self.init_joint_positions.items())[:5])}..."
            )

    @classmethod
    def from_yaml_file(cls, yaml_path: str | Path, **overrides) -> "CasbotFollowerConfig":
        """Load configuration from YAML file with optional overrides.
        
        Args:
            yaml_path: Path to YAML configuration file (required).
            **overrides: Additional keyword arguments to override YAML values.
        
        Returns:
            CasbotFollowerConfig instance loaded from YAML with overrides applied.
        
        Examples:
            # Load specific YAML file
            config = CasbotFollowerConfig.from_yaml_file("casbot_w1.yaml")
            
            # Load with overrides
            config = CasbotFollowerConfig.from_yaml_file(
                "casbot_w1.yaml",
                max_retries=10,
                retry_delay=0.02
            )
            
            # Load custom YAML with overrides
            config = CasbotFollowerConfig.from_yaml_file(
                "my_config.yaml",
                max_retries=10,
                reset_settle_time=5.0
            )
        """
        yaml_path = Path(yaml_path)
        
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
        
        # Parse YAML file with draccus
        config = draccus.parse(cls, config_path=yaml_path, args=[])
        
        # Apply overrides
        for key, value in overrides.items():
            if not hasattr(config, key):
                raise ValueError(f"Invalid configuration key: {key}")
            setattr(config, key, value)
        
        # Validate required ROS2 configuration fields
        required_fields = {
            "module_name": config.module_name,
            "state_topic": config.state_topic,
            "command_topic": config.command_topic,
        }
        missing_fields = [name for name, value in required_fields.items() if value is None]
        if missing_fields:
            raise ValueError(
                f"Required ROS2 configuration fields cannot be None: {', '.join(missing_fields)}. "
                f"Please provide these values in your YAML configuration file."
            )
        
        # Validate exclude_action_keys
        if config.exclude_action_keys:
            action_motors_set = set(config.action_motors)
            exclude_keys_set = set(config.exclude_action_keys)
            
            # Check if exclude keys are subset of action_motors
            invalid_keys = exclude_keys_set - action_motors_set
            
            if invalid_keys:
                logger.warning(
                    f"The following exclude_action_keys are not in action_motors: {sorted(invalid_keys)}. "
                    f"These keys will be excluded but are not part of the configured action motors."
                )
            
            # Log which keys will be excluded from action execution
            logger.info(
                f"Action exclusion configured: {len(config.exclude_action_keys)} key(s) will NOT be executed: "
                f"{', '.join(sorted(config.exclude_action_keys))}"
            )
        
        return config

