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
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.robots.robot import Robot
from lerobot.async_inference.constants import OBS_STR
from lerobot.async_inference.utils_no_torch import init_logging, hw_to_dataset_features, resolve_lerobot_log_dir


# Client-side action representation (lightweight, no torch dependency)
Action = np.ndarray

# observation as received from the robot (can be numpy arrays, floats, etc.)
RawObservation = dict[str, Any]


def visualize_action_queue_size(action_queue_size: list[int]) -> None:
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    ax.set_title("Action Queue Size Over Time")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Action Queue Size")
    ax.set_ylim(0, max(action_queue_size) * 1.1)
    ax.grid(True, alpha=0.3)
    ax.plot(range(len(action_queue_size)), action_queue_size)
    plt.show()

def map_robot_keys_to_lerobot_features(robot: Robot) -> dict[str, dict]: # TODO
    return hw_to_dataset_features(robot.observation_features, OBS_STR, use_video=False)


def get_logger(name: str, log_to_file: bool = True, file_level: str = "INFO", console_level: str = "INFO") -> logging.Logger:
    """
    Get a logger using the standardized logging setup from utils.py.

    Args:
        name: Logger name (e.g., 'policy_server', 'robot_client')
        log_to_file: Whether to also log to a file
        file_level: Logging level for the file handler
        console_level: Logging level for the console handler

    Returns:
        Configured logger instance

    Log files are written under :func:`~lerobot.async_inference.utils_no_torch.resolve_lerobot_log_dir`
    (default ``~/.cache/casbot-lerobot/logs`` on Unix). Override with env ``LEROBOT_LOG_DIR`` (e.g. bundle-local
    ``export LEROBOT_LOG_DIR="$PWD/logs"``).
    """
    if log_to_file:
        # current_file = Path(__file__).resolve()
        # project_root = current_file.parent.parent.parent.parent
        # log_dir = project_root / "logs"
        # log_dir.mkdir(exist_ok=True)

        log_dir = resolve_lerobot_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file = log_dir / f"{name}_{timestamp}.log"
    else:
        log_file = None

    # Initialize the standardized logging
    init_logging(log_file=log_file, display_pid=False, file_level=file_level, console_level=console_level)

    # Return a named logger
    return logging.getLogger(name)


@dataclass
class TimedData:
    """A data object with timestamp and timestep information.

    Args:
        timestamp: Unix timestamp relative to data's creation.
        data: The actual data to wrap a timestamp around.
        timestep: The timestep of the data.
    """

    timestamp: float
    timestep: int

    def get_timestamp(self):
        return self.timestamp

    def get_timestep(self):
        return self.timestep


@dataclass
class TimedAction(TimedData):
    action: Action

    def get_action(self):
        return self.action


@dataclass
class TimedObservation(TimedData):
    observation: RawObservation
    must_go: bool = False
    
    # RTC field: Number of timesteps to compensate for latency
    inference_delay: int = 0

    def get_observation(self):
        return self.observation


@dataclass
class FPSTracker:
    """Utility class to track FPS metrics over time."""

    target_fps: float
    first_timestamp: float = None
    total_obs_count: int = 0

    def calculate_fps_metrics(self, current_timestamp: float) -> dict[str, float]:
        """Calculate average FPS vs target"""
        self.total_obs_count += 1

        # Initialize first observation time
        if self.first_timestamp is None:
            self.first_timestamp = current_timestamp

        # Calculate overall average FPS (since start)
        total_duration = current_timestamp - self.first_timestamp
        avg_fps = (self.total_obs_count - 1) / total_duration if total_duration > 1e-6 else 0.0

        return {"avg_fps": avg_fps, "target_fps": self.target_fps}

    def reset(self):
        """Reset the FPS tracker state"""
        self.first_timestamp = None
        self.total_obs_count = 0