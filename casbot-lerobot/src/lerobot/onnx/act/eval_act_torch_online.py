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
Single-thread real-robot inference script for ACT using PyTorch.

This script is intended for development / comparison. For torch-free deployment
with exported ONNX models, use:

- `python -m lerobot.onnx.act.eval_act_onnx_online`
"""

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import (
    build_dataset_frame,
    combine_feature_dicts,
    hw_to_dataset_features,
)
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import make_robot_action
from lerobot.processor.factory import (
    make_default_robot_action_processor,
    make_default_robot_observation_processor,
)
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    aloha_follower,
    bi_so_follower,
    koch_follower,
    so_follower,
)
from lerobot.robots.utils import make_robot_from_config
from lerobot.utils.control_utils import predict_action
from lerobot.utils.utils import get_safe_torch_device, init_logging

logger = logging.getLogger(__name__)


class TorchACTRunner:
    def __init__(self, cfg: "ACTTorchOnlineConfig"):
        if cfg.policy.type != "act":
            raise ValueError(
                f"This script currently supports ACT only. Got policy.type={cfg.policy.type!r}."
            )

        policy_class = get_policy_class(cfg.policy.type)
        self.config = cfg.policy
        self.policy = policy_class.from_pretrained(
            self.config.pretrained_path, config=self.config
        )

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.config,
            pretrained_path=self.config.pretrained_path,
            dataset_stats=None,
            preprocessor_overrides={"device_processor": {"device": self.config.device}},
        )

    def reset(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def select_action(
        self,
        observation_frame: dict[str, np.ndarray],
        *,
        task: str | None = None,
        robot_type: str | None = None,
    ) -> torch.Tensor:
        return predict_action(
            observation=observation_frame,
            policy=self.policy,
            device=get_safe_torch_device(self.policy.config.device),
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
            use_amp=self.policy.config.use_amp,
            task=task,
            robot_type=robot_type,
        )


@dataclass
class ACTTorchOnlineConfig:
    policy: PreTrainedConfig = field(
        default_factory=ACTConfig,
        metadata={"help": "Policy config (requires --policy.path for torch backend)."},
    )
    robot: RobotConfig | None = None

    task: str = field(default="", metadata={"help": "Task description for policy inference."})
    duration: float = field(default=30.0, metadata={"help": "Run duration in seconds."})
    fps: float = field(default=10.0, metadata={"help": "Control loop frequency in Hz."})
    dry_run: bool = field(default=False, metadata={"help": "Run inference without sending actions to the robot."})
    log_every_n_steps: int = field(default=10, metadata={"help": "How often to log loop timing and actions."})

    def __post_init__(self) -> None:
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path
        else:
            raise ValueError("Policy path is required for torch online inference. Pass it with --policy.path=...")

        if self.robot is None:
            raise ValueError("Robot configuration must be provided.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


@parser.wrap()
def demo_cli(cfg: ACTTorchOnlineConfig) -> None:
    init_logging()

    logger.info("Initializing robot: %s", cfg.robot.type if cfg.robot is not None else "<unknown>")
    robot = make_robot_from_config(cfg.robot)
    runner = TorchACTRunner(cfg)

    observation_features = hw_to_dataset_features(robot.observation_features, "observation")
    action_features = hw_to_dataset_features(robot.action_features, "action")
    dataset_features = combine_feature_dicts(observation_features, action_features)

    robot_observation_processor = make_default_robot_observation_processor()
    robot_action_processor = make_default_robot_action_processor()

    robot.connect()
    robot.reset()
    runner.reset()

    logger.info(
        "Starting ACT Torch demo (fps=%.2f, duration=%.1fs, dry_run=%s)",
        cfg.fps,
        cfg.duration,
        cfg.dry_run,
    )

    loop_interval = 1.0 / cfg.fps
    start_time = time.perf_counter()
    step = 0

    try:
        while (time.perf_counter() - start_time) < cfg.duration:
            loop_start = time.perf_counter()

            obs = robot.get_observation()
            obs_processed = robot_observation_processor(obs)
            observation_frame = build_dataset_frame(
                hw_to_dataset_features(robot.observation_features, "observation"),
                obs_processed,
                prefix="observation",
            )

            action_tensor = runner.select_action(
                observation_frame,
                task=cfg.task,
                robot_type=robot.robot_type,
            )
            action_dict = make_robot_action(action_tensor, dataset_features)
            action_processed = robot_action_processor((action_dict, obs))

            if not cfg.dry_run:
                robot.send_action(action_processed)

            loop_dt = time.perf_counter() - loop_start
            if cfg.log_every_n_steps > 0 and step % cfg.log_every_n_steps == 0:
                logger.info(
                    "[step=%d] inference+control dt=%.4fs sleep=%.4fs action=%s",
                    step,
                    loop_dt,
                    max(0.0, loop_interval - loop_dt),
                    action_processed,
                )

            time.sleep(max(0.0, loop_interval - loop_dt))
            step += 1

    except KeyboardInterrupt:
        logger.info("Interrupted by user, shutting down.")
    finally:
        try:
            robot.disconnect()
        except Exception as exc:
            logger.warning("Failed to disconnect robot cleanly: %s", exc)

    logger.info("Demo finished after %d control steps.", step)


if __name__ == "__main__":
    demo_cli()

