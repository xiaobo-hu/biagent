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
Single-thread real-robot inference script for ACT using ONNX Runtime (ORT).

This is the **deployment** entrypoint for running ACT from exported ONNX files:

- `act_vision_encoder_<cam>.onnx` (per camera)
- `act_transformer.onnx`

This script is designed to run **without torch** in the Python environment.

Example usage:
    python -m lerobot.onnx.act.eval_act_onnx_online \
        --robot.type=casbot_follower \
        --robot.id=casbot_follower \
        --onnx_model_dir=outputs/onnx_output \
        --duration=6000 \
        --fps=25 \
        --task="task description" \
        --policy.chunk_size=50 \
        --policy.n_action_steps=1 \
        --policy.temporal_ensemble_coeff=0.01
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import (
    build_dataset_frame,
    combine_feature_dicts,
    hw_to_dataset_features,
)
from lerobot.policies.act.configuration_act import ACTConfig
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
from lerobot.utils.utils import init_logging

from .temporal_ensemble_numpy import NumpyACTTemporalEnsembler

logger = logging.getLogger(__name__)


def _make_robot_action_numpy(action: np.ndarray, ds_features: dict[str, dict]) -> dict[str, float]:
    action_names = ds_features["action"]["names"]
    a = np.asarray(action).reshape(-1)
    if a.shape[0] != len(action_names):
        raise ValueError(
            f"Action dim mismatch: got {a.shape[0]} values but expected {len(action_names)} from ds_features."
        )
    return {str(name): float(a[i]) for i, name in enumerate(action_names)}


class ONNXACTRunner:
    def __init__(self, cfg: "ACTONNXOnlineConfig"):
        if cfg.policy.type != "act":
            raise ValueError(
                f"ONNX backend only supports ACT. Got policy.type={cfg.policy.type!r}."
            )

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("onnxruntime is required for ACT ONNX inference.") from exc

        self.config = cfg.policy

        onnx_model_dir = self._resolve_model_dir(cfg)
        self.transformer_path = onnx_model_dir / cfg.transformer_model_name
        if not self.transformer_path.is_file():
            raise FileNotFoundError(f"Transformer ONNX file not found: {self.transformer_path}")

        session_options = ort.SessionOptions()
        if cfg.onnx_intra_op_num_threads is not None:
            session_options.intra_op_num_threads = cfg.onnx_intra_op_num_threads
        if cfg.onnx_inter_op_num_threads is not None:
            session_options.inter_op_num_threads = cfg.onnx_inter_op_num_threads

        self.transformer_session = ort.InferenceSession(
            str(self.transformer_path),
            sess_options=session_options,
            providers=cfg.onnx_providers,
        )

        self.camera_names = self._infer_camera_names_from_transformer()
        if not self.camera_names:
            raise ValueError(
                "ACT ONNX runner requires at least one camera input. "
                "No transformer inputs matching 'cam_features_*' were found."
            )

        self.vision_sessions: dict[str, ort.InferenceSession] = {}
        for cam_key in self.camera_names:
            cam_short = cam_key.removeprefix("observation.images.")
            per_cam_name = f"act_vision_encoder_{cam_short}.onnx"
            per_cam_path = onnx_model_dir / per_cam_name
            if not per_cam_path.is_file():
                raise FileNotFoundError(f"Vision ONNX file not found for {cam_key!r}: expected {per_cam_path}")
            self.vision_sessions[cam_key] = ort.InferenceSession(
                str(per_cam_path),
                sess_options=session_options,
                providers=cfg.onnx_providers,
            )

        available = ort.get_available_providers()
        transformer_providers = self.transformer_session.get_providers()
        any_cam = self.camera_names[0]
        vision_providers = self.vision_sessions[any_cam].get_providers()
        logger.info(
            f"ONNX Runtime providers: available={available} "
            f"requested={cfg.onnx_providers} "
            f"vision_session={vision_providers} "
            f"transformer_session={transformer_providers}"
        )

        self._verify_onnx_io()

        self.temporal_ensembler: NumpyACTTemporalEnsembler | None = None
        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = NumpyACTTemporalEnsembler(
                self.config.temporal_ensemble_coeff, self.config.chunk_size
            )

        self._action_queue: deque[np.ndarray] = deque([], maxlen=self.config.n_action_steps)

    def _resolve_model_dir(self, cfg: "ACTONNXOnlineConfig") -> Path:
        if cfg.onnx_model_dir is not None:
            return Path(cfg.onnx_model_dir)

        if self.config.pretrained_path is None:
            raise ValueError("onnx_model_dir must be provided when policy.pretrained_path is not available.")

        candidate = Path(self.config.pretrained_path) / "onnx"
        if candidate.is_dir():
            return candidate

        raise ValueError("onnx_model_dir is required for ACT ONNX inference.")

    def reset(self) -> None:
        self._action_queue.clear()
        if self.temporal_ensembler is not None:
            self.temporal_ensembler.reset()

    def _infer_camera_names_from_transformer(self) -> list[str]:
        names = [i.name for i in self.transformer_session.get_inputs()]
        cams: list[str] = []
        for name in names:
            if name.startswith("cam_features_"):
                cam = name[len("cam_features_") :]
                cams.append(f"observation.images.{cam}")
        return sorted(cams)

    def _verify_onnx_io(self) -> None:
        expected_cam_inputs = {
            f"cam_features_{k.removeprefix('observation.images.')}"
            for k in self.camera_names
        }
        transformer_inputs = {i.name for i in self.transformer_session.get_inputs()}
        missing = sorted(expected_cam_inputs - transformer_inputs)
        if missing:
            raise ValueError(
                "Transformer ONNX input mismatch. "
                f"Missing inputs: {missing}. "
                f"Transformer inputs: {sorted(transformer_inputs)}"
            )

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0)
        return np.ascontiguousarray(image)

    def predict_action_chunk(self, observation_frame: dict[str, np.ndarray]) -> np.ndarray:
        state_key = "observation.state"
        if state_key not in observation_frame:
            raise KeyError(f"Missing required state key: {state_key}")

        state = np.expand_dims(observation_frame[state_key].astype(np.float32), axis=0)
        state = np.ascontiguousarray(state)

        cam_features: dict[str, np.ndarray] = {}
        for camera_name in self.camera_names:
            if camera_name not in observation_frame:
                raise KeyError(
                    f"Missing required camera key {camera_name!r} in observation_frame. "
                    f"Available keys: {sorted(observation_frame)}"
                )
            image_input = self._prepare_image(observation_frame[camera_name])
            cam_features[
                f"cam_features_{camera_name.removeprefix('observation.images.')}"
            ] = self.vision_sessions[camera_name].run(None, {"image": image_input})[0]

        transformer_inputs = {"state": state, **cam_features}
        actions = self.transformer_session.run(None, transformer_inputs)[0]  # (B, chunk_size, action_dim)
        return actions

    def select_action(self, observation_frame: dict[str, np.ndarray]) -> np.ndarray:
        if self.temporal_ensembler is not None:
            actions_np = self.predict_action_chunk(observation_frame)
            action = self.temporal_ensembler.update(actions_np)  # (B, action_dim)
            return action.squeeze(0)

        if len(self._action_queue) == 0:
            actions_np = self.predict_action_chunk(observation_frame)[:, : self.config.n_action_steps]
            self._action_queue.extend(list(actions_np.transpose(1, 0, 2)))

        action_np = self._action_queue.popleft()  # (1, action_dim)
        return action_np.squeeze(0)


@dataclass
class ACTONNXOnlineConfig:
    # This script only supports ACT. Use ACTConfig directly to avoid draccus ChoiceRegistry
    # decoding errors when passing --policy.* overrides without an explicit --policy.type.
    policy: ACTConfig = field(
        default_factory=ACTConfig,
        metadata={"help": "Policy config. You can omit --policy.path and pass --policy.* overrides."},
    )
    robot: RobotConfig | None = None

    task: str = field(default="", metadata={"help": "Task description for policy inference."})
    duration: float = field(default=30.0, metadata={"help": "Run duration in seconds."})
    fps: float = field(default=10.0, metadata={"help": "Control loop frequency in Hz."})
    dry_run: bool = field(default=False, metadata={"help": "Run inference without sending actions to the robot."})
    log_every_n_steps: int = field(default=10, metadata={"help": "How often to log loop timing and actions."})

    onnx_model_dir: str | None = field(
        default=None,
        metadata={"help": "Directory containing exported ACT ONNX files."},
    )
    transformer_model_name: str = field(default="act_transformer.onnx")
    onnx_providers: list[str] = field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        metadata={"help": "ONNX Runtime execution providers, in priority order."},
    )
    onnx_intra_op_num_threads: int | None = field(default=None)
    onnx_inter_op_num_threads: int | None = field(default=None)

    def __post_init__(self) -> None:
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = ACTConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path

        if self.robot is None:
            raise ValueError("Robot configuration must be provided.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


@parser.wrap()
def demo_cli(cfg: ACTONNXOnlineConfig) -> None:
    init_logging()

    logger.info("Initializing robot: %s", cfg.robot.type if cfg.robot is not None else "<unknown>")
    robot = make_robot_from_config(cfg.robot)
    runner = ONNXACTRunner(cfg)

    observation_features = hw_to_dataset_features(robot.observation_features, "observation")
    action_features = hw_to_dataset_features(robot.action_features, "action")
    dataset_features = combine_feature_dicts(observation_features, action_features)

    robot_observation_processor = make_default_robot_observation_processor()
    robot_action_processor = make_default_robot_action_processor()

    robot.connect()
    robot.reset()
    runner.reset()

    logger.info(
        "Starting ACT ONNX demo (fps=%.2f, duration=%.1fs, dry_run=%s)",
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

            action = runner.select_action(observation_frame)
            action_dict = _make_robot_action_numpy(action, dataset_features)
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

