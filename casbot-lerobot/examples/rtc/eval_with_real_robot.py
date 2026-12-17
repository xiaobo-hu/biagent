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
Demo script showing how to use Real-Time Chunking (RTC) with action chunking policies on real robots.

This script demonstrates:
1. Creating a robot and policy (SmolVLA, Pi0, etc.) with RTC
2. Consuming actions from the policy while the robot executes
3. Periodically requesting new action chunks in the background using threads
4. Managing action buffers and timing for real-time operation

For simulation environments, see eval_with_simulation.py

Usage:
    # Run RTC with Real robot with RTC
    uv run examples/rtc/eval_with_real_robot.py \
        --policy.path=helper2424/smolvla_check_rtc_last3 \
        --policy.device=mps \
        --rtc.enabled=true \
        --rtc.execution_horizon=20 \
        --robot.type=so100_follower \
        --robot.port=/dev/tty.usbmodem58FA0834591 \
        --robot.id=so100_follower \
        --robot.cameras="{ gripper: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
        --task="Move green small object into the purple platform" \
        --duration=120

    # Run RTC with Real robot without RTC
    uv run examples/rtc/eval_with_real_robot.py \
        --policy.path=helper2424/smolvla_check_rtc_last3 \
        --policy.device=mps \
        --rtc.enabled=false \
        --robot.type=so100_follower \
        --robot.port=/dev/tty.usbmodem58FA0834591 \
        --robot.id=so100_follower \
        --robot.cameras="{ gripper: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
        --task="Move green small object into the purple platform" \
        --duration=120

    # Run RTC with Real robot with pi0.5 policy
    uv run examples/rtc/eval_with_real_robot.py \
        --policy.path=helper2424/pi05_check_rtc \
        --policy.device=mps \
        --rtc.enabled=true \
        --rtc.execution_horizon=20 \
        --robot.type=so100_follower \
        --robot.port=/dev/tty.usbmodem58FA0834591 \
        --robot.id=so100_follower \
        --robot.cameras="{ gripper: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
        --task="Move green small object into the purple platform" \
        --duration=120
"""

import logging
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock, Thread

import torch
from torch import Tensor

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import RTCAttentionSchedule
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.latency_tracker import LatencyTracker
from lerobot.processor.factory import (
    make_default_robot_action_processor,
    make_default_robot_observation_processor,
)
from lerobot.rl.process import ProcessSignalHandler
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_so_follower,
    aloha_follower,
    koch_follower,
    so_follower,
)
from lerobot.robots.utils import make_robot_from_config
from lerobot.utils.constants import OBS_IMAGES
from lerobot.utils.hub import HubMixin
from lerobot.utils.utils import init_logging

# Add the script directory to sys.path for local imports
script_dir = Path(__file__).parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))
# RTC monitoring and visualization
from action_queue_monitor import ActionQueueMonitor
from visualize_merge_history import visualize_each_merge

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional wall-clock telemetry; disabled unless explicitly requested.
_timing_path = os.environ.get('ALOHA_RTC_TIMING_JSONL')
_timing_lock = Lock()
def _timing(event, **values):
    if not _timing_path:
        return
    try:
        row = {'event': event, 'monotonic': time.monotonic(), 'time_unix': time.time(), **values}
        with _timing_lock, open(_timing_path, 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    except (OSError, ValueError) as exc:
        logger.warning('Could not write RTC timing: %s', exc)


class RobotWrapper:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.lock = Lock()

    def get_observation(self) -> dict[str, Tensor]:
        with self.lock:
            return self.robot.get_observation()

    def send_action(self, action: Tensor):
        with self.lock:
            self.robot.send_action(action)

    def observation_features(self) -> list[str]:
        with self.lock:
            return self.robot.observation_features

    def action_features(self) -> list[str]:
        with self.lock:
            return self.robot.action_features


@dataclass
class RTCDemoConfig(HubMixin):
    """Configuration for RTC demo with action chunking policies and real robots."""

    # Policy configuration
    policy: PreTrainedConfig | None = None

    # Robot configuration
    robot: RobotConfig | None = None

    # RTC configuration
    rtc: RTCConfig = field(
        default_factory=lambda: RTCConfig(
            execution_horizon=10,
            max_guidance_weight=1.0,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
        )
    )

    # Demo parameters
    duration: float = 30.0  # Duration to run the demo (seconds)
    fps: float = 10.0  # Action execution frequency (Hz)
    keyboard_control: bool = True  # Listen for Space to pause and resume

    # Compute device
    device: str | None = None  # Device to run on (cuda, cpu, auto)

    # Get new actions horizon. The amount of executed steps after which will be requested new actions.
    # It should be higher than inference delay + execution horizon.
    action_queue_size_to_get_new_actions: int = 30

    # Task to execute
    task: str = field(default="", metadata={"help": "Task to execute"})

    # Whether to visualize the merge history after demo
    visualize_merge_history: bool = field(
        default=False, metadata={"help": "Visualize action queue merge history after demo"}
    )

    # Torch compile configuration
    use_torch_compile: bool = field(
        default=False,
        metadata={"help": "Use torch.compile for faster inference (PyTorch 2.0+)"},
    )

    torch_compile_backend: str = field(
        default="inductor",
        metadata={"help": "Backend for torch.compile (inductor, aot_eager, cudagraphs)"},
    )

    torch_compile_mode: str = field(
        default="default",
        metadata={"help": "Compilation mode (default, reduce-overhead, max-autotune)"},
    )

    torch_compile_disable_cudagraphs: bool = field(
        default=True,
        metadata={
            "help": "Disable CUDA graphs in torch.compile. Required due to in-place tensor "
            "operations in denoising loop (x_t += dt * v_t) which cause tensor aliasing issues."
        },
    )

    def __post_init__(self):
        # HACK: We parse again the cli args here to get the pretrained path if there was one.
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path
        else:
            raise ValueError("Policy path is required")

        # Validate that robot configuration is provided
        if self.robot is None:
            raise ValueError("Robot configuration must be provided")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["policy"]


def is_image_key(k: str) -> bool:
    return k.startswith(OBS_IMAGES)


def get_actions(
    policy,
    robot: RobotWrapper,
    robot_observation_processor,
    action_queue: ActionQueue,
    shutdown_event: Event,
    cfg: RTCDemoConfig,
):
    """Thread function to request action chunks from the policy.

    Args:
        policy: The policy instance (SmolVLA, Pi0, etc.)
        robot: The robot instance for getting observations
        robot_observation_processor: Processor for raw robot observations
        action_queue: Queue to put new action chunks
        shutdown_event: Event to signal shutdown
        cfg: Demo configuration
    """
    try:
        logger.info("[GET_ACTIONS] Starting get actions thread")

        latency_tracker = LatencyTracker()  # Track latency of action chunks
        fps = cfg.fps
        time_per_chunk = 1.0 / fps

        dataset_features = hw_to_dataset_features(robot.observation_features(), "observation")
        policy_device = policy.config.device

        # Load preprocessor and postprocessor from pretrained files
        # The stats are embedded in the processor .safetensors files
        logger.info(f"[GET_ACTIONS] Loading preprocessor/postprocessor from {cfg.policy.pretrained_path}")

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=cfg.policy.pretrained_path,
            dataset_stats=None,  # Will load from pretrained processor files
            preprocessor_overrides={
                "device_processor": {"device": cfg.policy.device},
            },
        )

        logger.info("[GET_ACTIONS] Preprocessor/postprocessor loaded successfully with embedded stats")

        get_actions_threshold = cfg.action_queue_size_to_get_new_actions

        # If RTC is disabled, always consume all actions before requesting new ones
        if not cfg.rtc.enabled:
            get_actions_threshold = 0

        monitor = None
        if cfg.visualize_merge_history:
            monitor = ActionQueueMonitor()
        first_inference = True

        while not shutdown_event.is_set():
            if action_queue.qsize() <= get_actions_threshold:
                current_time = time.perf_counter()
                action_index_before_inference = action_queue.get_action_index()
                prev_actions = action_queue.get_left_over()

                # Estimate delay based on historical inference latency
                estimated_latency = latency_tracker.max()
                estimated_delay = round(estimated_latency / time_per_chunk)
                logger.info(f"[GET_ACTIONS] Estimated delay (from history): {estimated_delay} steps")

                obs = robot.get_observation()
                observation_finished = time.perf_counter()

                # Apply robot observation processor
                obs_processed = robot_observation_processor(obs)

                obs_with_policy_features = build_dataset_frame(
                    dataset_features, obs_processed, prefix="observation"
                )

                for name in obs_with_policy_features:
                    obs_with_policy_features[name] = torch.from_numpy(obs_with_policy_features[name])
                    if "image" in name:
                        obs_with_policy_features[name] = (
                            obs_with_policy_features[name].type(torch.float32) / 255
                        )
                        obs_with_policy_features[name] = (
                            obs_with_policy_features[name].permute(2, 0, 1).contiguous()
                        )
                    obs_with_policy_features[name] = obs_with_policy_features[name].unsqueeze(0)
                    obs_with_policy_features[name] = obs_with_policy_features[name].to(policy_device)

                obs_with_policy_features["task"] = [cfg.task]  # Task should be a list, not a string!
                obs_with_policy_features["robot_type"] = (
                    robot.robot.name if hasattr(robot.robot, "name") else ""
                )

                preproceseded_obs = preprocessor(obs_with_policy_features)
                preprocess_finished = time.perf_counter()

                # Generate actions WITH RTC
                # actions and prev_actions are not postprocessed yet
                start = time.time()
                actions = policy.predict_action_chunk(
                    preproceseded_obs,
                    inference_delay=estimated_delay,
                    prev_chunk_left_over=prev_actions,
                )
                end = time.time()
                predict_finished = time.perf_counter()
                print("consum time ************* :",(end-start)*1000, "ms")

                # Store original actions (before postprocessing) for RTC
                original_actions = actions.squeeze(0).clone()

                postprocessed_actions = postprocessor(actions)

                postprocessed_actions = postprocessed_actions.squeeze(0)
                postprocess_finished = time.perf_counter()

                # Calculate actual delay based on consumed actions during inference
                actual_latency_from_time = time.perf_counter() - current_time
                actual_delay_from_time = math.ceil(actual_latency_from_time / time_per_chunk)

                # First inference takes longer due to GPU initialization, CUDA kernel compilation,
                # and JIT/torch.compile warmup. Log it separately for visibility.
                # The following `actual_latency` will be 0 for the first inference.
                if first_inference:
                    logger.info(
                        f"[GET_ACTIONS] First inference latency: {actual_latency_from_time:.3f}s "
                        f"({actual_delay_from_time} steps)"
                    )
                    first_inference = False
                
                # Use precise queue-based delay for actual merge operation
                action_index_after_inference = action_queue.get_action_index()
                actual_delay = action_index_after_inference - action_index_before_inference
                actual_latency = actual_delay * time_per_chunk
                
                # Log if time-based and queue-based delays differ significantly
                if abs(actual_delay - actual_delay_from_time) > 1:
                    logger.info(
                        f"[GET_ACTIONS] Delay difference: queue-based={actual_delay} ({actual_latency:.3f}s) "
                        f"vs time-based={actual_delay_from_time} ({actual_latency_from_time:.3f}s)"
                    )
                
                latency_tracker.add(actual_latency)

                if cfg.action_queue_size_to_get_new_actions < cfg.rtc.execution_horizon + actual_delay:
                    logger.warning(
                        "[GET_ACTIONS] cfg.action_queue_size_to_get_new_actions Too small, It should be higher than inference delay + execution horizon."
                    )

                # 构建调试信息
                debug_info = {
                    "estimated_delay": estimated_delay,  # 推理前估计的延迟
                    "actual_delay": actual_delay,  # 推理后实际的延迟
                    "action_index_before_inference": action_index_before_inference,
                    "estimated_latency": estimated_latency,  # 估计的延迟时间
                    "actual_latency": actual_latency,  # 实际的延迟时间
                    "prev_actions_length": len(prev_actions) if prev_actions is not None else 0,
                    "execution_horizon": cfg.rtc.execution_horizon,
                    "original_actions_length": len(original_actions),
                    "postprocessed_actions": postprocessed_actions.clone(),
                }
                
                if monitor is not None:
                    monitor.on_before_merge(action_queue, debug_info)
                
                # original_actions will be stored in action_queue.original_queue
                # postprocessed_actions will be stored in action_queue.queue
                action_queue.merge(
                    original_actions, postprocessed_actions, actual_delay, action_index_before_inference
                )
                merge_finished = time.perf_counter()
                _timing('inference', observation_sec=observation_finished-current_time,
                        preprocess_sec=preprocess_finished-observation_finished,
                        predict_call_sec=predict_finished-preprocess_finished,
                        postprocess_sec=postprocess_finished-predict_finished,
                        merge_and_bookkeeping_sec=merge_finished-postprocess_finished,
                        total_sec=merge_finished-current_time, consumed_steps=actual_delay,
                        queue_depth_after=action_queue.qsize())
                
                if monitor is not None:
                    monitor.on_after_merge(action_queue)
            else:
                # Small sleep to prevent busy waiting
                time.sleep(0.1)

        # Save and visualize merge history after demo
        if monitor is not None:
            # Use absolute path based on script location
            root_dir = script_dir.parent.parent / "outputs" / "merge_analysis"
            root_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                file_path = root_dir / "merge_analysis.pt"
                monitor.save_to_file(str(file_path))
                logger.info(f"[GET_ACTIONS] Saved merge history to {file_path}")
                
                visualize_each_merge(monitor.merge_history, str(root_dir))
                logger.info(f"[GET_ACTIONS] Saved merge visualizations to {root_dir}")
            except Exception as e:
                logger.error(f"[GET_ACTIONS] Failed to save/visualize merge history: {e}")
            
        logger.info("[GET_ACTIONS] get actions thread shutting down")
    except Exception as e:
        logger.error(f"[GET_ACTIONS] Fatal exception in get_actions thread: {e}")
        logger.error(traceback.format_exc())
        raise


paused = False


def make_keyboard_listener():
    from pynput import keyboard

    def on_press(key):
        global paused
        if key == keyboard.Key.space:
            paused = not paused
            print("Paused" if paused else "Resumed")

    return keyboard.Listener(on_press=on_press)


def actor_control(
    robot: RobotWrapper,
    robot_action_processor,
    action_queue: ActionQueue,
    shutdown_event: Event,
    cfg: RTCDemoConfig,
):
    """Thread function to execute actions on the robot.

    Args:
        robot: The robot instance
        action_queue: Queue to get actions from
        shutdown_event: Event to signal shutdown
        cfg: Demo configuration
    """
    try:
        logger.info("[ACTOR] Starting actor thread")

        action_count = 0
        action_interval = 1.0 / cfg.fps

        global paused
        while not shutdown_event.is_set():
            if not paused:
                start_time = time.perf_counter()
                # Try to get an action from the queue with timeout
                action = action_queue.get()
                queue_finished = time.perf_counter()
                if action is not None:
                    action = action.cpu()
                    # logger.info(f"Action features length: {len(robot.action_features())}, Action tensor shape: {action.shape}")
                    action_dict = {key: action[i].item() for i, key in enumerate(robot.action_features())}
                    action_processed = robot_action_processor((action_dict, None))
                    action_prepare_finished = time.perf_counter()
                    if shutdown_event.is_set():
                        break
                    robot.send_action(action_processed)
                    send_finished = time.perf_counter()
                    action_count += 1
                    _timing('control', step=action_count, queue_get_sec=queue_finished-start_time,
                            action_prepare_sec=action_prepare_finished-queue_finished,
                            send_call_sec=send_finished-action_prepare_finished,
                            queue_depth=action_queue.qsize())
                else:
                    _timing('queue_empty', queue_get_sec=queue_finished-start_time)
                dt_s = time.perf_counter() - start_time
                time.sleep(max(0, (action_interval - dt_s) - 0.001))
            else:
                time.sleep(1)

        logger.info(f"[ACTOR] Actor thread shutting down. Total actions executed: {action_count}")
    except Exception as e:
        logger.error(f"[ACTOR] Fatal exception in actor_control thread: {e}")
        logger.error(traceback.format_exc())
        raise


def _apply_torch_compile(policy, cfg: RTCDemoConfig):
    """Apply torch.compile to the policy's predict_action_chunk method.

    Args:
        policy: Policy instance to compile
        cfg: Configuration containing torch compile settings

    Returns:
        Policy with compiled predict_action_chunk method
    """

    # PI models handle their own compilation
    if policy.type == "pi05" or policy.type == "pi0":
        return policy

    try:
        # Check if torch.compile is available (PyTorch 2.0+)
        if not hasattr(torch, "compile"):
            logger.warning(
                f"torch.compile is not available. Requires PyTorch 2.0+. "
                f"Current version: {torch.__version__}. Skipping compilation."
            )
            return policy

        logger.info("Applying torch.compile to predict_action_chunk...")
        logger.info(f"  Backend: {cfg.torch_compile_backend}")
        logger.info(f"  Mode: {cfg.torch_compile_mode}")
        logger.info(f"  Disable CUDA graphs: {cfg.torch_compile_disable_cudagraphs}")

        # Compile the predict_action_chunk method
        # - CUDA graphs disabled to prevent tensor aliasing from in-place ops (x_t += dt * v_t)
        compile_kwargs = {
            "backend": cfg.torch_compile_backend,
            "mode": cfg.torch_compile_mode,
        }

        # Disable CUDA graphs if requested (prevents tensor aliasing issues)
        if cfg.torch_compile_disable_cudagraphs:
            compile_kwargs["options"] = {"triton.cudagraphs": False}

        original_method = policy.predict_action_chunk
        compiled_method = torch.compile(original_method, **compile_kwargs)
        policy.predict_action_chunk = compiled_method
        logger.info("✓ Successfully compiled predict_action_chunk")

    except Exception as e:
        logger.error(f"Failed to apply torch.compile: {e}")
        logger.warning("Continuing without torch.compile")

    return policy


@parser.wrap()
def demo_cli(cfg: RTCDemoConfig):
    """Main entry point for RTC demo with draccus configuration."""

    # Initialize logging
    init_logging()

    logger.info(f"Using device: {cfg.device}")

    # Setup signal handler for graceful shutdown
    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown_event = signal_handler.shutdown_event

    listener = make_keyboard_listener() if cfg.keyboard_control else None
    if shutdown_event.is_set():
        return

    # Create robot
    logger.info(f"Initializing robot: {cfg.robot.type}")
    robot = make_robot_from_config(cfg.robot)
    robot.connect()
    if shutdown_event.is_set():
        robot.disconnect()
        return

    policy_class = get_policy_class(cfg.policy.type)

    # Load config and set compile_model for pi0/pi05 models
    config = PreTrainedConfig.from_pretrained(cfg.policy.pretrained_path)

    if cfg.policy.type == "pi05" or cfg.policy.type == "pi0":
        config.compile_model = cfg.use_torch_compile

    if config.use_peft:
        from peft import PeftConfig, PeftModel

        peft_pretrained_path = cfg.policy.pretrained_path
        peft_config = PeftConfig.from_pretrained(peft_pretrained_path)

        policy = policy_class.from_pretrained(
            pretrained_name_or_path=peft_config.base_model_name_or_path, config=config
        )
        policy = PeftModel.from_pretrained(policy, peft_pretrained_path, config=peft_config)
    else:
        policy = policy_class.from_pretrained(cfg.policy.pretrained_path, config=config)

    # Turn on RTC
    policy.config.rtc_config = cfg.rtc

    # Init RTC processort, as by default if RTC disabled in the config
    # The processor won't be created
    policy.init_rtc_processor()

    assert policy.name in ["smolvla", "pi05", "pi0"], "Only smolvla, pi05, and pi0 are supported for RTC"

    policy = policy.to(cfg.device)
    policy.eval()

    # Apply torch.compile to predict_action_chunk method if enabled
    if cfg.use_torch_compile:
        policy = _apply_torch_compile(policy, cfg)

    robot_wrapper = RobotWrapper(robot)

    # Create robot observation processor
    robot_observation_processor = make_default_robot_observation_processor()
    robot_action_processor = make_default_robot_action_processor()

    # Create action queue for communication between threads
    action_queue = ActionQueue(cfg.rtc)
    worker_errors = SimpleQueue()

    def run_worker(worker, *args):
        try:
            worker(*args)
        except Exception as error:
            if not shutdown_event.is_set():
                worker_errors.put(error)
                shutdown_event.set()

    # Run chunk prediction and action execution independently.
    get_actions_thread = Thread(
        target=run_worker,
        args=(get_actions, policy, robot_wrapper, robot_observation_processor, action_queue, shutdown_event, cfg),
        daemon=True,
        name="GetActions",
    )
    actor_thread = Thread(
        target=run_worker,
        args=(actor_control, robot_wrapper, robot_action_processor, action_queue, shutdown_event, cfg),
        daemon=True,
        name="Actor",
    )
    workers = (get_actions_thread, actor_thread)

    try:
        if shutdown_event.is_set():
            return
        if listener is not None:
            listener.start()
        for worker in workers:
            worker.start()
            logger.info("Started %s thread", worker.name)

        logger.info("Running demo for %s seconds...", cfg.duration)
        start_time = time.monotonic()
        deadline = start_time + cfg.duration
        while (remaining := deadline - time.monotonic()) > 0:
            if shutdown_event.wait(timeout=min(remaining, 1.0)):
                break
            if int(time.monotonic() - start_time) % 5 == 0:
                logger.info("[MAIN] Action queue size: %s", action_queue.qsize())
    finally:
        shutdown_event.set()
        if listener is not None and listener.is_alive():
            listener.stop()
            listener.join(timeout=1.0)
        for worker in workers:
            if worker.is_alive():
                logger.info("Waiting for %s thread to finish...", worker.name)
                worker.join()
        robot.disconnect()
        logger.info("Robot disconnected")

    # rospy can close its transports before forwarding a stop signal to our handler.
    if signal_handler.counter == 0 and not worker_errors.empty():
        raise RuntimeError("RTC execution worker failed") from worker_errors.get()

    logger.info("Cleanup completed")


if __name__ == "__main__":
    demo_cli()
    logging.info("RTC demo finished")
