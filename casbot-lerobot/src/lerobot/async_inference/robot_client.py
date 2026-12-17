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
Example command:
```shell
python src/lerobot/async_inference/robot_client.py \
    --robot.type=aloha_follower \
    --robot.id=aloha_follower \
    --rtc.enable=true \
    --rtc.execution_horizon=25 \
    --rtc.max_guidance_weight=10.0 \
    --fps=25 \
    --chunk_size_threshold=0.6 \
    --task="lay the messy shirt flat on the table and then fold it neatly" \
    --server_address=127.0.0.1:8080 \
    --policy_type=pi05 \
    --pretrained_name_or_path=user/model \
    --policy_device=gpu \
    --client_device=gpu \
    --actions_per_chunk=50 \
    --aggregate_fn_name=latest_only \
    --debug_visualize_queue_size=True
```
"""

import logging
import pickle  # nosec
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pprint import pformat
from queue import Queue
from typing import Any

import draccus
import grpc

# Import RTCConfig directly from rtc directory to avoid loading policies/__init__.py
# which triggers torch imports.
from pathlib import Path
import sys
rtc_dir = Path(__file__).parent.parent / "policies" / "rtc"
if str(rtc_dir) not in sys.path:
    sys.path.insert(0, str(rtc_dir))
from latency_tracker import LatencyTracker

from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    make_robot_from_config,
)

try:
    from lerobot.robots import casbot_follower  # noqa: F401
except ImportError:
    logging.warning("Failed to import casbot_follower - ROS2 dependencies may not be available")
try:
    from lerobot.robots import aloha_follower  # noqa: F401
except ImportError:
    logging.warning("Failed to import aloha_follower - ROS1 dependencies may not be available")

from lerobot.transport import (
    services_pb2,  # type: ignore
    services_pb2_grpc,  # type: ignore
)
from lerobot.async_inference.utils_no_torch import grpc_channel_options, send_bytes_in_chunks

from lerobot.async_inference.configs import RobotClientConfig, RemotePolicyConfig
from lerobot.async_inference.constants import SUPPORTED_ROBOTS
from lerobot.async_inference.helpers_client import (
    Action,
    FPSTracker,
    RawObservation,
    TimedAction,
    TimedObservation,
    get_logger,
    map_robot_keys_to_lerobot_features,
    visualize_action_queue_size,
)


class RobotClient:
    prefix = "robot_client"
    logger = get_logger(prefix)

    def __init__(self, config: RobotClientConfig):
        """Initialize RobotClient with unified configuration.

        Args:
            config: RobotClientConfig containing all configuration parameters
        """
        # Store configuration
        self.config = config
        self.robot = make_robot_from_config(config.robot)
        self.robot.connect()
        self.robot.reset()

        lerobot_features = map_robot_keys_to_lerobot_features(self.robot)

        # Use environment variable if server_address is not provided in config
        self.server_address = config.server_address

        self.policy_config = RemotePolicyConfig(
            config.policy_type,
            config.pretrained_name_or_path,
            lerobot_features,
            config.actions_per_chunk,
            config.policy_device,
            rtc_config=config.rtc,
        )
        self.channel = grpc.insecure_channel(
            self.server_address, grpc_channel_options(initial_backoff=f"{config.environment_dt:.4f}s")
        )
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)
        self.logger.info(f"Initializing client to connect to server at {self.server_address}")

        self.shutdown_event = threading.Event()
        self.heartbeat_thread: threading.Thread | None = None

        # Initialize client side variables
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        self.action_chunk_size = -1

        self._chunk_size_threshold = config.chunk_size_threshold

        self.action_queue = Queue()
        self.action_queue_lock = threading.Lock()  # Protect queue operations
        
        # RTC: Track latency if enabled
        if config.rtc.enabled:
            self.latency_tracker = LatencyTracker()
            self.logger.info("RTC enabled: Using LatencyTracker for E2E latency measurement")
        else:
            self.latency_tracker = None
            self.logger.info("RTC disabled")
        
        self.action_queue_size = []
        self.start_barrier = threading.Barrier(2)  # 2 threads: action receiver, control loop

        # FPS measurement
        self.fps_tracker = FPSTracker(target_fps=self.config.fps)

        self.logger.info("Robot connected and ready")

        # Observation sending control: track if we're waiting for actions from server
        self.waiting_for_actions_lock = threading.Lock()
        self.waiting_for_actions = False  # True when observation sent but actions not received yet

        # Use an event for thread-safe coordination
        self.must_go = threading.Event()
        self.must_go.set()  # Initially set - observations qualify for direct processing

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    def start(self):
        """Start the robot client and connect to the policy server"""
        try:
            # client-server handshake
            start_time = time.perf_counter()
            self.stub.Ready(services_pb2.Empty())
            end_time = time.perf_counter()
            self.logger.debug(f"Connected to policy server in {end_time - start_time:.4f}s")

            # send policy instructions
            policy_config_bytes = pickle.dumps(self.policy_config)
            policy_setup = services_pb2.PolicySetup(data=policy_config_bytes)

            self.logger.info("Sending policy instructions to policy server")
            self.logger.debug(
                f"Policy type: {self.policy_config.policy_type} | "
                f"Pretrained name or path: {self.policy_config.pretrained_name_or_path} | "
                f"Device: {self.policy_config.device}"
            )

            self.stub.SendPolicyInstructions(policy_setup)

            self.shutdown_event.clear()

            # Start long-lived heartbeat stream to bind server session lifecycle to this client.
            self.heartbeat_thread = threading.Thread(target=self._run_heartbeat, daemon=True)
            self.heartbeat_thread.start()

            return True

        except grpc.RpcError as e:
            self.logger.error(f"Failed to connect to policy server: {e}")
            return False

    def stop(self):
        """Stop the robot client"""
        self.shutdown_event.set()

        if self.heartbeat_thread is not None:
            self.heartbeat_thread.join(timeout=2.0)
            self.heartbeat_thread = None

        self.robot.disconnect()
        self.logger.debug("Robot disconnected")

        self.channel.close()
        self.logger.debug("Client stopped, channel closed")

    def _heartbeat_request_iterator(self):
        """Yield heartbeat messages for a long-lived client stream."""
        while self.running:
            yield services_pb2.Empty()
            time.sleep(1.0)

    def _run_heartbeat(self):
        """Keep a long-lived heartbeat stream open while the client is running."""
        self.logger.info("Heartbeat thread starting")
        try:
            self.stub.Heartbeat(self._heartbeat_request_iterator())
            self.logger.info("Heartbeat stream ended")
        except grpc.RpcError as e:
            if self.running:
                self.logger.error(f"Heartbeat stream failed: {e}")
            else:
                self.logger.debug(f"Heartbeat stream closed during shutdown: {e}")

    def send_observation(
        self,
        obs: TimedObservation,
    ) -> bool:
        """Send observation to the policy server.
        Returns True if the observation was sent successfully, False otherwise."""
        if not self.running:
            raise RuntimeError("Client not running. Run RobotClient.start() before sending observations.")

        if not isinstance(obs, TimedObservation):
            raise ValueError("Input observation needs to be a TimedObservation!")

        # Add RTC parameters if enabled
        if self.config.rtc.enabled:
            # Estimate delay based on historical inference latency
            estimated_latency = self.latency_tracker.max()
            estimated_delay = round(estimated_latency / self.config.environment_dt)
            obs.inference_delay = estimated_delay

        start_time = time.perf_counter()
        observation_bytes = pickle.dumps(obs)
        serialize_time = time.perf_counter() - start_time
        self.logger.debug(f"Observation serialization time: {serialize_time:.6f}s")

        try:
            observation_iterator = send_bytes_in_chunks(
                observation_bytes,
                services_pb2.Observation,
                logger=self.logger,
                silent=True,
            )
            _ = self.stub.SendObservations(observation_iterator)
            obs_timestep = obs.get_timestep()
            self.logger.info("="*30+f"Sent observation #{obs_timestep}"+"="*30)
            if self.config.rtc.enabled:
                self.logger.info(f"Estimated inference delay: {obs.inference_delay} steps")
            # Mark that we're waiting for actions from this observation
            with self.waiting_for_actions_lock:
                self.waiting_for_actions = True

            return True

        except grpc.RpcError as e:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e}")
            return False

    def _inspect_action_queue(self):
        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()
            timestamps = sorted([action.get_timestep() for action in self.action_queue.queue])
        self.logger.debug(f"Queue size: {queue_size}, Queue contents: {timestamps}")
        return queue_size, timestamps

    def _aggregate_action_queues(
        self,
        incoming_actions: list[TimedAction],
        aggregate_fn: Callable[[Action, Action], Action] | None = None,
    ):
        """Finds the same timestep actions in the queue and aggregates them using the aggregate_fn"""
        if aggregate_fn is None:
            # default aggregate function: take the latest action
            def aggregate_fn(x1, x2):
                return x2

        future_action_queue = Queue()
        with self.action_queue_lock:
            internal_queue = self.action_queue.queue

        current_action_queue = {action.get_timestep(): action.get_action() for action in internal_queue}

        for new_action in incoming_actions:
            with self.latest_action_lock:
                latest_action = self.latest_action

            # New action is older than the latest action in the queue, skip it
            if new_action.get_timestep() <= latest_action:
                continue

            # If the new action's timestep is not in the current action queue, add it directly
            elif new_action.get_timestep() not in current_action_queue:
                future_action_queue.put(new_action)
                continue

            # If the new action's timestep is in the current action queue, aggregate it
            # TODO: There is probably a way to do this with broadcasting of the two action tensors
            future_action_queue.put(
                TimedAction(
                    timestamp=new_action.get_timestamp(),
                    timestep=new_action.get_timestep(),
                    action=aggregate_fn(
                        current_action_queue[new_action.get_timestep()], new_action.get_action()
                    ),
                )
            )

        with self.action_queue_lock:
            self.action_queue = future_action_queue

    def receive_actions(self, verbose: bool = False):
        """Receive actions from the policy server"""
        # Wait at barrier for synchronized start
        self.start_barrier.wait()
        self.logger.info("Action receiving thread starting")

        while self.running:
            try:
                # Use StreamActions to get a stream of actions from the server
                actions_chunk = self.stub.GetActions(services_pb2.Empty())
                if len(actions_chunk.data) == 0:
                    continue  # received `Empty` from server, wait for next call

                receive_time = time.time()  # Use time.time() for latency calculation

                # Deserialize bytes back into list[TimedAction]
                deserialize_start = time.perf_counter()
                timed_actions = pickle.loads(actions_chunk.data)  # nosec
                deserialize_time = time.perf_counter() - deserialize_start
                self.logger.debug(f"Deserialization time for action chunk: {1000*deserialize_time:.2f}ms")

                self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))

                # Calculate E2E latency if we have matching observations
                if len(timed_actions) > 0 and verbose:
                    with self.latest_action_lock:
                        latest_action = self.latest_action
                    actual_delay = latest_action-timed_actions[0].get_timestep()
                    self.logger.debug(
                        f"Latest action: {latest_action} | "
                        f"First incoming action: {timed_actions[0].get_timestep()} | "
                        f"Actual delay: {actual_delay} steps"
                    )

                    if self.config.rtc.enabled:
                        # The first inference usually takes longer, but actual_delay is 0. So we can successfully ignore the large latency.
                        self.latency_tracker.add(actual_delay*self.config.environment_dt)

                    # Get queue state before changes
                    old_size, old_timesteps = self._inspect_action_queue()
                    if not old_timesteps:
                        old_timesteps = [latest_action]  # queue was empty

                    # Log incoming actions
                    incoming_timesteps = [a.get_timestep() for a in timed_actions]

                    first_action_timestep = timed_actions[0].get_timestep()
                    action_turnaround_latency = (receive_time - timed_actions[0].get_timestamp()) * 1000

                    self.logger.info(
                        f"Received action chunk for observation #{first_action_timestep} | "
                        # f"Latest action: {latest_action} | "
                        # f"Incoming actions: {incoming_timesteps[0]}:{incoming_timesteps[-1]} | "
                        f"Obs -> Action (E2E) time: {action_turnaround_latency:.2f}ms | "
                        f"Delayed steps: {actual_delay} | "
                        f"Deserialization time: {1000*deserialize_time:.2f}ms"
                    )

                # Update action queue
                start_time = time.perf_counter()
                self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)
                queue_update_time = time.perf_counter() - start_time

                # Clear waiting flag - we got the actions!
                with self.waiting_for_actions_lock:
                    self.waiting_for_actions = False

                self.must_go.set()  # after receiving actions, next empty queue triggers must-go processing!

                if verbose:
                    # Get queue state after changes
                    new_size, new_timesteps = self._inspect_action_queue()

                    with self.latest_action_lock:
                        latest_action = self.latest_action

                    self.logger.info(
                        f"Latest action: {latest_action} | "
                        f"Remaining action steps: {old_timesteps[0]}:{old_timesteps[-1]} | "
                        f"Incoming action steps: {incoming_timesteps[0]}:{incoming_timesteps[-1]} | "
                        f"Updated action steps: {new_timesteps[0]}:{new_timesteps[-1]}"
                    )
                    self.logger.debug(
                        f"Queue update complete ({queue_update_time:.6f}s) | "
                        f"Before: {old_size} items | "
                        f"After: {new_size} items | "
                    )

            except grpc.RpcError as e:
                self.logger.error(f"Error receiving actions: {e}")

    def actions_available(self):
        """Check if there are actions available in the queue"""
        with self.action_queue_lock:
            return not self.action_queue.empty()

    def _action_array_to_action_dict(self, action: Action) -> dict[str, float]:
        return {
            key: float(action[i])  # Convert numpy scalar to Python float
            for i, key in enumerate(self.robot.action_features)
        }

    def control_loop_action(self, verbose: bool = False) -> dict[str, Any]:
        """Reading and performing actions in local queue"""

        # Lock only for queue operations
        get_start = time.perf_counter()
        with self.action_queue_lock:
            self.action_queue_size.append(self.action_queue.qsize())
            # Get action from queue
            timed_action = self.action_queue.get_nowait()
        get_end = time.perf_counter() - get_start

        _performed_action = self.robot.send_action(
            self._action_array_to_action_dict(timed_action.get_action())
        )
        with self.latest_action_lock:
            self.latest_action = timed_action.get_timestep()

        if verbose:
            with self.action_queue_lock:
                current_queue_size = self.action_queue.qsize()

            self.logger.debug(
                f"Ts={timed_action.get_timestamp()} | "
                f"Action #{timed_action.get_timestep()} performed | "
                f"Queue size: {current_queue_size}"
            )

            self.logger.debug(
                f"Popping action from queue to perform took {get_end:.6f}s | Queue size: {current_queue_size}"
            )

        return _performed_action

    def _ready_to_send_observation(self):
        """Flags when the client is ready to send an observation.
        
        Smart sending strategy:
        1. Don't send if already waiting for actions from previous observation
        2. Always send if chunk_size not yet known (initial case)
        3. Send if queue is running low (<= threshold% of chunk size)
        """
        # Get queue size first for logging
        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()
        # Check if already waiting for actions (highest priority)
        with self.waiting_for_actions_lock:
            waiting_for_actions = self.waiting_for_actions
        
        # Avoid sending the same observation multiple times
        if waiting_for_actions:
            ready = False
            reason = "Already waiting for actions from previous observation"
        # Handle initial case when chunk_size not yet known
        elif self.action_chunk_size <= 0:
            ready = True
            reason = "Initial observation (chunk_size unknown)"
        else:
            # Send if queue running low (<= threshold% of chunk size)
            ratio = queue_size / self.action_chunk_size
            if ratio <= self._chunk_size_threshold:
                ready = True
                reason = f"Queue low ({queue_size}/{self.action_chunk_size} = {ratio:.2f} <= {self._chunk_size_threshold})"
            else:
                ready = False
                reason = f"Queue sufficient ({queue_size}/{self.action_chunk_size} = {ratio:.2f})"
        
        self.logger.debug(
            f"Ready to send observation: {ready} | "
            f"Queue size: {queue_size} | "
            f"Chunk size: {self.action_chunk_size} | "
            f"Reason: {reason}"
        )
        return ready

    def control_loop_observation(self, task: str, verbose: bool = False) -> RawObservation:
        try:
            # Get serialized observation bytes from the function
            start_time = time.perf_counter()

            raw_observation: RawObservation = self.robot.get_observation()
            raw_observation["task"] = task

            with self.latest_action_lock:
                latest_action = self.latest_action

            observation = TimedObservation(
                timestamp=time.time(),  # need time.time() to compare timestamps across client and server
                observation=raw_observation,
                timestep=max(latest_action, 0),
            )

            obs_capture_time = time.perf_counter() - start_time

            # If there are no actions left in the queue, the observation must go through processing!
            with self.action_queue_lock:
                observation.must_go = self.must_go.is_set() and self.action_queue.empty()
                current_queue_size = self.action_queue.qsize()

            _ = self.send_observation(observation)

            self.logger.debug(f"QUEUE SIZE: {current_queue_size} (Must go: {observation.must_go})")
            if observation.must_go:
                # must-go event will be set again after receiving actions
                self.must_go.clear()

            if verbose:
                # Calculate comprehensive FPS metrics
                fps_metrics = self.fps_tracker.calculate_fps_metrics(observation.get_timestamp())

                self.logger.info(
                    f"Obs #{observation.get_timestep()} | "
                    f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "
                    f"Target: {fps_metrics['target_fps']:.2f}"
                )

                self.logger.debug(
                    f"Ts={observation.get_timestamp():.6f} | Capturing observation took {obs_capture_time:.6f}s"
                )

            return raw_observation

        except Exception as e:
            self.logger.error(f"Error in observation sender: {e}")

    def control_loop(self, task: str, verbose: bool = False) -> tuple[RawObservation, Action]:
        """Combined function for executing actions and streaming observations"""
        # Wait at barrier for synchronized start
        self.start_barrier.wait()
        self.logger.info("Control loop thread starting")

        _performed_action = None
        _captured_observation = None

        while self.running:
            control_loop_start = time.perf_counter()
            """Control loop: (1) Performing actions, when available"""
            if self.actions_available():
                _performed_action = self.control_loop_action(verbose)

            """Control loop: (2) Streaming observations to the remote policy server"""
            if self._ready_to_send_observation():
                _captured_observation = self.control_loop_observation(task, verbose)

            self.logger.debug(f"Control loop (ms): {(time.perf_counter() - control_loop_start) * 1000:.2f}")
            # Dynamically adjust sleep time to maintain the desired control frequency
            time.sleep(max(0, self.config.environment_dt - (time.perf_counter() - control_loop_start)))

        return _captured_observation, _performed_action


@draccus.wrap()
def async_client(cfg: RobotClientConfig):
    logging.info(pformat(asdict(cfg)))

    if cfg.robot.type not in SUPPORTED_ROBOTS:
        raise ValueError(f"Robot {cfg.robot.type} not yet supported!")

    client = RobotClient(cfg)
    
    # Setup signal handler for graceful shutdown
    def signal_handler(sig, frame):
        client.logger.info(f"Received signal {sig}, shutting down gracefully...")
        client.stop()
    
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # kill command

    if client.start():
        client.logger.info("Starting action receiver thread...")

        # Create and start action receiver thread
        action_receiver_thread = threading.Thread(target=client.receive_actions, args=(True,), daemon=True)

        # Start action receiver thread
        action_receiver_thread.start()

        try:
            # The main thread runs the control loop
            client.control_loop(task=cfg.task)

        except KeyboardInterrupt:
            client.logger.info("KeyboardInterrupt received, shutting down...")
        finally:
            client.stop()
            action_receiver_thread.join()
            if cfg.debug_visualize_queue_size:
                visualize_action_queue_size(client.action_queue_size)
            client.logger.info("Client stopped")


if __name__ == "__main__":
    async_client()  # run the client
