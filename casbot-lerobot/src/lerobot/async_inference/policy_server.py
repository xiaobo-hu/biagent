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
Example:
```shell
python -m lerobot.async_inference.policy_server \
     --host=127.0.0.1 \
     --port=8080 \
     --fps=25 \ # only for debugging
     --inference_latency=0.033 \
     --obs_queue_timeout=1
```
"""

import logging
import pickle  # nosec
import signal
import threading
import time
import traceback
import gc
from concurrent import futures
from dataclasses import asdict
from pprint import pformat
from queue import Empty, Queue
from typing import Any

import draccus
import grpc
import torch

from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
)
from lerobot.transport import (
    services_pb2,  # type: ignore
    services_pb2_grpc,  # type: ignore
)
from lerobot.async_inference.utils_no_torch import receive_bytes_in_chunks

from lerobot.async_inference.configs import PolicyServerConfig, RemotePolicyConfig
from lerobot.async_inference.constants import SUPPORTED_POLICIES
from lerobot.async_inference.helpers_client import (
    FPSTracker,
    TimedAction,
    TimedObservation,
    get_logger,
)
from lerobot.async_inference.helpers_server import (
    Observation,
    observations_similar,
    raw_observation_to_observation,
)


class PolicyServer(services_pb2_grpc.AsyncInferenceServicer):
    prefix = "policy_server"
    logger = get_logger(prefix, console_level="INFO")

    def __init__(self, config: PolicyServerConfig):
        self.config = config
        self.shutdown_event = threading.Event()

        # FPS measurement
        self.fps_tracker = FPSTracker(target_fps=config.fps)

        self.observation_queue = Queue(maxsize=1)

        self._predicted_timesteps_lock = threading.Lock()
        self._predicted_timesteps = set()

        self.last_processed_obs = None

        # RTC: Maintain action history on server side
        self._action_history_lock = threading.Lock()
        self._original_actions: list[TimedAction] = []  # Before postprocessing (for RTC)
        self._postprocessed_actions: list[TimedAction] = []  # After postprocessing (for execution)

        # Attributes will be set by SendPolicyInstructions
        self.device = None
        self.policy_type = None
        self.lerobot_features = None
        self.actions_per_chunk = None
        self.policy = None
        self.preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None
        self.postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None
        self._session_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self.last_seen: float | None = None

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    @property
    def policy_image_features(self):
        return self.policy.config.image_features

    def _reset_server(self, cleanup_gpu: bool = False) -> None:
        """Flushes server state when new client connects."""
        # only running inference on the latest observation received by the server
        self.shutdown_event.set()

        # Wait for in-flight inference to finish before dropping references.
        with self._inference_lock:
            while not self.observation_queue.empty():
                _ = self.observation_queue.get_nowait()
            self.observation_queue = Queue(maxsize=1)

            with self._predicted_timesteps_lock:
                self._predicted_timesteps = set()

            with self._action_history_lock:
                self._original_actions = []
                self._postprocessed_actions = []

            self.last_processed_obs = None

            if torch.cuda.is_available():
                dev = torch.device(self.device if self.device is not None else "cuda")
                self.logger.info(
                    f"GPU memory (before cleanup) "
                    f"allocated={torch.cuda.memory_allocated(dev) / 1024**2:.2f} MB "
                    f"reserved={torch.cuda.memory_reserved(dev) / 1024**2:.2f} MB"
                )

            if cleanup_gpu:
                # Drop strong references first, then trigger Python and CUDA cleanup.
                policy_ref = self.policy
                preprocessor_ref = self.preprocessor
                postprocessor_ref = self.postprocessor

                self.policy = None
                self.preprocessor = None
                self.postprocessor = None

                del policy_ref
                del preprocessor_ref
                del postprocessor_ref

                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()

            if torch.cuda.is_available():
                dev = torch.device(self.device if self.device is not None else "cuda")
                self.logger.info(
                    f"GPU memory (after cleanup) "
                    f"allocated={torch.cuda.memory_allocated(dev) / 1024**2:.2f} MB "
                    f"reserved={torch.cuda.memory_reserved(dev) / 1024**2:.2f} MB"
                )

    def Ready(self, request, context):  # noqa: N802
        client_id = context.peer()
        self.logger.info(f"Client {client_id} connected and ready")
        self._reset_server(cleanup_gpu=False)
        self.shutdown_event.clear()
        with self._session_lock:
            self.last_seen = time.time()

        return services_pb2.Empty()

    def Heartbeat(self, request_iterator, context):  # noqa: N802
        client_id = context.peer()
        self.logger.info(f"Heartbeat stream opened: {client_id}")
        try:
            for _ in request_iterator:
                if not context.is_active():
                    break
                with self._session_lock:
                    self.last_seen = time.time()
        except Exception as exc:
            self.logger.warning(f"Heartbeat stream error from {client_id}: {exc}")
        finally:
            self.logger.warning(f"Heartbeat stream closed: {client_id}, cleaning up")
            self._reset_server(cleanup_gpu=True)
            self.logger.warning(f"Cleanup complete")

        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        """Receive policy instructions from the robot client"""

        if not self.running:
            self.logger.warning("Server is not running. Ignoring policy instructions.")
            return services_pb2.Empty()

        client_id = context.peer()

        policy_specs = pickle.loads(request.data)  # nosec

        if not isinstance(policy_specs, RemotePolicyConfig):
            raise TypeError(f"Policy specs must be a RemotePolicyConfig. Got {type(policy_specs)}")

        if policy_specs.policy_type not in SUPPORTED_POLICIES:
            raise ValueError(
                f"Policy type {policy_specs.policy_type} not supported. "
                f"Supported policies: {SUPPORTED_POLICIES}"
            )

        self.logger.info(
            f"Receiving policy instructions from {client_id} | "
            f"Policy type: {policy_specs.policy_type} | "
            f"Pretrained name or path: {policy_specs.pretrained_name_or_path} | "
            f"Actions per chunk: {policy_specs.actions_per_chunk} | "
            f"Device: {policy_specs.device} | "
            f"RTC enabled: {policy_specs.rtc_config.enabled}"
        )

        self.device = policy_specs.device
        self.policy_type = policy_specs.policy_type  # act, pi0, etc.
        self.lerobot_features = policy_specs.lerobot_features
        self.actions_per_chunk = policy_specs.actions_per_chunk

        policy_class = get_policy_class(self.policy_type)

        start = time.perf_counter()
        with self._inference_lock:
            self.policy = policy_class.from_pretrained(policy_specs.pretrained_name_or_path)
            self.policy.config.rtc_config = policy_specs.rtc_config
            # self.policy.config.temporal_ensemble_coeff = 0.01 # HACK, ACT needs

            # Init RTC processort, as by default if RTC disabled in the config
            # The processor won't be created
            self.policy.init_rtc_processor() # HACK, ACT doesn't need
            self.policy.to(self.device)

            # Load preprocessor and postprocessor, overriding device to match requested device
            device_override = {"device": self.device}
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                self.policy.config,
                pretrained_path=policy_specs.pretrained_name_or_path,
                preprocessor_overrides={
                    "device_processor": device_override,
                    "rename_observations_processor": {"rename_map": policy_specs.rename_map},
                },
                postprocessor_overrides={"device_processor": device_override},
            )

        end = time.perf_counter()

        self.logger.info(f"Time taken to put policy on {self.device}: {end - start:.4f} seconds")

        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):  # noqa: N802
        """Receive observations from the robot client"""
        client_id = context.peer()
        self.logger.debug(f"Receiving observations from {client_id}")

        receive_time = time.time()  # comparing timestamps so need time.time()
        start_deserialize = time.perf_counter()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, self.logger
        )  # blocking call while looping over request_iterator
        timed_observation = pickle.loads(received_bytes)  # nosec
        deserialize_time = time.perf_counter() - start_deserialize

        self.logger.info("="*30+f"Received observation #{timed_observation.get_timestep()}"+"="*30)

        obs_timestep = timed_observation.get_timestep()
        obs_timestamp = timed_observation.get_timestamp()

        # Calculate FPS metrics
        fps_metrics = self.fps_tracker.calculate_fps_metrics(obs_timestamp)

        self.logger.debug(
            f"Received observation #{obs_timestep} | "
            f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "  # fps at which observations are received from client
            f"Target: {fps_metrics['target_fps']:.2f} | "
            f"One-way latency: {(receive_time - obs_timestamp) * 1000:.2f}ms"
        )

        self.logger.info(
            f"Server timestamp: {receive_time:.6f} | "
            f"Client timestamp: {obs_timestamp:.6f} | "
            f"Deserialization time: {deserialize_time:.6f}s"
        )

        if not self._enqueue_observation(
            timed_observation  # wrapping a RawObservation
        ):
            self.logger.info(f"Observation #{obs_timestep} has been filtered out")

        self.logger.info(f"Observation queue size: {self.observation_queue.qsize()}")
        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        """Returns actions to the robot client. Actions are sent as a single
        chunk, containing multiple actions."""
        client_id = context.peer()
        self.logger.debug(f"Client {client_id} connected for action streaming")

        # Generate action based on the most recent observation and its timestep
        try:
            getactions_starts = time.perf_counter()
            obs = self.observation_queue.get(timeout=self.config.obs_queue_timeout)
            self.logger.info(
                f"Running inference for observation #{obs.get_timestep()} (must_go: {obs.must_go})"
            )

            with self._predicted_timesteps_lock:
                self._predicted_timesteps.add(obs.get_timestep())

            with self._inference_lock:
                start_time = time.perf_counter()
                action_chunk = self._predict_action_chunk(obs)
                inference_time = time.perf_counter() - start_time

                start_time = time.perf_counter()
                actions_bytes = pickle.dumps(action_chunk)  # nosec
                serialize_time = time.perf_counter() - start_time

            # Create and return the action chunk
            actions = services_pb2.Actions(data=actions_bytes)

            self.logger.info(
                f"Action chunk #{obs.get_timestep()} generated | "
                f"Action length: {len(action_chunk)} | "
                f"Inference pipeline time: {1000*inference_time:.2f}ms | "
                f"Serialization time: {1000*serialize_time:.2f}ms | "
                f"Total time: {1000*(inference_time + serialize_time):.2f}ms"
            )

            time.sleep(
                max(0, self.config.inference_latency - max(0, time.perf_counter() - getactions_starts))
            )  # sleep controls inference latency

            return actions

        except Empty:  # no observation added to queue in obs_queue_timeout
            return services_pb2.Empty()

        except Exception as e:
            self.logger.error(f"Error in StreamActions: {e}")
            self.logger.error(f"Full traceback:\n{traceback.format_exc()}")

            return services_pb2.Empty()

    def _obs_sanity_checks(self, obs: TimedObservation, previous_obs: TimedObservation) -> bool:
        """Check if the observation is valid to be processed by the policy"""
        with self._predicted_timesteps_lock:
            predicted_timesteps = self._predicted_timesteps

        if obs.get_timestep() in predicted_timesteps:
            self.logger.debug(f"Skipping observation #{obs.get_timestep()} - Timestep predicted already!")
            return False

        ## unnecessary, especially for precision manipulation
        # elif observations_similar(obs, previous_obs, lerobot_features=self.lerobot_features):
        #     self.logger.debug(
        #         f"Skipping observation #{obs.get_timestep()} - Observation too similar to last obs predicted!"
        #     )
        #     return False

        else:
            return True

    def _enqueue_observation(self, obs: TimedObservation) -> bool:
        """Enqueue an observation if it must go through processing, otherwise skip it.
        Observations not in queue are never run through the policy network"""

        if (
            obs.must_go
            or self.last_processed_obs is None
            or self._obs_sanity_checks(obs, self.last_processed_obs)
        ):
            last_obs = self.last_processed_obs.get_timestep() if self.last_processed_obs else "None"
            self.logger.debug(
                f"Enqueuing observation. Must go: {obs.must_go} | Last processed obs: {last_obs}"
            )

            # If queue is full, get the old observation to make room
            if self.observation_queue.full():
                # pops from queue
                _ = self.observation_queue.get_nowait()
                self.logger.debug("Observation queue was full, removed oldest observation")

            # Now put the new observation (never blocks as queue is non-full here)
            self.observation_queue.put(obs)
            return True

        return False

    def _time_action_chunk(self, t_0: float, action_chunk: list[torch.Tensor], i_0: int, to_numpy: bool = False) -> list[TimedAction]:
        """Turn a chunk of actions into a list of TimedAction instances.
        
        Args:
            t_0: Base timestamp
            action_chunk: List of action tensors or numpy arrays
            i_0: Base timestep index
            to_numpy: If True, convert tensors to numpy arrays for client
        """
        if to_numpy:
            # Convert to numpy for client (no torch dependency needed)
            return [
                TimedAction(
                    timestamp=t_0 + i * self.config.environment_dt,
                    timestep=i_0 + i,
                    action=action.cpu().numpy() if hasattr(action, 'cpu') else action
                )
                for i, action in enumerate(action_chunk)
            ]
        else:
            # Keep as tensors for server-side RTC processing
            return [
                TimedAction(timestamp=t_0 + i * self.config.environment_dt, timestep=i_0 + i, action=action)
                for i, action in enumerate(action_chunk)
            ]

    def _get_prev_chunk_left_over(self, latest_action_timestep: int) -> torch.Tensor | None:
        """Extract prev_chunk_left_over from action history based on client's latest action.
        
        Only extracts if RTC is enabled on the client side.
        
        Args:
            latest_action_timestep: The timestep of the latest action executed by client
            
        Returns:
            Remaining original actions from previous chunk, or None if not available or RTC disabled
        """            
        # Only lock when accessing shared variable
        with self._action_history_lock:
            if not self._original_actions:
                return None
            
            # Copy the list to work with outside the lock
            original_actions_copy = list(self._original_actions)
        
        # Find actions with timestep > latest_action_timestep (outside lock)
        remaining_actions = [
            action for action in original_actions_copy 
            if action.get_timestep() > latest_action_timestep
        ]
        
        if not remaining_actions:
            return None
        
        # Stack action tensors (outside lock)
        action_tensors = torch.stack([action.get_action() for action in remaining_actions])
        
        self.logger.debug(
            f"[RTC] Extracted prev_chunk_left_over: {len(remaining_actions)} actions "
            f"(timesteps > {latest_action_timestep})"
        )
        
        return action_tensors

    def _get_action_chunk(
        self, 
        observation: dict[str, torch.Tensor],
        inference_delay: int,
        latest_action_timestep: int
    ) -> torch.Tensor:
        """Get an action chunk from the policy.
        
        Args:
            observation: Preprocessed observation
            inference_delay: Inference delay for RTC
            latest_action_timestep: Timestep of the latest action executed by client
            
        Returns:
            Action chunk tensor of shape (B, chunk_size, action_dim)
        """
        # Always prepare RTC parameters (policy will decide whether to use them)
        prev_chunk_left_over = self._get_prev_chunk_left_over(latest_action_timestep)
        
        # Log RTC parameters for debugging
        self.logger.debug(
            f"RTC params: enabled={self.policy.config.rtc_config.enabled if self.policy.config.rtc_config else False}, "
            f"inference_delay={inference_delay}, "
            f"latest_action={latest_action_timestep}, "
            f"prev_chunk shape={prev_chunk_left_over.shape if prev_chunk_left_over is not None else None}"
        )
        
        # Always pass all parameters - policy decides internally whether to use them
        chunk = self.policy.predict_action_chunk(
            observation,
            inference_delay=inference_delay, # HACK, ACT doesn't need
            prev_chunk_left_over=prev_chunk_left_over # HACK, ACT doesn't need
        )
        
        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)  # adding batch dimension, now shape is (B, chunk_size, action_dim)

        return chunk[:, : self.actions_per_chunk, :]

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """Predict an action chunk based on an observation.

        Pipeline:
        1. Convert raw observation to LeRobot format
        2. Apply preprocessor (tokenization, normalization, batching, device placement)
        3. Run policy inference to get action chunk (with RTC if provided)
        4. Apply postprocessor (unnormalization, device movement)
        5. Convert to TimedAction list
        """
        """1. Prepare observation"""
        start_convert_observation = time.perf_counter()
        observation: Observation = raw_observation_to_observation(
            observation_t.get_observation(),
            self.lerobot_features,
            self.policy_image_features,
        )
        convert_observation_time = time.perf_counter() - start_convert_observation

        """2. Apply preprocessor"""
        start_preprocess = time.perf_counter()
        observation = self.preprocessor(observation)
        self.last_processed_obs: TimedObservation = observation_t
        preprocessing_time = time.perf_counter() - start_preprocess

        """3. Get action chunk (with RTC if provided)"""
        start_model_inference = time.perf_counter()
        inference_delay = observation_t.inference_delay
        latest_action_timestep = observation_t.get_timestep()
        action_tensor = self._get_action_chunk(observation, inference_delay, latest_action_timestep)
        model_inference_time = time.perf_counter() - start_model_inference
        self.logger.debug(f"Action shape: {action_tensor.shape}")
        
        # Store original actions for RTC (before postprocessing)
        original_actions = action_tensor.squeeze(0).clone()

        """4. Apply postprocessor"""
        # Apply postprocessor (handles unnormalization and device movement)
        # Postprocessor expects (B, action_dim) per action, but we have (B, chunk_size, action_dim)
        # So we process each action in the chunk individually
        start_postprocess = time.perf_counter()
        _, chunk_size, _ = action_tensor.shape

        # Process each action in the chunk
        processed_actions = []
        for i in range(chunk_size):
            # Extract action at timestep i: (B, action_dim)
            single_action = action_tensor[:, i, :]
            processed_action = self.postprocessor(single_action)
            processed_actions.append(processed_action)

        # Stack back to (B, chunk_size, action_dim), then remove batch dim
        action_tensor = torch.stack(processed_actions, dim=1).squeeze(0)
        self.logger.debug(f"Postprocessed action shape: {action_tensor.shape}")

        # Move to CPU for serialization and network transfer (will be sent to client)
        action_tensor = action_tensor.detach().cpu()

        """5. Convert to TimedAction list and update action history"""
        # Convert to numpy for client (no torch dependency needed)
        postprocessed_chunk = self._time_action_chunk(
            observation_t.get_timestamp(), list(action_tensor), observation_t.get_timestep(), to_numpy=True
        )
        
        # Create original actions list (before postprocessing)
        # Keep original_actions as tensors on GPU for server-side RTC computation
        original_chunk = self._time_action_chunk(
            observation_t.get_timestamp(), list(original_actions.detach()), observation_t.get_timestep(), to_numpy=False
        )
        
        # Update server-side action history
        with self._action_history_lock:
            self._original_actions = original_chunk
            self._postprocessed_actions = postprocessed_chunk
        
        postprocess_stops = time.perf_counter()
        postprocessing_time = postprocess_stops - start_postprocess

        pipeline_total_time = postprocess_stops - start_convert_observation

        self.logger.debug(
            f"Observation #{observation_t.get_timestep()} | "
            f"Generated {chunk_size} actions | "
            f"Convert observation time: {1000 * convert_observation_time:.2f}ms | "
            f"Preprocessing time: {1000 * preprocessing_time:.2f}ms | "
            f"Model inference time: {1000 * model_inference_time:.2f}ms | "
            f"Postprocessing time: {1000 * postprocessing_time:.2f}ms | "
            f"Pipeline total time: {1000 * pipeline_total_time:.2f}ms"
        )

        # Return only postprocessed actions (no need to send original to client)
        return postprocessed_chunk

    def stop(self):
        """Stop the server"""
        self._reset_server()
        self.logger.info("Server stopping...")


@draccus.wrap()
def serve(cfg: PolicyServerConfig):
    """Start the PolicyServer with the given configuration.

    Args:
        config: PolicyServerConfig instance. If None, uses default configuration.
    """
    logging.info(pformat(asdict(cfg)))

    # Create the server instance first
    policy_server = PolicyServer(cfg)

    # Setup and start gRPC server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")

    # Setup signal handler for graceful shutdown
    def signal_handler(sig, frame):
        policy_server.logger.info(f"Received signal {sig}, shutting down gracefully...")
        policy_server.stop()
        server.stop(grace=5)  # 5 seconds grace period for in-flight requests
    
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # kill command

    policy_server.logger.info(f"PolicyServer started on {cfg.host}:{cfg.port}")
    server.start()

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        policy_server.logger.info("KeyboardInterrupt received, shutting down...")
        policy_server.stop()
        server.stop(grace=5)

    policy_server.logger.info("Server terminated")


if __name__ == "__main__":
    serve()
