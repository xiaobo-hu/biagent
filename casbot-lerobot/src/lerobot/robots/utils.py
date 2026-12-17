# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
from pprint import pformat
from typing import cast, Any, Tuple, Dict
import numpy as np

from lerobot.utils.import_utils import make_device_from_device_class

from .config import RobotConfig
from .robot import Robot


def make_robot_from_config(config: RobotConfig) -> Robot:
    # TODO(Steven): Consider just using the make_device_from_device_class for all types
    if config.type == "koch_follower":
        from .koch_follower import KochFollower

        return KochFollower(config)
    elif config.type == "omx_follower":
        from .omx_follower import OmxFollower

        return OmxFollower(config)
    elif config.type == "so100_follower":
        from .so_follower import SO100Follower

        return SO100Follower(config)
    elif config.type == "so101_follower":
        from .so_follower import SO101Follower

        return SO101Follower(config)
    elif config.type == "lekiwi":
        from .lekiwi import LeKiwi

        return LeKiwi(config)
    elif config.type == "hope_jr_hand":
        from .hope_jr import HopeJrHand

        return HopeJrHand(config)
    elif config.type == "hope_jr_arm":
        from .hope_jr import HopeJrArm

        return HopeJrArm(config)
    elif config.type == "bi_so_follower":
        from .bi_so_follower import BiSOFollower

        return BiSOFollower(config)
    elif config.type == "reachy2":
        from .reachy2 import Reachy2Robot

        return Reachy2Robot(config)
    elif config.type == "openarm_follower":
        from .openarm_follower import OpenArmFollower

        return OpenArmFollower(config)
    elif config.type == "bi_openarm_follower":
        from .bi_openarm_follower import BiOpenArmFollower

        return BiOpenArmFollower(config)
    elif config.type == "mock_robot":
        from tests.mocks.mock_robot import MockRobot

        return MockRobot(config)
    else:
        try:
            return cast(Robot, make_device_from_device_class(config))
        except Exception as e:
            raise ValueError(f"Error creating robot with config {config}: {e}") from e


# TODO(pepijn): Move to pipeline step to make sure we don't have to do this in the robot code and send action to robot is clean for use in dataset
def ensure_safe_goal_position(
    goal_present_pos: dict[str, tuple[float, float]], max_relative_target: float | dict[str, float]
) -> dict[str, float]:
    """Caps relative action target magnitude for safety."""

    if isinstance(max_relative_target, float):
        diff_cap = dict.fromkeys(goal_present_pos, max_relative_target)
    elif isinstance(max_relative_target, dict):
        if not set(goal_present_pos) == set(max_relative_target):
            raise ValueError("max_relative_target keys must match those of goal_present_pos.")
        diff_cap = max_relative_target
    else:
        raise TypeError(max_relative_target)

    warnings_dict = {}
    safe_goal_positions = {}
    for key, (goal_pos, present_pos) in goal_present_pos.items():
        diff = goal_pos - present_pos
        max_diff = diff_cap[key]
        safe_diff = min(diff, max_diff)
        safe_diff = max(safe_diff, -max_diff)
        safe_goal_pos = present_pos + safe_diff
        safe_goal_positions[key] = safe_goal_pos
        if abs(safe_goal_pos - goal_pos) > 1e-4:
            warnings_dict[key] = {
                "original goal_pos": goal_pos,
                "safe goal_pos": safe_goal_pos,
            }

    if warnings_dict:
        logging.warning(
            "Relative goal position magnitude had to be clamped to be safe.\n"
            f"{pformat(warnings_dict, indent=4)}"
        )

    return safe_goal_positions

class NumpyBridge:
    """
    Minimal cv_bridge-like converter for common ROS Image encodings used by your cameras:
      - rgb8   -> uint8  HxWx3
      - 16UC1  -> uint16 HxW
    Also supports: bgr8, mono8, mono16, 8UC1, 8UC3, 16UC1

    desired_encoding:
      - "passthrough" (default)
      - "rgb8", "bgr8" (swap channels)
      - "mono8" (from rgb/bgr via luma approx)
      - "16UC1" (passthrough only; no depth scaling here)
    """

    _ENC: Dict[str, Tuple[np.dtype, int]] = {
        "rgb8": (np.uint8, 3),
        "bgr8": (np.uint8, 3),
        "mono8": (np.uint8, 1),
        "mono16": (np.uint16, 1),
        "16uc1": (np.uint16, 1),
        "8uc1": (np.uint8, 1),
        "8uc3": (np.uint8, 3),
    }

    def imgmsg_to_cv2(self, img_msg: Any, desired_encoding: str = "passthrough") -> np.ndarray:
        enc = str(getattr(img_msg, "encoding", "")).strip()
        key = enc.lower()

        if key not in self._ENC:
            raise ValueError(f"Unsupported encoding: {enc} (supported: {list(self._ENC.keys())})")

        dtype, channels = self._ENC[key]
        h = int(img_msg.height)
        w = int(img_msg.width)
        step = int(img_msg.step)

        itemsize = np.dtype(dtype).itemsize
        bytes_per_pixel = itemsize * channels
        min_step = w * bytes_per_pixel
        if step < min_step:
            raise ValueError(f"Invalid step={step}, expected at least {min_step} for {enc} ({w}x{h}).")

        data = img_msg.data  # bytes/bytearray/memoryview
        if not isinstance(data, (bytes, bytearray, memoryview)):
            data = bytes(data)

        need = step * h
        if len(data) < need:
            raise ValueError(f"Buffer too small: len(data)={len(data)} < step*height={need}")

        # Build 2D array including padding
        row_elems = step // itemsize
        arr = np.frombuffer(data, dtype=dtype, count=row_elems * h).reshape(h, row_elems)

        # Crop padding to actual content
        valid_elems = w * channels
        arr = arr[:, :valid_elems]

        # Reshape to image
        if channels == 1:
            img = arr.reshape(h, w)
        else:
            img = arr.reshape(h, w, channels)

        # Endianness handling for 16-bit (depth)
        is_bigendian = bool(int(getattr(img_msg, "is_bigendian", 0)))
        if itemsize > 1:
            # If msg endian differs from host, swap
            if is_bigendian == np.little_endian:
                img = img.byteswap().newbyteorder()

        if desired_encoding is None or desired_encoding == "" or desired_encoding == "passthrough":
            return img

        return self._convert(img, src=key, dst=str(desired_encoding).lower())

    def _convert(self, img: np.ndarray, src: str, dst: str) -> np.ndarray:
        # Identity-ish
        if dst == src:
            return img

        # rgb <-> bgr
        if (src, dst) in (("rgb8", "bgr8"), ("bgr8", "rgb8")):
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"Expected 3-channel image for {src}, got shape={img.shape}")
            return img[:, :, ::-1]

        # to mono8
        if dst == "mono8":
            if img.ndim == 2:
                return img.astype(np.uint8, copy=False)

            if img.ndim == 3 and img.shape[2] >= 3:
                c = img[:, :, :3].astype(np.float32)
                # Interpret order by src when known; default assume RGB
                if src == "bgr8":
                    b, g, r = c[:, :, 0], c[:, :, 1], c[:, :, 2]
                else:
                    r, g, b = c[:, :, 0], c[:, :, 1], c[:, :, 2]
                y = 0.299 * r + 0.587 * g + 0.114 * b
                return np.clip(y, 0, 255).astype(np.uint8)

            raise ValueError(f"Cannot convert shape {img.shape} from {src} to mono8")

        # depth passthrough only (no scaling)
        if dst in ("16uc1", "mono16"):
            if img.dtype != np.uint16:
                raise ValueError(f"Refusing to cast {img.dtype} to uint16 implicitly for depth.")
            if img.ndim == 2:
                return img
            if img.ndim == 3 and img.shape[2] == 1:
                return img[:, :, 0]
            raise ValueError(f"Cannot convert shape {img.shape} to 16UC1")

        raise NotImplementedError(f"Conversion {src} -> {dst} not implemented.")
    
# Supports torch.Tensor (detach+cpu required), numpy scalars, and floats
def convert_to_scalar(val):
    if hasattr(val, 'detach'):  # torch.Tensor
        return val.detach().cpu().item()
    elif hasattr(val, 'item'):  # numpy scalar
        return val.item()
    else:  # float or int
        return float(val)


def load_function_from_string(func_str: str, param_name: str = "function"):
    """Load a function from string format 'module.path:function_name'
    
    This utility function dynamically imports a function from a module path.
    It's commonly used for loading builder functions, validators, or callbacks
    specified in configuration files.
    
    Args:
        func_str: Function path in format "module.path:function_name"
                 Example: "my_package.builders:build_request"
        param_name: Parameter name for error messages (default: "function")
    
    Returns:
        The loaded callable function
    
    Raises:
        ValueError: If format is invalid (missing ':')
        ImportError: If module cannot be imported
        AttributeError: If function doesn't exist in the module
    
    Examples:
        >>> builder = load_function_from_string(
        ...     "lerobot.robots.casbot_follower.builders:build_motion_unified_request",
        ...     "service_request_builder"
        ... )
        >>> response_ok = load_function_from_string(
        ...     "my_pkg.validators:check_response",
        ...     "validator"
        ... )
    """
    import importlib
    
    if ':' not in func_str:
        raise ValueError(
            f"Invalid {param_name} format: '{func_str}'. "
            f"Expected format: 'module.path:function_name'"
        )
    
    module_path, func_name = func_str.split(':', 1)
    
    try:
        module = importlib.import_module(module_path)
        func = getattr(module, func_name)
        logging.info(f"Loaded {param_name}: {func_str}")
        return func
    except ImportError as e:
        logging.error(f"Failed to import module '{module_path}' for {param_name}: {e}")
        raise
    except AttributeError as e:
        logging.error(f"Function '{func_name}' not found in module '{module_path}': {e}")
        raise
