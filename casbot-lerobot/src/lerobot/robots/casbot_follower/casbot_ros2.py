"""
ROS2 Robot Operator - Generic Extensible Version

Design Principles:
1. Fully configurable camera count/names
2. Unified state/command topic management
3. Modular component configuration (arm/base/camera)
4. Flexible message type support
5. Configurable time synchronization strategy
"""

import copy
import importlib
import math
import threading
import time
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable, Tuple
from enum import Enum

import numpy as np
import cv2
from lerobot.robots.utils import NumpyBridge

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import Header
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Image, CompressedImage

from message_filters import Subscriber, ApproximateTimeSynchronizer

from crb_ros_msg.msg import UpperJointData

# =========================
# Enums
# =========================

class SyncMode(Enum):
    """Time elapsed synchronization mode"""
    SYNCHRONIZED = "synchronized"  # Strictly synchronize all sensors
    LATEST = "latest"  # Use latest available data
    INTERPOLATED = "interpolated"  # Time elapsed interpolation


# =========================
# Camera Config
# =========================

@dataclass
@dataclass
class ROS2CameraConfig:
    """Single camera configuration"""
    rgb_topic: str
    rgb_msg_module: str = "sensor_msgs.msg"
    rgb_msg_name: str = "Image"
    
    depth_topic: Optional[str] = None
    depth_msg_module: str = "sensor_msgs.msg"
    depth_msg_name: str = "Image"
    use_depth: bool = False
    
    # Optional camera intrinsics, extrinsics, etc.
    camera_info_topic: Optional[str] = None
    transform_frame: Optional[str] = None


@dataclass
class CameraSystemConfig:
    """Camera system configuration"""
    cameras: Dict[str, ROS2CameraConfig] = field(default_factory=dict)  # {camera_name: ROS2CameraConfig}
    
    # Synchronization configuration
    sync_mode: SyncMode = SyncMode.SYNCHRONIZED
    sync_queue_size: int = 50
    sync_slop: float = 0.03  # seconds
    
    # QoS
    qos_depth: int = 10
    qos_reliability: str = "best_effort"  # "best_effort" or "reliable"


# =========================
# State/Command Config
# =========================

@dataclass
class StateCommandConfig:
    """Unified state/command configuration"""
    # State subscription, command publishing
    state_topic: str
    command_topic: str
    # Message types (dynamic loading like service)
    state_msg_module: str = "sensor_msgs.msg"
    state_msg_name: str = "JointState"
    command_msg_module: str = "sensor_msgs.msg"
    command_msg_name: str = "JointState"
    # Command builder for custom message types
    # (msg_type, dict) -> ROS message: constructs command message from dictionary
    # If provided, this overrides the default _dict_to_ros_msg conversion
    command_builder: Optional[Callable[[Any, dict], Any]] = None
    
    # State interpolator for custom message types
    # (msg0, msg1, t0, t1, t) -> interpolated_msg
    # If provided, this overrides the default isinstance() type checking
    state_interpolator: Optional[Callable[[Any, Any, float, float, float], Any]] = None
    
    # Buffer configuration
    buffer_size: int = 2000
    
    # QoS
    state_qos_depth: int = 100
    command_qos_depth: int = 10
    qos_reliability: str = "reliable"  # "best_effort" or "reliable"
    
    # Interpolation configuration
    enable_state_interpolation: bool = True
    interpolation_tolerance: float = 0.05  # seconds
    
    # Continuous control configuration (for smooth motion)
    enable_continuous_control: bool = False
    max_step_sizes: Optional[list[float]] = None  # Maximum step size per degree of freedom


@dataclass
class RobotModuleConfig:
    """Robot module configuration(can be arm, base, or any other module)"""
    module_name: str  # Module identifier, e.g. "arm", "base", "gripper"
    config: StateCommandConfig
    enabled: bool = True


# =========================
# Main Robot Config
# =========================

@dataclass
class Ros2RobotConfig:
    """
    Generic ROS2 robot configuration
    
    Design Principles:
    - All configurations are optional, supports partial functionality
    - Modular design for easy extension
    - No assumptions about specific robot structure
    """
    # -------------------------
    # Camera system
    # -------------------------
    camera_system: Optional[CameraSystemConfig] = None
    
    # -------------------------
    # Robot modules (arm, base, etc.)
    # -------------------------
    modules: Dict[str, RobotModuleConfig] = field(default_factory=dict)
    
    # -------------------------
    # General configuration
    # -------------------------
    node_name: str = "ros2_robot_operator"
    publish_rate: int = 40
    
    # -------------------------
    # Executor
    # -------------------------
    auto_start_executor: bool = True
    executor_num_threads: int = 4
    
    # -------------------------
    # initialization
    # -------------------------
    # {module_name: {}}
    init_pose: Optional[Dict[str, Dict[str, float]]] = None
    init_function: Optional[Dict[str, Callable[[Any, str, dict[str, float], Any], bool]]] = None
    init_config: Optional[Dict[str, Any]] = None
    
    @classmethod
    def create_simple_dual_arm_config(cls, 
                                       camera_topics: Dict[str, str],  # {name: rgb_topic}
                                       state_topic: str,
                                       command_topic: str) -> "Ros2RobotConfig":
        """
        Factory method to quickly create simple dual-arm configuration
        
        Args:
            camera_topics: {camera_name: rgb_topic, ...}
            state_topic: unified state topic
            command_topic: unified command topic
        """
        # Camera configuration
        cameras = {
            name: ROS2CameraConfig(rgb_topic=topic)
            for name, topic in camera_topics.items()
        }
        camera_system = CameraSystemConfig(cameras=cameras)
        
        # Robot module configuration
        robot_module = RobotModuleConfig(
            module_name="robot",
            config=StateCommandConfig(
                state_topic=state_topic,
                command_topic=command_topic,
            )
        )
        
        return cls(
            camera_system=camera_system,
            modules={"robot": robot_module}
        )
    
    @classmethod
    def create_modular_config(cls,
                             camera_configs: Dict[str, ROS2CameraConfig],
                             module_configs: Dict[str, StateCommandConfig]) -> "Ros2RobotConfig":
        """
        create fully modular configuration
        
        Args:
            camera_configs: {camera_name: ROS2CameraConfig}
            module_configs: {module_name: StateCommandConfig}
        """
        camera_system = CameraSystemConfig(cameras=camera_configs)
        
        modules = {
            name: RobotModuleConfig(module_name=name, config=config)
            for name, config in module_configs.items()
        }
        
        return cls(
            camera_system=camera_system,
            modules=modules
        )


# =========================
# Data Containers
# =========================

@dataclass
class StampedMessage:
    """Generic timestamped message"""
    t: float
    msg: Any


@dataclass
class SyncedCameraFrame:
    """Synchronized camera frame"""
    t: float
    images: Dict[str, np.ndarray]  # {camera_name: rgb_image}
    depth_images: Optional[Dict[str, np.ndarray]] = None  # {camera_name: depth_image}
    timestamps: Optional[Dict[str, float]] = None  # {camera_name: timestamp} Original timestamp for each camera


@dataclass
class RobotState:
    """Complete robot state"""
    timestamp: float
    camera_frame: Optional[SyncedCameraFrame] = None
    module_states: Dict[str, Any] = field(default_factory=dict)  # {module_name: state_msg}


# =========================
# Time elapsed helpers
# =========================

def ros_time_to_sec(stamp) -> float:
    """Convert ROS timestamp to seconds"""
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


# =========================
# Generic buffers
# =========================

class TimeOrderedBuffer:
    """Time elapsed-ordered buffer"""
    def __init__(
        self,
        maxlen: int = 2000,
        logger=None,
        interpolator: Optional[Callable] = None,
    ):
        self._buffer = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._last_returned_time: Optional[float] = None  # Record the last returned timestamp
        self._logger = logger  # Optional logger
        self._interpolator = interpolator  # Custom interpolation function
        self._interpolation_warning_emitted = False

    def append(self, item: StampedMessage):
        with self._lock:
            self._buffer.append(item)

    def clear(self):
        with self._lock:
            self._buffer.clear()
            self._last_returned_time = None

    def __len__(self):
        with self._lock:
            return len(self._buffer)

    def latest(self, only_new: bool = False) -> Optional[StampedMessage]:
        """
        Get latest data
        
        Args:
            only_new: If True, only return unread new data; if False, always return latest data
        
        Returns:
            Latest StampedMessage, returns None if no new data (when only_new=True)
        """
        with self._lock:
            if not self._buffer:
                return None
            
            latest_item = self._buffer[-1]
            
            # If only new data is requested, check timestamp
            if only_new:
                if self._last_returned_time is not None:
                    # Check if it's the same frame (timestamps are same or very close)
                    if abs(latest_item.t - self._last_returned_time) < 1e-6:
                        return None  # Same frame, return None
            
            # Update last returned timestamp
            self._last_returned_time = latest_item.t
            return latest_item

    def snapshot(self) -> list[StampedMessage]:
        with self._lock:
            return list(self._buffer)

    def interpolate_at(self, t: float, tolerance: float = 0.05) -> Optional[Any]:
        """interpolate at specified time point"""
        items = self.snapshot()
        if not items:
            if self._logger:
                self._logger.debug(f"[BUFFER] Empty buffer for interpolation at t={t:.6f}")
            return None

        if (
            not self._interpolation_warning_emitted
            and self._logger
            and self._interpolator is None
            and not isinstance(items[0].msg, JointState)
        ):
            self._interpolation_warning_emitted = True
            self._logger.warning(
                f"Buffer contains message type '{type(items[0].msg).__name__}' "
                f"which is not JointState and no custom interpolator provided. "
                f"Interpolation will degrade to returning nearest frame. "
                f"Consider providing a state_interpolator in StateCommandConfig."
            )
        
        times = [x.t for x in items]
        
        # print buffer info
        if self._logger:
            self._logger.debug(f"[BUFFER] Interpolating at t={t:.6f}, buffer: n={len(items)}, "
                  f"t_range=[{times[0]:.6f}, {times[-1]:.6f}], span={times[-1]-times[0]:.6f}s")
        
        # Boundary check
        if t < times[0]:
            dt = times[0] - t
            if self._logger:
                self._logger.debug(f"[BUFFER] Target time {t:.6f} is before buffer start {times[0]:.6f} (dt={dt:.6f}s)")
            if abs(dt) > tolerance:
                return None
            if self._logger:
                self._logger.debug(f"[BUFFER] Using first item (within tolerance)")
            return copy.deepcopy(items[0].msg)
        
        if t > times[-1]:
            dt = t - times[-1]
            if self._logger:
                self._logger.debug(f"[BUFFER] Target time {t:.6f} is after buffer end {times[-1]:.6f} (dt={dt:.6f}s)")
            if abs(dt) > tolerance:
                return None
            if self._logger:
                self._logger.debug(f"[BUFFER] Using last item (within tolerance)")
            return copy.deepcopy(items[-1].msg)
        
        # Binary search
        idx = bisect_left(times, t)
        
        # Exact match (absolute error less than 1 microsecond)
        if idx < len(times) and abs(times[idx] - t) <= 1e-6:
            time_diff = abs(times[idx] - t)
            if self._logger:
                self._logger.debug(f"[BUFFER] Exact match found at index {idx} with time={times[idx]:.6f} and time_diff={time_diff:.9f}s")
            return copy.deepcopy(items[idx].msg)
        
        if idx == 0 or idx >= len(items):
            return None
        
        # interpolate
        prev_item = items[idx - 1]
        next_item = items[idx]
        
        if abs(t - prev_item.t) > tolerance and abs(next_item.t - t) > tolerance:
            if self._logger:
                self._logger.debug(f"[BUFFER] Both boundaries exceed tolerance: dt_prev={abs(t-prev_item.t):.6f}s, "
                      f"dt_next={abs(next_item.t-t):.6f}s, tolerance={tolerance:.6f}s")
            return None
        
        
        # Use custom interpolator if provided
        if self._interpolator is not None:
            return self._interpolator(
                prev_item.msg, next_item.msg,
                prev_item.t, next_item.t, t
            )
        
        # Otherwise use built-in type checking
        if isinstance(prev_item.msg, JointState):
            return interpolate_joint_state(
                prev_item.msg, next_item.msg,
                prev_item.t, next_item.t, t,
                logger=self._logger
            )
        else:
            # Interpolation not supported, return nearest
            if abs(t - prev_item.t) < abs(next_item.t - t):
                return copy.deepcopy(prev_item.msg)
            else:
                return copy.deepcopy(next_item.msg)


# =========================
# Interpolation
# =========================

def interpolate_array(a: np.ndarray, b: np.ndarray, ratio: float) -> np.ndarray:
    return a + ratio * (b - a)


def pad_or_trim_array(values: list[float], n: int, fill_value: float = 0.0) -> np.ndarray:
    arr = np.array(list(values), dtype=np.float64)
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    out = np.full((n,), fill_value, dtype=np.float64)
    out[:len(arr)] = arr
    return out


def interpolate_joint_state(msg0: JointState, msg1: JointState, t0: float, t1: float, t: float, logger=None) -> JointState:
    """InterpolateJointState"""
    # print interpolation info: target time and two boundary time points
    if logger:
        logger.debug(f"[INTERP] JointState interpolation: target_t={t:.6f}, t0={t0:.6f}, t1={t1:.6f}, "
              f"dt0={t-t0:.6f}, dt1={t1-t:.6f}, ratio={(t-t0)/(t1-t0) if t1>t0 else 0.0:.3f}")
    out = JointState()
    out.header = Header()
    # Set interpolated timestamp to target time t (this is the actual physical moment the interpolated state corresponds to)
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
    return out


# =========================
# Main Operator
# =========================

class Ros2RobotOperator(Node):
    """
    Generic ROS2 robot operator
    
    Features:
    - Supports arbitrary number of cameras
    - Unified state/command management
    - Modular design
    - Flexible time synchronization strategy
    """
    
    def __init__(self, config: Ros2RobotConfig):
        # Ensure ROS2 is initialized (only initialize once)
        if not rclpy.ok():
            rclpy.init()
        
        self.cfg = config
        super().__init__(self.cfg.node_name)
        
        # Set log level to DEBUG to show detailed info
        # self.get_logger().set_level(rclpy.logging.LoggingSeverity.DEBUG)
        
        self.bridge = NumpyBridge()
        
        # -------------------------
        # Buffers
        # -------------------------
        # Synced camera frame buffer
        self.synced_camera_buffer = TimeOrderedBuffer(
            maxlen=200,
            logger=self.get_logger(),
        )
        
        # Module state buffers
        self.module_buffers: Dict[str, TimeOrderedBuffer] = {}
        for module_name, module_cfg in self.cfg.modules.items():
            if module_cfg.enabled:
                self.module_buffers[module_name] = TimeOrderedBuffer(
                    maxlen=module_cfg.config.buffer_size,
                    logger=self.get_logger(),
                    interpolator=module_cfg.config.state_interpolator
                )
        
        # -------------------------
        # Camera frame tracking
        # -------------------------
        # Track recent frame times for each camera to diagnose sync failures
        # Store a queue of timestamps (not just latest) because ApproximateTimeSynchronizer
        # maintains internal buffers and doesn't simply sync the latest frames
        self.camera_frame_time_queues: Dict[str, deque] = {}
        self.camera_frame_times_lock = threading.Lock()
        self.camera_frame_queue_maxlen = 50  # Match with sync_queue_size
        
        # -------------------------
        # Publishers & Subscribers
        # -------------------------
        self.module_publishers: Dict[str, Any] = {}
        self.module_subscribers: Dict[str, Any] = {}
        
        # -------------------------
        # QoS profiles
        # -------------------------
        self._setup_qos_profiles()

        # -------------------------
        # publish threads
        # -------------------------
        self.publish_threads: Dict[str, threading.Thread] = {}
        self.publish_stop_events: Dict[str, threading.Event] = {}
        
        # -------------------------
        # Init ROS interfaces
        # -------------------------
        if self.cfg.camera_system:
            self._init_camera_system()
        
        self._init_modules()
        
        # -------------------------
        # Executor
        # -------------------------
        self._executor = None # avoid collision with Node.executor
        self._executor_thread = None
        if self.cfg.auto_start_executor:
            self.start_executor()
        
        # -------------------------
        # Control state
        # -------------------------
        self.ctrl_state = False
        self.ctrl_state_lock = threading.Lock()
    
    # =========================
    # Setup
    # =========================
    
    def _setup_qos_profiles(self):
        """Setup QoS profiles"""
        # Camera QoS
        if self.cfg.camera_system:
            reliability = (
                ReliabilityPolicy.BEST_EFFORT 
                if self.cfg.camera_system.qos_reliability == "best_effort"
                else ReliabilityPolicy.RELIABLE
            )
            self.camera_qos = QoSProfile(
                reliability=reliability,
                history=HistoryPolicy.KEEP_LAST,
                depth=self.cfg.camera_system.qos_depth,
            )
        
        # Module QoS (state & command)
        self.module_qos_profiles: Dict[str, Tuple[QoSProfile, QoSProfile]] = {}
        for module_name, module_cfg in self.cfg.modules.items():
            if not module_cfg.enabled:
                continue
            
            state_reliability = (
                ReliabilityPolicy.BEST_EFFORT
                if module_cfg.config.qos_reliability == "best_effort"
                else ReliabilityPolicy.RELIABLE
            )
            
            state_qos = QoSProfile(
                reliability=state_reliability,
                history=HistoryPolicy.KEEP_LAST,
                depth=module_cfg.config.state_qos_depth,
            )
            
            cmd_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=module_cfg.config.command_qos_depth,
            )
            
            self.module_qos_profiles[module_name] = (state_qos, cmd_qos)
    
    def _init_camera_system(self):
        """InitializationCamera system"""
        if not self.cfg.camera_system:
            return
        
        cam_cfg = self.cfg.camera_system
        
        if cam_cfg.sync_mode == SyncMode.SYNCHRONIZED:
            # Use ApproximateTime elapsedSynchronizer
            self._init_synchronized_cameras()
        else:
            # TODO: LATEST or INTERPOLATED mode: subscribe individually, no strict synchronization
            raise NotImplementedError(
                f"Camera sync mode {cam_cfg.sync_mode} is not implemented yet"
            )
            self._init_independent_cameras()
    
    def _init_synchronized_cameras(self):
        """Initialize synchronized cameras"""
        cam_cfg = self.cfg.camera_system
        cameras = cam_cfg.cameras
        
        # RGB subscribers for synchronization
        self.camera_rgb_subscribers = []
        self.camera_names = []  # Save camera name order
        
        # Create individual subscribers to track each camera's latest frame time
        for cam_name, cam in cameras.items():
            # Dynamically load message class based on module/name
            msg_class = self._get_message_class(cam.rgb_msg_module, cam.rgb_msg_name)
            
            # Subscriber for synchronization (message_filters)
            sub = Subscriber(self, msg_class, cam.rgb_topic, qos_profile=self.camera_qos)
            self.camera_rgb_subscribers.append(sub)
            self.camera_names.append(cam_name)
            
            # Individual subscriber to track frame arrival times
            # Initialize queue for this camera
            with self.camera_frame_times_lock:
                self.camera_frame_time_queues[cam_name] = deque(maxlen=self.camera_frame_queue_maxlen)
            
            def create_tracking_callback(name):
                def callback(msg):
                    t = ros_time_to_sec(msg.header.stamp)
                    with self.camera_frame_times_lock:
                        self.camera_frame_time_queues[name].append(t)
                return callback
            
            self.create_subscription(
                msg_class,
                cam.rgb_topic,
                create_tracking_callback(cam_name),
                self.camera_qos
            )
        
        # Depth subscribers (if needed)
        self.camera_depth_subscribers = []
        self.camera_depth_names = []  # Save camera names with depth in order
        has_depth = any(cam.use_depth for cam in cameras.values())
        
        if has_depth:
            for cam_name, cam in cameras.items():
                if cam.use_depth and cam.depth_topic:
                    msg_class = self._get_message_class(cam.depth_msg_module, cam.depth_msg_name)
                    sub = Subscriber(self, msg_class, cam.depth_topic, qos_profile=self.camera_qos)
                    self.camera_depth_subscribers.append(sub)
                    self.camera_depth_names.append(cam_name)
            
            # Synchronize RGB+Depth
            all_subs = self.camera_rgb_subscribers + self.camera_depth_subscribers
            self.camera_sync = ApproximateTimeSynchronizer(
                all_subs,
                queue_size=cam_cfg.sync_queue_size,
                slop=cam_cfg.sync_slop,
            )
            self.camera_sync.registerCallback(self._synced_rgbd_callback)
        else:
            # RGB synchronization only
            self.camera_sync = ApproximateTimeSynchronizer(
                self.camera_rgb_subscribers,
                queue_size=cam_cfg.sync_queue_size,
                slop=cam_cfg.sync_slop,
            )
            self.camera_sync.registerCallback(self._synced_rgb_callback)
    
    def _init_independent_cameras(self):
        """Initialize independent cameras (not strictly synchronized)"""
        # TODO: Implement LATEST/INTERPOLATED modes
        # subscribe individually, get latest or interpolate each time get_frame is called
        pass
    
    def _init_modules(self):
        """Initialize robot modules"""
        for module_name, module_cfg in self.cfg.modules.items():
            if not module_cfg.enabled:
                continue
            
            config = module_cfg.config
            state_qos, cmd_qos = self.module_qos_profiles[module_name]
            
            # subscribe to state
            msg_class = self._get_message_class(config.state_msg_module, config.state_msg_name)
            callback = self._create_state_callback(module_name)
            
            self.module_subscribers[module_name] = self.create_subscription(
                msg_class,
                config.state_topic,
                callback,
                state_qos,
            )
            
            # publish command
            cmd_msg_class = self._get_message_class(config.command_msg_module, config.command_msg_name)
            self.module_publishers[module_name] = self.create_publisher(
                cmd_msg_class,
                config.command_topic,
                cmd_qos,
            )
            
            # Initialize stop event
            self.publish_stop_events[module_name] = threading.Event()
    
    def _get_message_class(self, msg_module: str, msg_name: str):
        """Dynamically load ROS message class
        
        Args:
            msg_module: Module path (e.g., "sensor_msgs.msg")
            msg_name: Message class name (e.g., "JointState")
        
        Returns:
            ROS message class
        
        Raises:
            ImportError: If module cannot be imported
            AttributeError: If class doesn't exist in module
        """
        try:
            module = importlib.import_module(msg_module)
            msg_class = getattr(module, msg_name)
            return msg_class
        except ImportError as e:
            raise ImportError(
                f"Cannot import message module '{msg_module}': {e}"
            )
        except AttributeError as e:
            raise AttributeError(
                f"Module '{msg_module}' has no class '{msg_name}': {e}"
            )
    
    def _create_state_callback(self, module_name: str) -> Callable:
        """create state callback function"""
        def callback(msg):
            t = ros_time_to_sec(msg.header.stamp)
            stamped = StampedMessage(t=t, msg=msg)
            self.module_buffers[module_name].append(stamped)
            self.get_logger().debug(f"Received state for module '{module_name}' at t={t:.6f}")
        return callback
    
    # =========================
    # Camera callbacks
    # =========================
    
    def _convert_image_msg(self, msg, cam_name: str, is_depth: bool = False) -> np.ndarray:
        """
        Convert image message to numpy array
        
        Args:
            msg: Image or CompressedImage message
            cam_name: camera name
            is_depth: Whether it's a depth image
        
        Returns:
            numpy array
        """
        # Determine message type
        if isinstance(msg, CompressedImage):
            # CompressedImage needs decompression
            # Convert compressed data to numpy array
            np_arr = np.frombuffer(msg.data, np.uint8)
            # Decode using OpenCV
            if is_depth:
                # Depth images are usually 16-bit single channel, use IMREAD_UNCHANGED to maintain original format
                img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            else:
                # RGB image
                img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                # # OpenCV default is BGR, convert to RGB
                if img is not None and len(img.shape) == 3 and img.shape[2] == 3:
                   img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            if img is None:
                raise ValueError(f"Failed to decode compressed image from camera '{cam_name}'")
            
            return img
        else:
            # TODO: Normal Image should maintain the same channel order as compressed image
            return self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
    
    def _synced_rgb_callback(self, *msgs):
        """Synchronized RGB callback"""
        # Calculate average timestamp
        timestamps = [ros_time_to_sec(msg.header.stamp) for msg in msgs]
        time_diff = max(timestamps) - min(timestamps)
        avg_t = float(np.mean(timestamps))
        
        # Record timestamp for each camera
        camera_timestamps = {cam_name: t for cam_name, t in zip(self.camera_names, timestamps)}
        
        # print detailed timestamp information
        timestamp_info = ", ".join([f"{name}={t:.6f}" for name, t in camera_timestamps.items()])
        self.get_logger().debug(
            f"Received synced RGB frame: avg_t={avg_t:.6f}, time_diff={time_diff:.6f}s, [{timestamp_info}]",
            # throttle_duration_sec=1.0
        )
        
        # Convert images
        images = {}
        for cam_name, msg in zip(self.camera_names, msgs):
            images[cam_name] = self._convert_image_msg(msg, cam_name, is_depth=False)
        
        frame = SyncedCameraFrame(t=avg_t, images=images, timestamps=camera_timestamps)
        self.synced_camera_buffer.append(StampedMessage(t=avg_t, msg=frame))
    
    def _synced_rgbd_callback(self, *msgs):
        """Synchronized RGBD callback"""
        num_rgb = len(self.camera_names)
        
        rgb_msgs = msgs[:num_rgb]
        depth_msgs = msgs[num_rgb:]
        
        # Calculate average timestamp
        timestamps = [ros_time_to_sec(msg.header.stamp) for msg in msgs]
        time_diff = max(timestamps) - min(timestamps)
        avg_t = float(np.mean(timestamps))
        
        # Record timestamp for each camera/depth
        camera_timestamps = {}
        for cam_name, rgb_msg in zip(self.camera_names, rgb_msgs):
            camera_timestamps[f"{cam_name}_rgb"] = ros_time_to_sec(rgb_msg.header.stamp)
        for cam_name, depth_msg in zip(self.camera_depth_names, depth_msgs):
            camera_timestamps[f"{cam_name}_depth"] = ros_time_to_sec(depth_msg.header.stamp)
        
        # print detailed timestamp information
        timestamp_info = ", ".join([f"{name}={t:.6f}" for name, t in camera_timestamps.items()])
        self.get_logger().info(
            f"Received synced RGBD frame: avg_t={avg_t:.6f}, time_diff={time_diff:.6f}s, [{timestamp_info}]",
            # throttle_duration_sec=1.0
        )
        
        # Convert images
        images = {}
        depth_images = {}
        
        for cam_name, rgb_msg in zip(self.camera_names, rgb_msgs):
            images[cam_name] = self._convert_image_msg(rgb_msg, cam_name, is_depth=False)
        
        for cam_name, depth_msg in zip(self.camera_depth_names, depth_msgs):
            depth_images[cam_name] = self._convert_image_msg(depth_msg, cam_name, is_depth=True)
        
        frame = SyncedCameraFrame(t=avg_t, images=images, depth_images=depth_images if depth_images else None, timestamps=camera_timestamps)
        self.synced_camera_buffer.append(StampedMessage(t=avg_t, msg=frame))
    
    # =========================
    # Public API
    # =========================
    
    def get_state(self) -> Tuple[bool, Optional[RobotState]]:
        """
        Get complete robot state
        
        Returns:
            (success, RobotState or None)
        """
        # Get camera frame (only get new frames to avoid duplicates)
        camera_frame = None
        reference_time = None
        
        if self.cfg.camera_system:
            cam_stamped = self.synced_camera_buffer.latest(only_new=True)
            if cam_stamped is None:
                # Provide detailed diagnostic information
                buffer_snapshot = self.synced_camera_buffer.snapshot()
                if len(buffer_snapshot) == 0:
                    self.get_logger().warning(
                        f"Camera frame acquisition failed: synced_camera_buffer is empty. "
                        f"No camera frames have been received. "
                        f"Check if camera topics are publishing: {[cam.rgb_topic for cam in self.cfg.camera_system.cameras.values()]}",
                        throttle_duration_sec=0.5
                    )
                else:
                    # Synchronization is failing - diagnose which cameras are lagging
                    latest = self.synced_camera_buffer.latest(only_new=False)
                    
                    # Get snapshot of each camera's frame time queues
                    with self.camera_frame_times_lock:
                        camera_queues = {name: list(queue) for name, queue in self.camera_frame_time_queues.items()}
                    
                    if camera_queues and all(len(q) > 0 for q in camera_queues.values()):
                        # Analyze each camera's recent frame timestamps
                        camera_stats = {}
                        for name, times in camera_queues.items():
                            if times:
                                span = max(times) - min(times) if len(times) > 1 else 0.0
                                # Calculate actual frame rate: (n-1 intervals) / time_span
                                fps = (len(times) - 1) / span if len(times) > 1 and span > 0 else 0.0
                                camera_stats[name] = {
                                    'latest': max(times),
                                    'oldest': min(times),
                                    'count': len(times),
                                    'span': span,
                                    'fps': fps
                                }
                        
                        # Build detailed diagnostic message showing each camera's queue status
                        slop = self.cfg.camera_system.sync_slop
                        queue_details = []
                        for name in sorted(camera_stats.keys()):
                            stats = camera_stats[name]
                            queue_details.append(
                                f"{name}: actual_fps={stats['fps']:.1f}"
                                # f", n={stats['count']}, range=[{stats['oldest']:.3f}, {stats['latest']:.3f}]s, span={stats['span']*1000:.1f}ms"
                            )
                        queue_info = "; ".join(queue_details)
                        
                        self.get_logger().warning(
                            f"Camera synchronization failed: ApproximateTimeSynchronizer could not find matching frames within sync_slop ({slop*1000:.1f}ms). "
                            f"Camera queue status: [{queue_info}]. "
                            f"Last synced frame: {latest.t:.6f}s, synced buffer size: {len(buffer_snapshot)}. "
                            f"Possible causes: frame rate mismatch, timestamp jitter, or cameras not time-synchronized.",
                            throttle_duration_sec=0.5
                        )
                    else:
                        self.get_logger().warning(
                            f"Camera frame acquisition failed: no new camera frame available. "
                            f"Last synced frame: {latest.t:.6f}s, buffer size: {len(buffer_snapshot)}. "
                            f"Camera frame queues may be empty or not receiving data.",
                            throttle_duration_sec=0.5
                        )
                return False, None
            camera_frame = cam_stamped.msg
            reference_time = cam_stamped.t
        
        # If no camera, use latest timestamp from modules
        if reference_time is None:
            latest_times = []
            for buffer in self.module_buffers.values():
                latest = buffer.latest()
                if latest:
                    latest_times.append(latest.t)
            
            if not latest_times:
                self.get_logger().warning("No state data available")
                return False, None
            
            reference_time = max(latest_times)
        
        # print camera frame timestamp information
        if camera_frame and camera_frame.timestamps:
            timestamp_values = list(camera_frame.timestamps.values())
            time_diff = max(timestamp_values) - min(timestamp_values) if len(timestamp_values) > 1 else 0.0
            timestamp_info = ", ".join([f"{name}={t:.6f}" for name, t in camera_frame.timestamps.items()])
            self.get_logger().debug(
                f"Camera frames at reference_t={reference_time:.6f}, max_diff={time_diff:.6f}s: [{timestamp_info}]",
                # throttle_duration_sec=1.0
            )
        
        # interpolate module states
        module_states = {}
        for module_name, buffer in self.module_buffers.items():
            module_cfg = self.cfg.modules[module_name]
            
            if module_cfg.config.enable_state_interpolation:
                self.get_logger().debug(
                    f"Interpolating state for module '{module_name}' at reference_t={reference_time:.6f}",
                    # throttle_duration_sec=1.0
                )
                state = buffer.interpolate_at(
                    reference_time,
                    tolerance=module_cfg.config.interpolation_tolerance
                )
                
                if state is None:
                    # Provide detailed diagnostic information for interpolation failure
                    buffer_snapshot = buffer.snapshot()
                    if len(buffer_snapshot) == 0:
                        self.get_logger().warning(
                            f"State acquisition failed for module '{module_name}': buffer is empty. "
                            f"No state messages received on topic '{module_cfg.config.state_topic}'. "
                            f"Check if the state topic is publishing."
                        )
                    else:
                        times = [x.t for x in buffer_snapshot]
                        time_span = times[-1] - times[0]
                        dt_before = reference_time - times[0]
                        dt_after = times[-1] - reference_time
                        tolerance = module_cfg.config.interpolation_tolerance
                        
                        if reference_time < times[0]:
                            self.get_logger().warning(
                                f"State interpolation failed for module '{module_name}': "
                                f"reference time {reference_time:.6f}s is {dt_before:.6f}s before buffer start {times[0]:.6f}s "
                                f"(tolerance: {tolerance:.6f}s). Buffer span: {time_span:.6f}s, n={len(buffer_snapshot)} frames."
                            )
                        elif reference_time > times[-1]:
                            self.get_logger().warning(
                                f"State interpolation failed for module '{module_name}': "
                                f"reference time {reference_time:.6f}s is {dt_after:.6f}s after buffer end {times[-1]:.6f}s "
                                f"(tolerance: {tolerance:.6f}s). Buffer span: {time_span:.6f}s, n={len(buffer_snapshot)} frames. "
                                f"State messages may be arriving too slowly."
                            )
                        else:
                            self.get_logger().warning(
                                f"State interpolation failed for module '{module_name}': "
                                f"reference time {reference_time:.6f}s is within buffer range [{times[0]:.6f}, {times[-1]:.6f}]s "
                                f"but exceeds tolerance {tolerance:.6f}s. Buffer: n={len(buffer_snapshot)} frames, span={time_span:.6f}s."
                            )
                    return False, None
            else:
                latest = buffer.latest()
                if latest is None:
                    self.get_logger().warning(
                        f"State acquisition failed for module '{module_name}': no latest state available. "
                        f"No state messages received on topic '{module_cfg.config.state_topic}'. "
                        f"Check if the state topic is publishing."
                    )
                    return False, None
                state = latest.msg
            
            module_states[module_name] = state
        
        robot_state = RobotState(
            timestamp=reference_time,
            camera_frame=camera_frame,
            module_states=module_states,
        )
        
        return True, robot_state
    
    def get_frame(self):
        """
        Method compatible with old interface
        Returns: (success, (images, states))
        """
        success, robot_state = self.get_state()
        if not success:
            return False, None
        
        # Format return value
        images = robot_state.camera_frame.images if robot_state.camera_frame else {}
        depth_images = robot_state.camera_frame.depth_images if robot_state.camera_frame else {}
        
        return True, (images, depth_images, robot_state.module_states)
    
    def send_command(self, module_name: str, command: Any):
        """
        Send command to specified module
        
        Args:
            module_name: Module name
            command: Command data, can be:
                - ROS message object (publish directly)
                - Dictionary (auto-convert based on message type or command_builder)
        """
        if module_name not in self.module_publishers:
            self.get_logger().error(f"Module '{module_name}' not found")
            return
        
        module_cfg = self.cfg.modules[module_name]
        
        # If dictionary, convert to corresponding ROS message
        if isinstance(command, dict):
            # Get command message type
            cmd_msg_class = self._get_message_class(
                module_cfg.config.command_msg_module,
                module_cfg.config.command_msg_name
            )
            
            # Priority: use command_builder if provided, otherwise use default JointState conversion
            if module_cfg.config.command_builder is not None:
                command = module_cfg.config.command_builder(cmd_msg_class, command)
            else:
                # Default: convert dict to JointState
                command = self._dict_to_jointstate(command)
        
        # Add timestamp
        if hasattr(command, 'header'):
            command.header.stamp = self.get_clock().now().to_msg()
        
        self.module_publishers[module_name].publish(command)
    
    def _dict_to_jointstate(self, data: dict) -> JointState:
        """
        Convert dictionary to JointState message (default conversion)
        
        Args:
            data: Dictionary format {motor_name: position, ...}
        
        Returns:
            JointState message object
        """
        msg = JointState()
        msg.name = list(data.keys())
        msg.position = list(data.values())
        return msg
    
    # =========================
    # Executor
    # =========================
    
    def start_executor(self):
        """Start ROS executor"""
        if self._executor_thread is not None:
            return
        self._executor = MultiThreadedExecutor(num_threads=self.cfg.executor_num_threads)
        self._executor.add_node(self)
        self._executor_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._executor_thread.start()
        self.get_logger().info("ROS2 executor started")
    
    def stop_executor(self):
        """Stop executor"""
        if self._executor:
            self._executor.shutdown()
        if self._executor_thread:
            self._executor_thread.join(timeout=1.0)
        self._executor = None
        self._executor_thread = None
    
    def close(self):
        """Clean up resources"""
        # Stop all continuous commands (if using send_continuous_command functionality)
        # for module_name in list(self.publish_threads.keys()):
        #     self.stop_continuous_command(module_name)
        
        self.stop_executor()
        self.destroy_node()
        
        # Shutdown ROS2
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception as e:
                self.get_logger().warning(f"Error during ROS2 shutdown: {e}")
    
    def go_to_init_pose(self, module_name: str) -> bool:
        """Move a module to its configured init pose via the configured init_function.

        Args:
            module_name: Module name with an init pose stored in cfg.init_pose

        Returns:
            bool: True if successful, False otherwise
        """
        missing_requirements = []
        if not self.cfg.init_pose or module_name not in self.cfg.init_pose:
            missing_requirements.append(f"init_pose[{module_name}]")
        if not self.cfg.init_function or module_name not in self.cfg.init_function:
            missing_requirements.append(f"init_function[{module_name}]")
        if not self.cfg.init_config or module_name not in self.cfg.init_config:
            missing_requirements.append(f"init_config[{module_name}]")

        if missing_requirements:
            self.get_logger().warning(
                f"Cannot reset module '{module_name}' to initial pose. "
                f"Missing: {', '.join(missing_requirements)}"
            )
            return False

        return self.cfg.init_function[module_name](
            self,
            module_name,
            self.cfg.init_pose[module_name],
            self.cfg.init_config[module_name],
        )
