# Extracted from: src/lerobot/utils/utils.py
# Notes: removed heavy imports; kept only minimal dependencies
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any


def resolve_lerobot_log_dir() -> Path:
    """Directory for LeRobot file logs (e.g. async inference). Stable when installed as a wheel.

    Resolution order:

    1. Environment variable ``LEROBOT_LOG_DIR`` (path is expanded, e.g. ``~/mybundle/logs``).
    2. Windows: ``%LOCALAPPDATA%/casbot-lerobot/logs`` (fallback ``~/AppData/Local/casbot-lerobot/logs``).
    3. Unix/macOS: ``$XDG_CACHE_HOME/casbot-lerobot/logs``, or ``~/.cache/casbot-lerobot/logs`` if unset.
    """
    override = os.environ.get("LEROBOT_LOG_DIR")
    if override:
        return Path(override).expanduser().resolve()

    cache_root = "casbot-lerobot"

    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return (base / cache_root / "logs").resolve()

    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        base = Path(xdg).expanduser()
    else:
        base = Path.home() / ".cache"
    return (base / cache_root / "logs").resolve()


# Global variable to store logging configuration for restoration after ROS init
_logging_config = {}


def init_logging(
    log_file: Path | None = None,
    display_pid: bool = False,
    console_level: str = "INFO",
    file_level: str = "DEBUG",
    accelerator: Any | None = None,
    filter_training_only: bool = False,
    restore: bool = False,
):
    """Initialize logging configuration for LeRobot.

    In multi-GPU training, only the main process logs to console to avoid duplicate output.
    Non-main processes have console logging suppressed but can still log to file.

    Args:
        log_file: Optional file path to write logs to
        display_pid: Include process ID in log messages (useful for debugging multi-process)
        console_level: Logging level for console output
        file_level: Logging level for file output
        accelerator: Optional Accelerator instance (for multi-GPU detection)
        filter_training_only: If True, only log training-related messages to file (step/lr/loss)
        restore: If True, restore the previously saved configuration (useful after ROS node init)
    """
    global _logging_config
    
    # If restore=True, use saved configuration
    if restore and _logging_config:
        log_file = _logging_config.get("log_file", log_file)
        display_pid = _logging_config.get("display_pid", display_pid)
        console_level = _logging_config.get("console_level", console_level)
        file_level = _logging_config.get("file_level", file_level)
        accelerator = _logging_config.get("accelerator", accelerator)
        filter_training_only = _logging_config.get("filter_training_only", filter_training_only)
    
    # Save current configuration for potential restoration
    _logging_config = {
        "log_file": log_file,
        "display_pid": display_pid,
        "console_level": console_level,
        "file_level": file_level,
        "accelerator": accelerator,
        "filter_training_only": filter_training_only,
    }

    def custom_format(record: logging.LogRecord) -> str:
        dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fnameline = f"{record.pathname}:{record.lineno}"
        pid_str = f"[PID: {os.getpid()}] " if display_pid else ""
        return f"{record.levelname} {pid_str}{dt} {fnameline[-30:]:>30} {record.getMessage()}"

    formatter = logging.Formatter()
    formatter.format = custom_format

    logger = logging.getLogger()
    logger.setLevel(logging.NOTSET)

    # Clear any existing handlers
    logger.handlers.clear()

    # Determine if this is a non-main process in distributed training
    is_main_process = accelerator.is_main_process if accelerator is not None else True

    # Console logging (main process only)
    if is_main_process:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(console_level.upper())
        logger.addHandler(console_handler)
    else:
        # Suppress console output for non-main processes
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.ERROR)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(file_level.upper())

        # Only apply training filter if explicitly requested
        if filter_training_only:
            class KeywordFilter(logging.Filter):
                def filter(self, record):
                    return ("step:" in record.getMessage() and "lr:" in record.getMessage() and "loss:" in record.getMessage()) or "End of training" in record.getMessage()
            file_handler.addFilter(KeywordFilter())

        logger.addHandler(file_handler)

# =============================================================
# Extracted from: src/lerobot/transport/utils.py
# Notes: removed heavy imports; kept only minimal dependencies
import io
import json
import logging
from multiprocessing.synchronize import Event as MpEvent
from queue import Queue
from typing import Any

from lerobot.transport import services_pb2

# FIX for protobuf: Assign the enum to a variable and ignore the type error once
TransferState = services_pb2.TransferState  # type: ignore[attr-defined]

CHUNK_SIZE = 2 * 1024 * 1024  # 2 MB
MAX_MESSAGE_SIZE = 4 * 1024 * 1024  # 4 MB


def bytes_buffer_size(buffer: io.BytesIO) -> int:
    buffer.seek(0, io.SEEK_END)
    result = buffer.tell()
    buffer.seek(0)
    return result


def send_bytes_in_chunks(buffer: bytes, message_class: Any, logger: logging.Logger | None = None, silent: bool = True):
    """Send bytes in chunks through an iterator.
    
    Args:
        buffer: Bytes to send
        message_class: Class to wrap chunks
        logger: Logger instance for logging (uses root logger if None)
        silent: If True, use debug level; if False, use info level
    """
    bytes_buffer: io.BytesIO = io.BytesIO(buffer)
    size_in_bytes = bytes_buffer_size(bytes_buffer)

    sent_bytes = 0
    
    # Use provided logger or module logger
    if logger is None:
        logger = logging.getLogger(__name__)
    logging_method = logger.info if not silent else logger.debug

    logging_method(f"Buffer size {size_in_bytes / 1024 / 1024} MB")

    while sent_bytes < size_in_bytes:
        transfer_state = TransferState.TRANSFER_MIDDLE

        if sent_bytes + CHUNK_SIZE >= size_in_bytes:
            transfer_state = TransferState.TRANSFER_END
        elif sent_bytes == 0:
            transfer_state = TransferState.TRANSFER_BEGIN

        size_to_read = min(CHUNK_SIZE, size_in_bytes - sent_bytes)
        chunk = bytes_buffer.read(size_to_read)

        yield message_class(transfer_state=transfer_state, data=chunk)
        sent_bytes += size_to_read
        logging_method(f"Sent {sent_bytes}/{size_in_bytes} bytes with state {transfer_state}")

    logging_method(f"Published {sent_bytes / 1024 / 1024} MB")


def receive_bytes_in_chunks(iterator, queue: Queue | None, shutdown_event: MpEvent, logger: logging.Logger | None = None):
    """Receive bytes in chunks from an iterator.
    
    Args:
        iterator: Iterator of chunks with transfer_state and data
        queue: Optional queue to put received bytes
        shutdown_event: Event to signal shutdown
        logger: Logger instance for logging (uses root logger if None)
    """
    bytes_buffer = io.BytesIO()
    step = 0
    
    # Use provided logger or module logger
    if logger is None:
        logger = logging.getLogger(__name__)

    logger.debug("Starting receiver")
    for item in iterator:
        logger.debug("Received item")
        if shutdown_event.is_set():
            logger.info("Shutting down receiver")
            return

        if item.transfer_state == TransferState.TRANSFER_BEGIN:
            bytes_buffer.seek(0)
            bytes_buffer.truncate(0)
            bytes_buffer.write(item.data)
            logger.debug("Received data at step 0")
            step = 0
        elif item.transfer_state == TransferState.TRANSFER_MIDDLE:
            bytes_buffer.write(item.data)
            step += 1
            logger.debug(f"Received data at step {step}")
        elif item.transfer_state == TransferState.TRANSFER_END:
            bytes_buffer.write(item.data)
            logger.debug(f"Received data at step end size {bytes_buffer_size(bytes_buffer)}")

            if queue is not None:
                queue.put(bytes_buffer.getvalue())
            else:
                return bytes_buffer.getvalue()

            bytes_buffer.seek(0)
            bytes_buffer.truncate(0)
            step = 0

            logger.debug("Queue updated")
        else:
            logger.warning(f"Received unknown transfer state {item.transfer_state}")
            raise ValueError(f"Received unknown transfer state {item.transfer_state}")


def grpc_channel_options(
    max_receive_message_length: int = MAX_MESSAGE_SIZE,
    max_send_message_length: int = MAX_MESSAGE_SIZE,
    enable_retries: bool = True,
    initial_backoff: str = "0.1s",
    max_attempts: int = 5,
    backoff_multiplier: float = 2,
    max_backoff: str = "2s",
):
    service_config = {
        "methodConfig": [
            {
                "name": [{}],  # Applies to ALL methods in ALL services
                "retryPolicy": {
                    "maxAttempts": max_attempts,  # Max retries (total attempts = 5)
                    "initialBackoff": initial_backoff,  # First retry after 0.1s
                    "maxBackoff": max_backoff,  # Max wait time between retries
                    "backoffMultiplier": backoff_multiplier,  # Exponential backoff factor
                    "retryableStatusCodes": [
                        "UNAVAILABLE",
                        "DEADLINE_EXCEEDED",
                    ],  # Retries on network failures
                },
            }
        ]
    }

    service_config_json = json.dumps(service_config)

    retries_option = 1 if enable_retries else 0

    return [
        ("grpc.max_receive_message_length", max_receive_message_length),
        ("grpc.max_send_message_length", max_send_message_length),
        ("grpc.enable_retries", retries_option),
        ("grpc.service_config", service_config_json),
    ]

# =============================================================
# Extracted from: src/lerobot/datasets/utils.py
# Notes: removed heavy imports; kept only minimal dependencies
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.async_inference.constants import ACTION, OBS_STR

def _validate_feature_names(features: dict[str, dict]) -> None:
    """Validate that feature names do not contain invalid characters.

    Args:
        features (dict): The LeRobot features dictionary.

    Raises:
        ValueError: If any feature name contains '/'.
    """
    invalid_features = {name: ft for name, ft in features.items() if "/" in name}
    if invalid_features:
        raise ValueError(f"Feature names should not contain '/'. Found '/' in '{invalid_features}'.")

def hw_to_dataset_features(
    hw_features: dict[str, type | tuple], prefix: str, use_video: bool = True
) -> dict[str, dict]:
    """Convert hardware-specific features to a LeRobot dataset feature dictionary.

    This function takes a dictionary describing hardware outputs (like joint states
    or camera image shapes) and formats it into the standard LeRobot feature
    specification.

    Args:
        hw_features (dict): Dictionary mapping feature names to their type (float for
            joints) or shape (tuple for images).
        prefix (str): The prefix to add to the feature keys (e.g., "observation"
            or "action").
        use_video (bool): If True, image features are marked as "video", otherwise "image".

    Returns:
        dict: A LeRobot features dictionary.
    """
    features = {}
    joint_fts = {
        key: ftype
        for key, ftype in hw_features.items()
        if ftype is float or (isinstance(ftype, PolicyFeature) and ftype.type != FeatureType.VISUAL)
    }
    cam_fts = {key: shape for key, shape in hw_features.items() if isinstance(shape, tuple)}

    if joint_fts and prefix == ACTION:
        features[prefix] = {
            "dtype": "float32",
            "shape": (len(joint_fts),),
            "names": list(joint_fts),
        }

    if joint_fts and prefix == OBS_STR:
        features[f"{prefix}.state"] = {
            "dtype": "float32",
            "shape": (len(joint_fts),),
            "names": list(joint_fts),
        }

    for key, shape in cam_fts.items():
        features[f"{prefix}.images.{key}"] = {
            "dtype": "video" if use_video else "image",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }

    _validate_feature_names(features)
    return features