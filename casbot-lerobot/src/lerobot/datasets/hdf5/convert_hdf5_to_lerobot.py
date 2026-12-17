"""
Script to convert agilex hdf5 data to the LeRobot dataset v3.0 format.

Example usage: 
python ${PROJECT_ROOT}/src/lerobot/datasets/hdf5/convert_hdf5_to_lerobot.py \
    --raw_dir \
        /path/to/hdf5/dataset1 \
        /path/to/hdf5/dataset2 \
        /path/to/hdf5/dataset3 \
    --repo_id your-org/your-dataset-name \
    --target_root /path/to/output/data \
    --fps 25 \
    --robot_type aloha_follower \
    --single_task "describe your task here"

Optional flags:
    --remove_static_frames    Remove static frames at start/end of episodes

Other resources:
https://github.com/Open-X-Humanoid/x-humanoid-training-toolchain/blob/main/scripts/convert_to_lerobot.py
https://github.com/huggingface/lerobot/issues/2158
"""

# Standard library
import argparse
import dataclasses
import logging
import shutil
import time
from pathlib import Path
from typing import Literal

# Third-party
import cv2
import h5py
import numpy as np
import tqdm

# Local
from lerobot.datasets.hdf5.utils import find_motion_segment
from lerobot.datasets.lerobot_dataset import LeRobotDataset


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class RobotConfig:
    """Robot-specific configuration for ALOHA dual-arm system."""
    camera_names: tuple[str, ...] | None = None  # If None, will be auto-detected from HDF5 files
    motor_names: tuple[str, ...] = (
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_angle",
        "left_wrist_rotate",
        "left_gripper",
        "right_waist",
        "right_shoulder",
        "right_elbow",
        "right_forearm_roll",
        "right_wrist_angle",
        "right_wrist_rotate",
        "right_gripper",
    )
    gripper_indices: tuple[int, ...] = (6, 13)  # Indices for left_gripper and right_gripper
    max_gripper_action: float = 4.4  # Maximum gripper action value to prevent over-extension
    image_shape: tuple[int, int, int] = (480, 640, 3)  # Height, Width, Channels


@dataclasses.dataclass(frozen=True)
class ConversionConfig:
    """Data conversion configuration."""
    chunk_size: int = 64  # Number of frames to decode per batch (memory vs speed trade-off)
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


# Default configurations
DEFAULT_ROBOT_CONFIG = RobotConfig()
DEFAULT_CONVERSION_CONFIG = ConversionConfig()


def create_empty_dataset(
    repo_id: str,
    target_root: Path,
    fps: int,
    robot_type: str,
    mode: Literal["video", "image"],
    with_velocity: bool,
    with_effort: bool,
    robot_config: RobotConfig,
    conversion_config: ConversionConfig,
) -> LeRobotDataset:
    motors = list(robot_config.motor_names)
    
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        },
    }

    if with_velocity:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        }

    if with_effort:
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": motors,
        }

    for cam in robot_config.camera_names:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": robot_config.image_shape,
            "names": [
                "height",
                "width",
                "channels",
            ],
        }

    # Remove existing dataset if any
    _, repo_name = repo_id.split("/")
    target_path = target_root / repo_name
    if target_path.exists():
        shutil.rmtree(target_path)
    logger.info(f"Dataset will be created at {target_path}")

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=str(target_path),
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=conversion_config.use_videos,
        tolerance_s=conversion_config.tolerance_s,
        image_writer_processes=conversion_config.image_writer_processes,
        image_writer_threads=conversion_config.image_writer_threads,
        video_backend=conversion_config.video_backend,
    )

def get_cameras(hdf5_files: list[Path]) -> tuple[str, ...]:
    """Auto-detect camera names from HDF5 files, ignoring depth channels."""
    with h5py.File(hdf5_files[0], "r") as ep:
        cameras = [key for key in ep["/observations/images"].keys() if "depth" not in key]
        return tuple(cameras)

def has_velocity(hdf5_files: list[Path]) -> bool:
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/qvel" in ep

def has_effort(hdf5_files: list[Path]) -> bool:
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/effort" in ep

def iter_decode_camera(ep: h5py.File, camera: str, start: int, end: int) -> list[np.ndarray]:
    """Decode compressed images from HDF5 in batches.
    
    Args:
        ep: HDF5 file handle
        camera: Camera name
        start: Start frame index
        end: End frame index (exclusive)
    
    Returns:
        List of decoded RGB images as numpy arrays
    
    Raises:
        RuntimeError: If image decoding fails
    """
    ds = ep[f"/observations/images/{camera}"]
    # Batch slice reading to reduce h5py overhead
    bufs = ds[start:end]
    imgs = []
    for idx, b in enumerate(bufs):
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(
                f"Failed to decode image from camera '{camera}' at frame {start + idx}. "
                f"The image data may be corrupted."
            )
        imgs.append(img)
    return imgs

def populate_dataset(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    single_task: str,
    remove_static_frames: bool,
    robot_config: RobotConfig,
    conversion_config: ConversionConfig,
) -> tuple[LeRobotDataset, dict]:
    """Populate dataset with episodes and track statistics.
    
    Returns:
        tuple: (dataset, stats) where stats contains:
            - total: total number of episodes
            - success: number of successfully converted episodes
            - failed: number of failed episodes
            - failed_files: list of (file_path, error_message) tuples
    """
    stats = {
        "total": len(hdf5_files),
        "success": 0,
        "failed": 0,
        "failed_files": []
    }
    
    for ep_idx in tqdm.tqdm(range(len(hdf5_files))):
        ep_path = hdf5_files[ep_idx]
        logger.info(f"Episode {ep_idx}: Processing {ep_path}")
        
        try:
            time_start = time.time()
            with h5py.File(ep_path, "r") as ep:
                state = ep["/observations/qpos"][:]
                action = ep["/action"][:]
                
                # Validate data is not empty
                if state.shape[0] == 0:
                    error_msg = "Empty episode (state.shape[0]=0)"
                    logger.error(f"Episode {ep_idx}: {error_msg}")
                    stats["failed"] += 1
                    stats["failed_files"].append((ep_path, error_msg))
                    continue
                
                if action.shape[0] == 0:
                    error_msg = "Empty action data (action.shape[0]=0)"
                    logger.error(f"Episode {ep_idx}: {error_msg}")
                    stats["failed"] += 1
                    stats["failed_files"].append((ep_path, error_msg))
                    continue
                
                # Validate state and action have same length
                if state.shape[0] != action.shape[0]:
                    error_msg = f"Mismatched lengths: state={state.shape[0]}, action={action.shape[0]}"
                    logger.error(f"Episode {ep_idx}: {error_msg}")
                    stats["failed"] += 1
                    stats["failed_files"].append((ep_path, error_msg))
                    continue
                
                # Clip gripper actions to prevent over-extension
                for gripper_idx in robot_config.gripper_indices:
                    action[:, gripper_idx] = np.clip(
                        action[:, gripper_idx], None, robot_config.max_gripper_action
                    )

                # get the movement segment
                if remove_static_frames:
                    start, end = find_motion_segment(action)
                    if start is None:
                        logger.warning(
                            f"Episode {ep_idx}: Failed to find motion segment, processing full episode"
                        )
                        start = 0
                        end = state.shape[0]
                else:
                    start = 0
                    end = state.shape[0]

                for s in range(start, end, conversion_config.chunk_size):
                    e = min(s + conversion_config.chunk_size, end)

                    decoded = {}
                    for cam in robot_config.camera_names:
                        decoded[cam] = iter_decode_camera(ep, cam, s, e)

                    for i in range(s, e):
                        frame = {
                            "observation.state": state[i],
                            "action": action[i],
                            "task": single_task,
                        }
                        for cam in robot_config.camera_names:
                            frame[f"observation.images.{cam}"] = decoded[cam][i - s]
                        dataset.add_frame(frame)
            
            logger.info(f"Episode {ep_idx}: Processed in {time.time() - time_start:.2f}s")

            time_start = time.time()
            dataset.save_episode()
            logger.info(f"Episode {ep_idx}: Saved in {time.time() - time_start:.2f}s")
            stats["success"] += 1
            
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            logger.error(f"Episode {ep_idx}: Failed with error: {error_msg}")
            stats["failed"] += 1
            stats["failed_files"].append((ep_path, error_msg))
            continue

        
    # Call finalize() when done recording and before push_to_hub()
    dataset.finalize()  # Closes parquet writers, writes metadata footers

    return dataset, stats


def main(
    raw_dir: Path,
    repo_id: str,
    target_root: Path,
    fps: int,
    robot_type: str,
    single_task: str,
    remove_static_frames: bool,
    *,
    mode: Literal["video", "image"] = "video",
    with_velocity: bool = False,
    with_effort: bool = False,
    robot_config: RobotConfig = DEFAULT_ROBOT_CONFIG,
    conversion_config: ConversionConfig = DEFAULT_CONVERSION_CONFIG,
):
    # Validate repo_id format (must be username_or_org/repo_name)
    if "/" not in repo_id:
        raise ValueError(
            f"Invalid repo_id format: '{repo_id}'. "
            f"Expected format: 'username_or_org/repo_name' (e.g., 'casbot-lerobot/fold_shirt')"
        )
    
    parts = repo_id.split("/")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid repo_id format: '{repo_id}'. "
            f"Expected exactly one '/' separator (e.g., 'casbot-lerobot/fold_shirt')"
        )
    
    if not parts[0] or not parts[1]:
        raise ValueError(
            f"Invalid repo_id format: '{repo_id}'. "
            f"Both organization and repo name must be non-empty"
        )
    
    # Support both single Path and list of Paths
    if isinstance(raw_dir, Path):
        raw_dirs = [raw_dir]
    else:
        raw_dirs = raw_dir
    
    # Validate all directories exist
    for rd in raw_dirs:
        if not rd.exists():
            raise ValueError(f"raw_dir does not exist: {rd}")

    # Collect all HDF5 files from all directories
    hdf5_files = []
    for rd in raw_dirs:
        files = list(rd.glob("episode_*.hdf5"))
        # Sort by episode number instead of string (episode_2 before episode_10)
        files.sort(key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else float('inf'))
        if files:
            logger.info(f"Found {len(files)} episode(s) in {rd}")
            hdf5_files.extend(files)
        else:
            logger.warning(f"No HDF5 files found in {rd}")
    if not hdf5_files:
        raise ValueError(f"No hdf5 files found in any of the {len(raw_dirs)} directory(ies)")
    logger.info(f"Total: {len(hdf5_files)} episodes from {len(raw_dirs)} directory(ies)")

    # Auto-detect cameras if not specified in config
    if robot_config.camera_names is None:
        detected_cameras = get_cameras(hdf5_files)
        logger.info(f"Auto-detected cameras: {detected_cameras}")
        robot_config = dataclasses.replace(robot_config, camera_names=detected_cameras)
    else:
        logger.info(f"Using configured cameras: {robot_config.camera_names}")
    
    if with_velocity:
        if not has_velocity(hdf5_files):
            raise ValueError("Requested with_velocity=True but hdf5 files do not contain velocity data")
    if with_effort:
        if not has_effort(hdf5_files):
            raise ValueError("Requested with_effort=True but hdf5 files do not contain effort data")

    empty_dataset = create_empty_dataset(
        repo_id,
        target_root,
        fps,
        robot_type,
        mode=mode,
        with_effort=with_effort,
        with_velocity=with_velocity,
        robot_config=robot_config,
        conversion_config=conversion_config,
    )
    dataset, stats = populate_dataset(
        empty_dataset,
        hdf5_files,
        single_task,
        remove_static_frames,
        robot_config,
        conversion_config,
    )
    
    # Print conversion summary
    logger.info("CONVERSION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total episodes: {stats['total']}")
    logger.info(f"Successfully converted: {stats['success']}")
    logger.info(f"Failed: {stats['failed']}")
    
    if stats['failed'] > 0:
        logger.info("Failed episodes:")
        for file_path, error_msg in stats['failed_files']:
            logger.info(f"  - {file_path}")
            logger.info(f"    Error: {error_msg}")
    
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert HDF5 data to LeRobot dataset format")
    parser.add_argument(
        "--raw_dir",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to directory(ies) containing episode_*.hdf5 files. Can specify multiple directories."
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Repository ID for the dataset"
    )
    parser.add_argument(
        "--target_root",
        type=str,
        required=True,
        help="Root directory where the dataset will be saved"
    )
    parser.add_argument(
        "--fps",
        type=int,
        required=True,
        help="Frames per second of the dataset"
    )
    parser.add_argument(
        "--robot_type",
        type=str,
        required=True,
        help="Type of robot"
    )
    parser.add_argument(
        "--single_task",
        type=str,
        required=True,
        help="Task name"
    )
    parser.add_argument(
        "--remove_static_frames",
        action="store_true",
        help="Remove static frames at the beginning and end of episodes using motion detection"
    )
    
    args = parser.parse_args()
    
    # Convert raw_dir strings to Path objects
    raw_dirs = [Path(d) for d in args.raw_dir]
    
    main(
        raw_dir=raw_dirs,
        repo_id=args.repo_id,
        target_root=Path(args.target_root),
        fps=args.fps,
        robot_type=args.robot_type,
        single_task=args.single_task,
        remove_static_frames=args.remove_static_frames,
    )