#!/usr/bin/env python
"""
Offline consistency check: PyTorch ACT vs exported ONNX on a LeRobotDataset.

This script runs both backends on the *same* dataset frames (images + state) and
compares the predicted actions. It is intended to catch issues like:
- mismatched image normalization stats (especially with multi-camera exports)
- channel order / dtype / scaling mistakes
- ONNX export numerical drift

Example usage:
    python -m lerobot.onnx.act.eval_act_onnx_offline \
        --policy.path=outputs/train/<run_name>/checkpoints/<step>/pretrained_model \
        --onnx_model_dir=outputs/act_onnx \
        --dataset_root=data/casbot-lerobot/offline_dataset \
        --max_frames=200
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.control_utils import predict_action
from lerobot.utils.utils import get_safe_torch_device, init_logging

logger = logging.getLogger(__name__)


def _as_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    img = _as_numpy(image)
    if img.ndim != 3:
        raise ValueError(f"Expected a 3D image array, got shape={img.shape}")

    if img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.transpose(img, (1, 2, 0))

    if img.shape[-1] != 3:
        raise ValueError(f"Expected last dim to be 3 channels, got shape={img.shape}")

    if img.dtype != np.uint8:
        img_f = img.astype(np.float32)
        if img_f.max() <= 1.0:
            img_f = img_f * 255.0
        img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    return np.ascontiguousarray(img)


def _prepare_image_for_onnx(image_hwc_uint8: np.ndarray) -> np.ndarray:
    image = _to_hwc_uint8(image_hwc_uint8).astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)
    return np.ascontiguousarray(image)


def _timing_summary_ms(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"count": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": float(arr.size),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=0)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
    }


@dataclass
class OfflineCompareConfig:
    policy: PreTrainedConfig | None = None

    onnx_model_dir: str | None = field(
        default=None,
        metadata={"help": "Directory containing exported ACT ONNX files."},
    )
    onnx_providers: list[str] = field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        metadata={"help": "ONNX Runtime execution providers, in priority order."},
    )
    onnx_intra_op_num_threads: int | None = None
    onnx_inter_op_num_threads: int | None = None

    dataset_root: str = field(
        default="data/casbot-lerobot/cube_in_bowl_cropped",
        metadata={"help": "LeRobotDataset root directory (contains meta/, data/, videos/)."},
    )
    dataset_repo_id: str = field(
        default="cube_in_bowl_cropped",
        metadata={"help": "Arbitrary repo_id label used by the dataset loader."},
    )
    start_index: int = field(default=0, metadata={"help": "Global frame index to start from."})
    max_frames: int = field(default=500, metadata={"help": "How many frames to evaluate."})

    vision_model_template: str = field(
        default="act_vision_encoder_{cam}.onnx",
        metadata={"help": "Per-camera vision ONNX filename template."},
    )
    transformer_model_name: str = field(default="act_transformer.onnx")

    rtol: float = field(default=1e-3)
    atol: float = field(default=1e-4)

    def __post_init__(self) -> None:
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path
        else:
            raise ValueError("Policy path is required. Pass it with --policy.path=...")

        if not self.onnx_model_dir:
            raise ValueError("onnx_model_dir is required. Pass it with --onnx_model_dir=...")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


class TorchRunner:
    def __init__(self, cfg: OfflineCompareConfig):
        if cfg.policy is None:
            raise ValueError("Policy configuration is required")
        if cfg.policy.type != "act":
            raise ValueError(f"This script currently supports ACT only. Got policy.type={cfg.policy.type!r}.")

        policy_class = get_policy_class(cfg.policy.type)
        self.config = cfg.policy
        self.policy = policy_class.from_pretrained(self.config.pretrained_path, config=self.config)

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

    def select_action(self, observation_frame: dict[str, np.ndarray]) -> torch.Tensor:
        action = predict_action(
            observation=observation_frame,
            policy=self.policy,
            device=get_safe_torch_device(self.policy.config.device),
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
            use_amp=self.policy.config.use_amp,
            task=None,
            robot_type=None,
        )
        return action.squeeze(0)


class ONNXRunner:
    def __init__(self, cfg: OfflineCompareConfig, camera_keys: list[str]):
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("onnxruntime is required for ONNX comparisons.") from exc

        self.ort = ort
        self.model_dir = Path(cfg.onnx_model_dir)
        self.camera_keys = list(camera_keys)

        sess_options = ort.SessionOptions()
        if cfg.onnx_intra_op_num_threads is not None:
            sess_options.intra_op_num_threads = cfg.onnx_intra_op_num_threads
        if cfg.onnx_inter_op_num_threads is not None:
            sess_options.inter_op_num_threads = cfg.onnx_inter_op_num_threads

        self.vision_sessions: dict[str, ort.InferenceSession] = {}
        for cam_key in self.camera_keys:
            cam = cam_key.removeprefix("observation.images.")
            per_cam_name = cfg.vision_model_template.format(cam=cam)
            per_cam_path = self.model_dir / per_cam_name
            if not per_cam_path.is_file():
                raise FileNotFoundError(
                    f"Vision ONNX file not found for {cam_key!r}: expected {per_cam_path}"
                )
            self.vision_sessions[cam_key] = ort.InferenceSession(
                str(per_cam_path),
                sess_options=sess_options,
                providers=cfg.onnx_providers,
            )

        transformer_path = self.model_dir / cfg.transformer_model_name
        if not transformer_path.is_file():
            raise FileNotFoundError(f"Transformer ONNX file not found: {transformer_path}")
        self.transformer_session = ort.InferenceSession(
            str(transformer_path),
            sess_options=sess_options,
            providers=cfg.onnx_providers,
        )

        available = ort.get_available_providers()
        transformer_providers = self.transformer_session.get_providers()
        any_cam = self.camera_keys[0]
        vision_providers = self.vision_sessions[any_cam].get_providers()
        logger.info(
            f"ONNX Runtime providers: available={available} "
            f"requested={cfg.onnx_providers} "
            f"vision_session={vision_providers} "
            f"transformer_session={transformer_providers}"
        )

    def reset(self) -> None:
        return None

    def select_action(self, observation_frame: dict[str, np.ndarray]) -> torch.Tensor:
        state_key = "observation.state"
        if state_key not in observation_frame:
            raise KeyError(f"Missing required state key: {state_key}")

        state = np.expand_dims(_as_numpy(observation_frame[state_key]).astype(np.float32), axis=0)
        state = np.ascontiguousarray(state)

        cam_features: dict[str, np.ndarray] = {}
        for cam_key in self.camera_keys:
            if cam_key not in observation_frame:
                raise KeyError(
                    f"Missing required camera key {cam_key!r} in observation_frame. "
                    f"Available keys: {sorted(observation_frame)}"
                )
            image_hwc = _as_numpy(observation_frame[cam_key])
            image_input = _prepare_image_for_onnx(image_hwc)
            feat = self.vision_sessions[cam_key].run(None, {"image": image_input})[0]
            cam = cam_key.removeprefix("observation.images.")
            cam_features[f"cam_features_{cam}"] = feat

        actions = self.transformer_session.run(None, {"state": state, **cam_features})[0]
        action = torch.from_numpy(actions[:, 0])
        return action.squeeze(0)


@parser.wrap()
def main(cfg: OfflineCompareConfig) -> None:
    init_logging()

    ds_root = Path(cfg.dataset_root)
    if not ds_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {ds_root}")

    dataset = LeRobotDataset(
        repo_id=cfg.dataset_repo_id,
        root=ds_root,
        download_videos=False,
    )
    camera_keys = list(dataset.meta.camera_keys)
    logger.info(f"Loaded dataset: {ds_root} (frames={len(dataset)}, cameras={camera_keys})")

    torch_runner = TorchRunner(cfg)
    onnx_runner = ONNXRunner(cfg, camera_keys=camera_keys)

    prev_episode = None
    torch_runner.reset()
    onnx_runner.reset()

    max_i = min(len(dataset), cfg.start_index + cfg.max_frames)
    if cfg.start_index >= len(dataset):
        raise ValueError(f"start_index={cfg.start_index} out of bounds for dataset length {len(dataset)}")

    diffs = []
    worst = {"idx": None, "max_abs": -1.0}
    torch_times_ms: list[float] = []
    onnx_times_ms: list[float] = []

    for idx in range(cfg.start_index, max_i):
        item = dataset[idx]
        ep = int(_as_numpy(item["episode_index"]).item()) if "episode_index" in item else None
        if ep is not None and prev_episode is not None and ep != prev_episode:
            torch_runner.reset()
            onnx_runner.reset()
        prev_episode = ep

        observation_frame: dict[str, np.ndarray] = {}
        observation_frame["observation.state"] = _as_numpy(item["observation.state"]).astype(np.float32)
        for cam_key in camera_keys:
            observation_frame[cam_key] = _to_hwc_uint8(item[cam_key])

        t0 = time.perf_counter()
        a_torch = torch_runner.select_action(observation_frame)
        t1 = time.perf_counter()
        a_onnx = onnx_runner.select_action(observation_frame)
        t2 = time.perf_counter()

        torch_ms = (t1 - t0) * 1000.0
        onnx_ms = (t2 - t1) * 1000.0
        torch_times_ms.append(torch_ms)
        onnx_times_ms.append(onnx_ms)

        a_torch = a_torch.detach().cpu().float().numpy()
        a_onnx = a_onnx.detach().cpu().float().numpy()

        abs_diff = np.abs(a_torch - a_onnx)
        max_abs = float(abs_diff.max())
        mean_abs = float(abs_diff.mean())
        logger.info(
            f"Frame {idx}: torch={torch_ms:.2f}ms onnx={onnx_ms:.2f}ms  "
            f"max(|diff|)={max_abs:.3e}  mean(|diff|)={mean_abs:.3e}"
        )
        diffs.append((max_abs, mean_abs))
        if max_abs > worst["max_abs"]:
            worst = {"idx": idx, "max_abs": max_abs, "mean_abs": mean_abs, "episode_index": ep}

    diffs_arr = np.array(diffs, dtype=np.float64)
    max_abs_overall = float(diffs_arr[:, 0].max()) if len(diffs_arr) else float("nan")
    mean_abs_overall = float(diffs_arr[:, 1].mean()) if len(diffs_arr) else float("nan")

    if worst["idx"] is not None:
        item = dataset[int(worst["idx"])]
        observation_frame = {"observation.state": _as_numpy(item["observation.state"]).astype(np.float32)}
        for cam_key in camera_keys:
            observation_frame[cam_key] = _to_hwc_uint8(item[cam_key])
        a_torch = torch_runner.select_action(observation_frame).detach().cpu().float().numpy()
        a_onnx = onnx_runner.select_action(observation_frame).detach().cpu().float().numpy()
        is_close = bool(np.allclose(a_torch, a_onnx, rtol=cfg.rtol, atol=cfg.atol))
    else:
        is_close = False

    logger.info(
        f"Compared {len(diffs)} frames. "
        f"mean(|diff|)={mean_abs_overall:.3e}  "
        f"max(|diff|)={max_abs_overall:.3e}  "
        f"allclose(rtol={cfg.rtol:g},atol={cfg.atol:g}) on worst={is_close}"
    )
    torch_stats = _timing_summary_ms(torch_times_ms)
    onnx_stats = _timing_summary_ms(onnx_times_ms)
    logger.info(f"Timing torch (ms): {json.dumps(torch_stats, indent=2, sort_keys=True)}")
    logger.info(f"Timing onnx  (ms): {json.dumps(onnx_stats, indent=2, sort_keys=True)}")
    logger.info(f"Worst frame: {json.dumps(worst, indent=2, sort_keys=True)}")


if __name__ == "__main__":
    main()

