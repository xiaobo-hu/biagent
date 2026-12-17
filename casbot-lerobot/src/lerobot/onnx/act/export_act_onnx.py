#!/usr/bin/env python
"""
Export ACT (Action Chunking Transformer) policy to ONNX format.

The model is split into two ONNX files for flexibility:
  - act_vision_encoder_<cam>.onnx : image normalization → ResNet backbone → 1x1 conv projection (per camera)
  - act_transformer.onnx     : state normalization → Transformer encoder/decoder
                               → action head → action unnormalization

Both normalization and unnormalization are baked into the ONNX graphs so the
end-side inference code only needs to feed raw sensor data (float32, [0, 1]
for images) and receives real-scale actions directly.

Example usage:
    python -m lerobot.onnx.act.export_act_onnx \
        --checkpoint_path outputs/train/<run_name>/checkpoints/<step>/pretrained_model \
        --output_dir outputs/act_onnx
"""

import argparse
import os
from copy import deepcopy

import einops
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torch import Tensor

from lerobot.policies.act.modeling_act import ACTPolicy


def _read_image_shape_from_train_config(
    checkpoint_path: str,
) -> tuple[int, int] | None:
    """
    Try to read (H, W) from train_config.json located in *checkpoint_path*.

    Looks for the first VISUAL feature whose shape has 3 elements [C, H, W].
    Returns None when the file is absent or no VISUAL feature is found.
    """
    import json

    config_path = os.path.join(checkpoint_path, "train_config.json")
    if not os.path.isfile(config_path):
        return None

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    input_features: dict = cfg.get("policy", {}).get("input_features", {})
    for feat in input_features.values():
        if feat.get("type") == "VISUAL":
            shape = feat.get("shape", [])
            if len(shape) == 3:  # [C, H, W]
                return int(shape[1]), int(shape[2])
    return None


def _parse_flat_stats(flat_dict: dict[str, Tensor]) -> dict[str, dict[str, Tensor]]:
    """Convert a flat {feature.stat: tensor} dict to nested {feature: {stat: tensor}}."""
    nested: dict[str, dict[str, Tensor]] = {}
    for flat_key, tensor in flat_dict.items():
        feature_key, stat_name = flat_key.rsplit(".", 1)
        nested.setdefault(feature_key, {})[stat_name] = tensor
    return nested


def load_normalization_stats(
    checkpoint_path: str,
) -> tuple[dict[str, dict[str, Tensor]], dict[str, dict[str, Tensor]]]:
    """
    Load normalization statistics from a pretrained_model checkpoint directory.

    Returns:
        input_stats : nested dict for image / state normalization
        output_stats: nested dict for action unnormalization
    """
    files = os.listdir(checkpoint_path)

    normalizer_file = next(
        (f for f in files if "normalizer_processor" in f and "un" not in f), None
    )
    unnormalizer_file = next((f for f in files if "unnormalizer_processor" in f), None)

    if normalizer_file is None:
        raise FileNotFoundError(
            f"Could not find normalizer safetensors in {checkpoint_path}. "
            "Expected a file matching '*normalizer_processor.safetensors'."
        )
    if unnormalizer_file is None:
        raise FileNotFoundError(
            f"Could not find unnormalizer safetensors in {checkpoint_path}. "
            "Expected a file matching '*unnormalizer_processor.safetensors'."
        )

    input_stats = _parse_flat_stats(load_file(os.path.join(checkpoint_path, normalizer_file)))
    output_stats = _parse_flat_stats(load_file(os.path.join(checkpoint_path, unnormalizer_file)))
    return input_stats, output_stats


class ACTVisionEncoderONNX(nn.Module):
    """
    ONNX-exportable vision encoder for ACT.

    Input:
        image  (B, 3, H, W)  float32, values in [0, 1]

    Output:
        cam_features  (B, dim_model, h, w)  projected feature map

    Bakes in per-channel MEAN_STD image normalization.
    All cameras share the same network; call this model once per camera.
    """

    def __init__(
        self,
        policy: ACTPolicy,
        image_key: str,
        input_stats: dict[str, dict[str, Tensor]],
    ):
        super().__init__()
        self.backbone = deepcopy(policy.model.backbone)
        self.encoder_img_feat_input_proj = deepcopy(policy.model.encoder_img_feat_input_proj)

        if image_key not in input_stats:
            available = sorted(
                k for k in input_stats.keys() if k.startswith("observation.images.")
            )
            raise KeyError(
                f"Missing image normalization stats for {image_key!r}. "
                f"Available image keys: {available}"
            )
        img_stats = input_stats[image_key]
        if "mean" not in img_stats or "std" not in img_stats:
            raise KeyError(
                f"Image stats for {image_key!r} must contain 'mean' and 'std'. "
                f"Found keys: {sorted(img_stats)}"
            )
        mean = img_stats["mean"].float().flatten()
        std = img_stats["std"].float().flatten()
        if mean.numel() != 3 or std.numel() != 3:
            raise ValueError(
                f"Expected image mean/std to have 3 elements (RGB channels) for {image_key!r}, "
                f"got mean={tuple(mean.shape)} std={tuple(std.shape)}."
            )

        self.register_buffer("img_mean", mean.view(1, -1, 1, 1))
        self.register_buffer("img_std", std.view(1, -1, 1, 1))
        self.eps = 1e-8

    def forward(self, image: Tensor) -> Tensor:
        image = (image - self.img_mean) / (self.img_std + self.eps)
        cam_features: Tensor = self.backbone(image)["feature_map"]
        cam_features = self.encoder_img_feat_input_proj(cam_features)
        return cam_features


class ACTTransformerONNX(nn.Module):
    """
    ONNX-exportable ACT transformer (encoder + decoder + action head).

    Inputs:
        state           (B, state_dim)           raw robot state, not yet normalized
        cam_features_*  (B, dim_model, h, w)     one tensor per camera,
                                                 output of ACTVisionEncoderONNX

    Output:
        actions  (B, chunk_size, action_dim)  in original (real) scale

    Bakes in:
        - State MEAN_STD normalization
        - Action MEAN_STD unnormalization
        - Zero latent (inference path, no VAE sampling)
    """

    def __init__(
        self,
        policy: ACTPolicy,
        camera_names: list[str],
        input_stats: dict[str, dict[str, Tensor]],
        output_stats: dict[str, dict[str, Tensor]],
    ):
        super().__init__()
        model = policy.model

        self.encoder_cam_feat_pos_embed = deepcopy(model.encoder_cam_feat_pos_embed)
        self.encoder_latent_input_proj = deepcopy(model.encoder_latent_input_proj)
        self.encoder_robot_state_input_proj = deepcopy(model.encoder_robot_state_input_proj)
        self.encoder_1d_feature_pos_embed = deepcopy(model.encoder_1d_feature_pos_embed)
        self.encoder = deepcopy(model.encoder)
        self.decoder = deepcopy(model.decoder)
        self.decoder_pos_embed = deepcopy(model.decoder_pos_embed)
        self.action_head = deepcopy(model.action_head)

        self.camera_names = list(camera_names)
        self.chunk_size: int = model.config.chunk_size
        self.latent_dim: int = model.config.latent_dim
        self.dim_model: int = model.config.dim_model
        self.state_dim: int = self.encoder_robot_state_input_proj.in_features
        self.action_dim: int = self.action_head.out_features

        self.eps = 1e-8

        if "observation.state" not in input_stats:
            raise KeyError(
                "Missing state normalization stats for 'observation.state'. "
                f"Available keys: {sorted(input_stats)}"
            )
        state_stats = input_stats["observation.state"]
        if "mean" not in state_stats or "std" not in state_stats:
            raise KeyError(
                "State stats for 'observation.state' must contain 'mean' and 'std'. "
                f"Found keys: {sorted(state_stats)}"
            )
        state_mean = state_stats["mean"].float().flatten()
        state_std = state_stats["std"].float().flatten()
        if state_mean.numel() != self.state_dim or state_std.numel() != self.state_dim:
            raise ValueError(
                "State mean/std shape mismatch. "
                f"Expected ({self.state_dim},) but got mean={tuple(state_mean.shape)} std={tuple(state_std.shape)}."
            )
        self.register_buffer("state_mean", state_mean)
        self.register_buffer("state_std", state_std)

        if "action" not in output_stats:
            raise KeyError(
                "Missing action unnormalization stats for 'action'. "
                f"Available keys: {sorted(output_stats)}"
            )
        action_stats = output_stats["action"]
        if "mean" not in action_stats or "std" not in action_stats:
            raise KeyError(
                "Action stats for 'action' must contain 'mean' and 'std'. "
                f"Found keys: {sorted(action_stats)}"
            )
        action_mean = action_stats["mean"].float().flatten()
        action_std = action_stats["std"].float().flatten()
        if action_mean.numel() != self.action_dim or action_std.numel() != self.action_dim:
            raise ValueError(
                "Action mean/std shape mismatch. "
                f"Expected ({self.action_dim},) but got mean={tuple(action_mean.shape)} std={tuple(action_std.shape)}."
            )
        self.register_buffer("action_mean", action_mean)
        self.register_buffer("action_std", action_std)

    def forward(self, state: Tensor, *cam_features: Tensor) -> Tensor:
        batch_size = state.shape[0]

        state_norm = (state - self.state_mean) / (self.state_std + self.eps)

        latent_sample = torch.zeros(
            [batch_size, self.latent_dim],
            dtype=torch.float32,
            device=state.device,
        )

        tokens_1d = [
            self.encoder_latent_input_proj(latent_sample),
            self.encoder_robot_state_input_proj(state_norm),
        ]
        pos_1d = self.encoder_1d_feature_pos_embed.weight.unsqueeze(1)

        all_cam_tokens = []
        all_cam_pos = []
        for cam_feat in cam_features:
            cam_pos = self.encoder_cam_feat_pos_embed(cam_feat).to(dtype=cam_feat.dtype)
            all_cam_tokens.append(einops.rearrange(cam_feat, "b c h w -> (h w) b c"))
            all_cam_pos.append(einops.rearrange(cam_pos, "b c h w -> (h w) b c"))

        encoder_in_tokens = torch.stack(tokens_1d, dim=0)
        encoder_in_pos = pos_1d

        cam_tokens_cat = torch.cat(all_cam_tokens, dim=0)
        cam_pos_cat = torch.cat(all_cam_pos, dim=0)
        encoder_in_tokens = torch.cat([encoder_in_tokens, cam_tokens_cat], dim=0)
        encoder_in_pos = torch.cat([encoder_in_pos, cam_pos_cat], dim=0)

        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos)

        decoder_in = torch.zeros(
            (self.chunk_size, batch_size, self.dim_model),
            dtype=encoder_in_pos.dtype,
            device=encoder_in_pos.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        decoder_out = decoder_out.transpose(0, 1)

        actions = self.action_head(decoder_out)
        actions = actions * self.action_std + self.action_mean
        return actions


def export_act_onnx(
    checkpoint_path: str,
    output_dir: str,
    camera_names: list[str] | None = None,
    image_height: int | None = None,
    image_width: int | None = None,
    opset_version: int = 17,
) -> tuple[str, str]:
    """
    Export an ACT policy checkpoint to two ONNX files.

    Returns:
        (first_vision_onnx_path, transformer_onnx_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    if image_height is None or image_width is None:
        detected = _read_image_shape_from_train_config(checkpoint_path)
        if detected is not None:
            auto_h, auto_w = detected
            print(f"  Image shape from train_config.json: H={auto_h}, W={auto_w}")
        else:
            auto_h, auto_w = 480, 640
            print(
                f"  train_config.json not found or has no VISUAL feature; using default H={auto_h}, W={auto_w}"
            )
        image_height = image_height if image_height is not None else auto_h
        image_width = image_width if image_width is not None else auto_w

    print(f"  Using image size: H={image_height}, W={image_width}")

    print("Loading normalization stats …")
    input_stats, output_stats = load_normalization_stats(checkpoint_path)

    if camera_names is None:
        camera_names = sorted(
            key[len("observation.images.") :] for key in input_stats if key.startswith("observation.images.")
        )
        print(f"  Auto-detected cameras: {camera_names}")

    if not camera_names:
        raise ValueError(
            "No camera keys found in normalization stats. "
            "Pass camera_names explicitly if your checkpoint uses a different naming convention."
        )

    print(f"Loading ACTPolicy from {checkpoint_path} …")
    policy = ACTPolicy.from_pretrained(checkpoint_path)
    policy.cpu().eval()

    state_dim: int = policy.model.encoder_robot_state_input_proj.in_features

    print("\n[1/2] Exporting VisionEncoder (per camera) …")
    dummy_image = torch.zeros(1, 3, int(image_height), int(image_width))

    vision_onnx_paths: dict[str, str] = {}
    dummy_cam_feat: Tensor | None = None
    vision_wrapper_first: ACTVisionEncoderONNX | None = None
    for cam_name in camera_names:
        image_key = f"observation.images.{cam_name}"
        vision_wrapper = ACTVisionEncoderONNX(policy, image_key, input_stats)
        vision_wrapper.cpu().eval()

        per_cam_path = os.path.join(output_dir, f"act_vision_encoder_{cam_name}.onnx")
        with torch.no_grad():
            torch.onnx.export(
                vision_wrapper,
                dummy_image,
                per_cam_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["image"],
                output_names=["cam_features"],
                dynamic_axes=None,
            )
        vision_onnx_paths[cam_name] = per_cam_path
        print(f"  Saved → {per_cam_path}")

        if dummy_cam_feat is None:
            with torch.no_grad():
                dummy_cam_feat = vision_wrapper(dummy_image)
            vision_wrapper_first = vision_wrapper

    assert dummy_cam_feat is not None
    assert vision_wrapper_first is not None

    first_cam_path = vision_onnx_paths[camera_names[0]]

    print("\n[2/2] Exporting TransformerLayers …")
    transformer_wrapper = ACTTransformerONNX(policy, camera_names, input_stats, output_stats)
    transformer_wrapper.cpu().eval()

    dummy_state = torch.zeros(1, state_dim)
    dummy_cam_feats = tuple(dummy_cam_feat.clone() for _ in camera_names)
    input_names = ["state"] + [f"cam_features_{name}" for name in camera_names]
    transformer_onnx_path = os.path.join(output_dir, "act_transformer.onnx")

    with torch.no_grad():
        torch.onnx.export(
            transformer_wrapper,
            (dummy_state, *dummy_cam_feats),
            transformer_onnx_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=input_names,
            output_names=["actions"],
            dynamic_axes=None,
        )
    print(f"  Saved → {transformer_onnx_path}")

    print("\n[Verify] ONNX model integrity …")
    for path in list(vision_onnx_paths.values()) + [transformer_onnx_path]:
        onnx.checker.check_model(onnx.load(path))
        print(f"  PASSED  {os.path.basename(path)}")

    print("\n[Consistency] PyTorch wrappers vs ONNX Runtime …")
    _verify_consistency(
        vision_wrapper_first,
        transformer_wrapper,
        first_cam_path,
        transformer_onnx_path,
        camera_names,
        dummy_image,
        dummy_state,
    )

    print(f"\nExport complete.  Files in: {output_dir}")
    return first_cam_path, transformer_onnx_path


def _verify_consistency(
    vision_wrapper: ACTVisionEncoderONNX,
    transformer_wrapper: ACTTransformerONNX,
    vision_onnx_path: str,
    transformer_onnx_path: str,
    camera_names: list[str],
    dummy_image: Tensor,
    dummy_state: Tensor,
) -> None:
    with torch.no_grad():
        cam_feats_torch = [vision_wrapper(dummy_image) for _ in camera_names]
        actions_torch = transformer_wrapper(dummy_state, *cam_feats_torch).cpu().numpy()

    vision_sess = ort.InferenceSession(vision_onnx_path, providers=["CPUExecutionProvider"])
    transformer_sess = ort.InferenceSession(transformer_onnx_path, providers=["CPUExecutionProvider"])

    cam_feats_onnx = [
        vision_sess.run(None, {"image": dummy_image.numpy()})[0] for _ in camera_names
    ]

    transformer_inputs = {"state": dummy_state.numpy()}
    for name, feat in zip(camera_names, cam_feats_onnx):
        transformer_inputs[f"cam_features_{name}"] = feat

    actions_onnx = transformer_sess.run(None, transformer_inputs)[0]

    max_diff = float(np.max(np.abs(actions_torch - actions_onnx)))
    is_close = bool(np.allclose(actions_torch, actions_onnx, rtol=1e-3, atol=1e-5))
    print(f"  Max abs diff : {max_diff:.2e}")
    print(f"  allclose     : {is_close}")
    if not is_close:
        print(
            "  WARNING: outputs differ beyond tolerance. "
            "Check for unsupported ops or numerical precision issues."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export an ACT policy checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the pretrained_model directory (contains model.safetensors, config.json, …).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where ONNX files will be written.",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        metavar="CAM",
        help="Camera names in order, e.g. --cameras top wrist. "
        "Auto-detected from normalization stats when not specified.",
    )
    parser.add_argument(
        "--image_height",
        type=int,
        default=None,
        help="Input image height. Auto-read from train_config.json when not specified.",
    )
    parser.add_argument(
        "--image_width",
        type=int,
        default=None,
        help="Input image width. Auto-read from train_config.json when not specified.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    args = parser.parse_args()

    export_act_onnx(
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        camera_names=args.cameras,
        image_height=args.image_height,
        image_width=args.image_width,
        opset_version=args.opset,
    )

