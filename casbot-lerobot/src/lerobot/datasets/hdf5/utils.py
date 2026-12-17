"""
Utility functions for HDF5 dataset processing.

This module provides tools for motion segment detection in robotic trajectories.
"""

import numpy as np
from typing import Optional, Tuple


def find_motion_segment(
    q: np.ndarray,
    dims: list = [1, 2, 3, 8, 9, 10],
    pos_thresh: float = 0.01,
    smooth_window: int = 5,
    min_consecutive: int = 5,
) -> Tuple[Optional[int], Optional[int]]:
    """
    只通过“相对静止位姿的偏离（L2范数）”来找中间运动段：
      start: 从前往后找，以 q[0] 为静止参考
      end:   从后往前找，以 q[-1] 为静止参考

    参数
    ----
    q : np.ndarray, shape (T, D)
        关节角序列（弧度）
    dims : list[int] | None
        用哪些维度来判断运动。例如 [0,2,3]。
        None 或 [] 表示使用所有维度。
    pos_thresh : float
        偏离阈值（L2范数，单位 rad）
    smooth_window : int
        对偏离量做滑动平均平滑，>=1
    min_consecutive : int
        判定进入/退出运动段所需的最少连续“在动”帧数

    返回
    ----
    (start_idx, end_idx) : (int|None, int|None)
        运动段起止 index（包含端点）。若检测失败返回 (None, None)。
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2:
        raise ValueError(f"q must be 2D (T, D), got shape {q.shape}")
    T, D = q.shape
    if T < 2:
        return (None, None)

    # 维度选择
    if dims is None or len(dims) == 0:
        dims_idx = np.arange(D)
    else:
        dims_idx = np.asarray(dims, dtype=int)
        if np.any(dims_idx < 0) or np.any(dims_idx >= D):
            raise ValueError(f"dims has out-of-range index. D={D}, dims={dims}")

    def moving_average(x: np.ndarray, w: int) -> np.ndarray:
        if w is None or w <= 1:
            return x
        w = int(w)
        kernel = np.ones(w, dtype=float) / w
        return np.convolve(x, kernel, mode="same")

    # --- start：相对 q[0] 的偏离 ---
    q_ref_start = q[0, dims_idx]
    dev_start = np.linalg.norm(q[:, dims_idx] - q_ref_start[None, :], axis=1)  # (T,)
    dev_start_s = moving_average(dev_start, smooth_window)
    moving_start = dev_start_s > pos_thresh

    start_idx = None
    consec = 0
    for i in range(T):
        if moving_start[i]:
            consec += 1
            if consec >= min_consecutive:
                start_idx = i - min_consecutive + 1
                break
        else:
            consec = 0

    if start_idx is None:
        return (None, None)

    # --- end：相对 q[-1] 的偏离（倒序找）---
    q_ref_end = q[-1, dims_idx]
    dev_end = np.linalg.norm(q[:, dims_idx] - q_ref_end[None, :], axis=1)
    dev_end_s = moving_average(dev_end, smooth_window)
    moving_end = dev_end_s > pos_thresh

    end_idx = None
    consec = 0
    # 从后往前找“连续在动”，找到后取该 run 的最后一个点作为 end
    for i in range(T - 1, -1, -1):
        if moving_end[i]:
            consec += 1
            if consec >= min_consecutive:
                # 在倒序里，i 是该连续段的“最左端”（更早），右端就是 i+min_consecutive-1
                end_idx = i + min_consecutive - 1
                break
        else:
            consec = 0

    if end_idx is None:
        return (None, None)

    # 基本一致性：end 不应早于 start
    if end_idx < start_idx:
        return (None, None)

    return int(start_idx), int(end_idx)