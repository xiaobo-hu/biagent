from __future__ import annotations

import numpy as np


class NumpyACTTemporalEnsembler:
    """
    Numpy equivalent of `lerobot.policies.act.modeling_act.ACTTemporalEnsembler`.

    It maintains an online exponentially-weighted average over a rolling window
    of action chunks and returns the next single-step action.

    Notes:
    - Input `actions` must have shape (batch, chunk_size, action_dim).
    - `update()` returns shape (batch, action_dim).
    """

    def __init__(self, temporal_ensemble_coeff: float, chunk_size: int) -> None:
        self.chunk_size = int(chunk_size)
        w = np.exp(-float(temporal_ensemble_coeff) * np.arange(self.chunk_size, dtype=np.float32))
        self.ensemble_weights = w.astype(np.float32)  # (chunk_size,)
        self.ensemble_weights_cumsum = np.cumsum(self.ensemble_weights, axis=0).astype(np.float32)  # (chunk_size,)
        self.reset()

    def reset(self) -> None:
        self.ensembled_actions: np.ndarray | None = None
        # (chunk_size,) count of how many actions are in the ensemble for each time step in the sequence.
        self.ensembled_actions_count: np.ndarray | None = None

    def update(self, actions: np.ndarray) -> np.ndarray:
        """
        Update the temporal ensemble for all time steps and return the next action.

        Args:
            actions: (batch, chunk_size, action_dim)

        Returns:
            (batch, action_dim)
        """
        actions = np.asarray(actions)
        if actions.ndim != 3:
            raise ValueError(f"Expected actions with shape (B, T, A), got shape={actions.shape}")
        if actions.shape[1] != self.chunk_size:
            raise ValueError(
                f"Expected actions.shape[1] == chunk_size ({self.chunk_size}), got {actions.shape[1]}"
            )

        if self.ensembled_actions is None:
            self.ensembled_actions = actions.copy()
            self.ensembled_actions_count = np.ones((self.chunk_size,), dtype=np.int64)
        else:
            if self.ensembled_actions_count is None:
                raise RuntimeError("Invalid internal state: ensembled_actions_count is None.")

            count = self.ensembled_actions_count  # (T-1,) after consumption
            # self.ensembled_actions shape: (B, T-1, A)
            # Online update:
            #   avg *= cumsum[count-1]
            #   avg += new * w[count]
            #   avg /= cumsum[count]
            denom_prev = self.ensemble_weights_cumsum[count - 1].reshape(1, -1, 1)
            denom_new = self.ensemble_weights_cumsum[count].reshape(1, -1, 1)
            w_new = self.ensemble_weights[count].reshape(1, -1, 1)

            self.ensembled_actions = self.ensembled_actions * denom_prev
            self.ensembled_actions = self.ensembled_actions + actions[:, :-1] * w_new
            self.ensembled_actions = self.ensembled_actions / denom_new

            self.ensembled_actions_count = np.clip(count + 1, 1, self.chunk_size)

            self.ensembled_actions = np.concatenate([self.ensembled_actions, actions[:, -1:]], axis=1)
            self.ensembled_actions_count = np.concatenate(
                [self.ensembled_actions_count, np.ones((1,), dtype=self.ensembled_actions_count.dtype)],
                axis=0,
            )

        action = self.ensembled_actions[:, 0]  # (B, A)
        self.ensembled_actions = self.ensembled_actions[:, 1:]  # (B, T-1, A)
        self.ensembled_actions_count = self.ensembled_actions_count[1:]  # (T-1,)
        return action

