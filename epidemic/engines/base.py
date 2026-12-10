"""Common interface for all simulation engines."""
from __future__ import annotations

import numpy as np

from ..model import Params, TUNABLES, split_rows, checksum


class Engine:
    key = "base"
    label = "Base"
    concept = ""          # which PDC concept the engine demonstrates
    description = ""
    parallel = True

    def __init__(self, params: Params, workers: int = 1):
        self.P = params
        self.workers = max(1, int(workers)) if self.parallel else 1
        self.step_index = 0

    # --- availability (e.g. GPU engine needs CuPy + CUDA device)
    @classmethod
    def available(cls):
        return True, ""

    # --- must be implemented
    def step(self, n: int = 1): raise NotImplementedError
    def counts(self) -> np.ndarray: raise NotImplementedError
    def frame(self, stride: int) -> np.ndarray: raise NotImplementedError
    def grid(self) -> np.ndarray: raise NotImplementedError
    def seed_infection(self, row: int, col: int, radius: int = 4): raise NotImplementedError

    # --- shared behaviour
    def update_params(self, **tun):
        d = self.P.to_dict()
        d.update({k: float(v) for k, v in tun.items() if k in TUNABLES})
        self.P = Params.from_dict(d)

    def partition(self):
        """Row ranges owned by each worker (drawn as an overlay in the UI)."""
        return split_rows(self.P.height, self.workers)

    def checksum(self) -> str:
        return checksum(self.grid())

    def close(self):
        pass

    def info(self):
        return {"key": self.key, "label": self.label, "workers": self.workers,
                "partition": self.partition()}
