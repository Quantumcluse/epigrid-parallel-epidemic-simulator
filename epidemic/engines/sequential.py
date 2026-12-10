"""Baseline: single-core, vectorised NumPy.  All speedups are measured against this."""
import numpy as np

from .base import Engine
from ..model import init_block, step_rows, step_constants, step_key, count_states, \
    seed_infection, downsample


class SequentialEngine(Engine):
    key = "sequential"
    label = "Sequential (1 core)"
    concept = "Baseline"
    description = "Vectorised NumPy on a single core. Reference for speedup and correctness."
    parallel = False

    def __init__(self, params, workers=1):
        super().__init__(params, 1)
        P = self.P
        self.cur = init_block(P, 0, P.height)
        self.nxt = np.empty_like(self.cur)
        self._counts = count_states(self.cur)

    def step(self, n=1):
        P = self.P
        for _ in range(n):
            consts = step_constants(P, self._counts)
            c = step_rows(self.cur, 0, P.height, 0, P.width,
                              step_key(P.seed, self.step_index), consts, self.nxt)
            self._counts = c.astype(np.int64)
            self.cur, self.nxt = self.nxt, self.cur
            self.step_index += 1

    def counts(self):
        return self._counts.copy()

    def frame(self, stride):
        return downsample(self.cur, 0, stride).copy()

    def grid(self):
        return self.cur.copy()

    def seed_infection(self, row, col, radius=4):
        seed_infection(self.cur, 0, row, col, radius)
        self._counts = count_states(self.cur)
