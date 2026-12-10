"""
Multithreading with a thread pool.

The grid is split into row strips; each thread updates one strip per day.
Threads share memory, so halo rows are simply read from the shared array.
Python's GIL normally prevents threads from running Python code in parallel,
but NumPy releases the GIL inside large array operations - so this engine
shows *partial* speedup, which is a useful lesson in itself (see Numba engine).
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .base import Engine
from ..model import init_block, step_rows, step_constants, step_key, count_states, \
    seed_infection, downsample, split_rows


class ThreadedEngine(Engine):
    key = "threads"
    label = "Multithreading (thread pool)"
    concept = "Shared memory · threads · GIL"
    description = "Row strips updated by a ThreadPoolExecutor. Limited by Python's GIL."

    def __init__(self, params, workers=4):
        super().__init__(params, workers)
        P = self.P
        self.cur = init_block(P, 0, P.height)
        self.nxt = np.empty_like(self.cur)
        self._counts = count_states(self.cur)
        self.strips = split_rows(P.height, self.workers)
        self.pool = ThreadPoolExecutor(max_workers=self.workers)

    def _work(self, r0, r1, key, consts):
        c = step_rows(self.cur, r0, r1, r0, self.P.width, key, consts,
                          self.nxt[r0:r1])
        return c

    def step(self, n=1):
        P = self.P
        for _ in range(n):
            consts = step_constants(P, self._counts)
            key = step_key(P.seed, self.step_index)
            futs = [self.pool.submit(self._work, r0, r1, key, consts) for r0, r1 in self.strips]
            self._counts = np.sum([f.result() for f in futs], axis=0).astype(np.int64)  # reduction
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

    def close(self):
        self.pool.shutdown(wait=True)
