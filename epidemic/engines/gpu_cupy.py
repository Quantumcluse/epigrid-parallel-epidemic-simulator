"""
GPU engine (NVIDIA CUDA via CuPy).

The same vectorised kernel as the sequential engine, but every array lives in
GPU memory, so each element-wise operation runs as a CUDA kernel over
millions of cells at once (data parallelism / SIMT).  Only the small downsampled
frame and the 6 state counts are copied back to the host each frame.

Requires an NVIDIA GPU and `pip install cupy-cuda12x` (match your CUDA version).
"""
import numpy as np

from .base import Engine
from ..model import init_block, step_block, step_constants, step_key, count_states, \
    seed_infection, downsample

try:
    import cupy as cp
    _HAVE_CUPY = True
except Exception:
    cp = None
    _HAVE_CUPY = False


class CupyEngine(Engine):
    key = "gpu"
    label = "GPU (CUDA via CuPy)"
    concept = "GPU · data parallelism (SIMT)"
    description = "Whole grid in GPU memory; each array operation is a CUDA kernel."
    parallel = False   # parallelism is inside the GPU, not a worker count

    @classmethod
    def available(cls):
        if not _HAVE_CUPY:
            return False, "CuPy not installed (needs an NVIDIA GPU)"
        try:
            if cp.cuda.runtime.getDeviceCount() < 1:
                return False, "no CUDA device found"
        except Exception as e:  # pragma: no cover
            return False, f"CUDA unavailable: {e}"
        return True, ""

    def __init__(self, params, workers=1):
        super().__init__(params, 1)
        P = self.P
        self.cur = cp.asarray(init_block(P, 0, P.height))
        self.nxt = cp.empty_like(self.cur)
        self._counts = count_states(self.cur.get())

    def step(self, n=1):
        P = self.P
        for _ in range(n):
            consts = step_constants(P, self._counts)
            _, c = step_block(cp, self.cur, 0, P.height, 0, P.width,
                              step_key(P.seed, self.step_index), consts, out=self.nxt)
            self._counts = c.get().astype(np.int64)
            self.cur, self.nxt = self.nxt, self.cur
            self.step_index += 1
        cp.cuda.Stream.null.synchronize()

    def counts(self):
        return self._counts.copy()

    def frame(self, stride):
        return downsample(self.cur, 0, stride).get()

    def grid(self):
        return self.cur.get()

    def seed_infection(self, row, col, radius=4):
        g = self.cur.get()
        seed_infection(g, 0, row, col, radius)
        self.cur = cp.asarray(g)
        self._counts = count_states(g)
