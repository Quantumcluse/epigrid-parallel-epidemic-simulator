"""
Compiled multithreading with Numba (parallel=True / prange).

The kernel is JIT-compiled to machine code and the row loop is split across
native threads with no GIL - the closest Python gets to OpenMP's
`#pragma omp parallel for`.  It uses exactly the same RNG as the NumPy kernel,
so results stay bit-identical.
"""
import numpy as np

from .base import Engine
from ..model import init_block, step_constants, step_key, count_states, \
    seed_infection, downsample, S, E, I, R, D, N_STATES

try:
    import numba
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    _C0 = np.uint64(0x9E3779B97F4A7C15)
    _C1 = np.uint64(0xBF58476D1CE4E5B9)
    _C2 = np.uint64(0x94D049BB133111EB)
    _SH30, _SH27, _SH31, _SH11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
    _INV = 1.0 / 9007199254740992.0

    @njit(inline="always")
    def _uniform(z):
        z = z + _C0
        z = (z ^ (z >> _SH30)) * _C1
        z = (z ^ (z >> _SH27)) * _C2
        z = z ^ (z >> _SH31)
        return float(z >> _SH11) * _INV

    @njit(parallel=True, cache=True)
    def _step_kernel(cur, nxt, key, table, vacc, sigma, gamma, gd, row_counts):
        H, W = cur.shape
        uW = np.uint64(W)
        for i in prange(H):                      # <- parallel loop over rows
            for c in range(row_counts.shape[1]):
                row_counts[i, c] = 0
            ui = np.uint64(i) * uW
            for j in range(W):
                s = cur[i, j]
                ns = s
                if s == S or s == E or s == I:
                    u = _uniform((ui + np.uint64(j)) ^ key)
                    if s == S:
                        k = 0
                        for di in range(-1, 2):
                            ii = i + di
                            if ii < 0 or ii >= H:
                                continue
                            for dj in range(-1, 2):
                                jj = j + dj
                                if (di == 0 and dj == 0) or jj < 0 or jj >= W:
                                    continue
                                if cur[ii, jj] == I:
                                    k += 1
                        p = table[k]
                        if u < p:
                            ns = E
                        elif u < p + vacc:
                            ns = R
                    elif s == E:
                        if u < sigma:
                            ns = I
                    else:
                        if u < gd:
                            ns = D
                        elif u < gamma:
                            ns = R
                nxt[i, j] = ns
                row_counts[i, ns] += 1


class NumbaEngine(Engine):
    key = "numba"
    label = "Numba JIT (native threads)"
    concept = "Shared memory · compiled parallel loop (OpenMP-style)"
    description = "JIT-compiled kernel; rows split across native threads with prange, no GIL."

    @classmethod
    def available(cls):
        return (True, "") if _HAVE_NUMBA else (False, "numba is not installed")

    def __init__(self, params, workers=4):
        super().__init__(params, workers)
        P = self.P
        self.workers = min(self.workers, numba.config.NUMBA_NUM_THREADS)
        self.cur = init_block(P, 0, P.height)
        self.nxt = np.empty_like(self.cur)
        self.row_counts = np.zeros((P.height, N_STATES), np.int64)
        self._counts = count_states(self.cur)
        # warm up the JIT so compile time is not counted in the benchmark
        tiny = np.zeros((4, 4), np.uint8)
        _step_kernel(tiny, tiny.copy(), np.uint64(1), np.zeros(9), 0.0, 0.0, 0.0, 0.0,
                     np.zeros((4, N_STATES), np.int64))

    def step(self, n=1):
        P = self.P
        numba.set_num_threads(self.workers)
        for _ in range(n):
            c = step_constants(P, self._counts)
            _step_kernel(self.cur, self.nxt, np.uint64(step_key(P.seed, self.step_index)),
                         c[:9].copy(), c[9], c[10], c[11], c[12], self.row_counts)
            self._counts = self.row_counts.sum(axis=0)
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
