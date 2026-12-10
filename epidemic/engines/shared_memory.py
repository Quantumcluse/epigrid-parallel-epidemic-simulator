"""
Multiprocessing with shared memory (true parallelism, no GIL).

* Two grid buffers live in OS shared memory (double buffering): on day t every
  worker process reads buffer t%2 and writes its own rows of buffer (t+1)%2.
* Each worker owns a horizontal strip of rows (1-D domain decomposition) and
  reads its neighbours' boundary rows directly from shared memory.
* Per-worker state counts are written to a shared array; after a barrier every
  worker sums them (a shared-memory all-reduce) to get the global infected
  fraction needed for the next day.
* Barriers synchronise the workers between days (bulk-synchronous parallel).
"""
import multiprocessing as mp
import queue
import threading
from multiprocessing import shared_memory

import numpy as np

from .base import Engine
from ..model import Params, init_block, step_rows, step_constants, step_key, count_states, \
    seed_infection, downsample, split_rows, N_STATES

CMD_INIT, CMD_RUN, CMD_EXIT = 0, 1, 2


def _worker(wid, r0, r1, pdict, names, nw, b_start, done_q, b_step):
    P = Params.from_dict(pdict)
    H, W = P.height, P.width
    shms = [shared_memory.SharedMemory(name=n) for n in names]
    bufs = [np.ndarray((H, W), np.uint8, buffer=shms[0].buf),
            np.ndarray((H, W), np.uint8, buffer=shms[1].buf)]
    cnt = np.ndarray((2, nw, N_STATES), np.int64, buffer=shms[2].buf)
    ctrl = np.ndarray((4,), np.int64, buffer=shms[3].buf)
    tun = np.ndarray((8,), np.float64, buffer=shms[4].buf)
    try:
        while True:
            b_start.wait()
            cmd = int(ctrl[0])
            if cmd == CMD_EXIT:
                break
            if cmd == CMD_INIT:                       # distributed initialisation
                bufs[0][r0:r1] = init_block(P, r0, r1)
                cnt[0, wid] = count_states(bufs[0][r0:r1])
            elif cmd == CMD_RUN:
                n, step = int(ctrl[1]), int(ctrl[2])
                P = P.with_tunables(tun[:7])
                for _ in range(n):
                    par = step % 2
                    src, dst = bufs[par], bufs[1 - par]
                    totals = cnt[par].sum(axis=0)     # all-reduce via shared memory
                    consts = step_constants(P, totals)
                    c = step_rows(src, r0, r1, r0, W, step_key(P.seed, step), consts,
                                      dst[r0:r1])
                    cnt[1 - par, wid] = c
                    step += 1
                    b_step.wait()                     # day boundary
            done_q.put(wid)                           # report completion
    finally:
        del bufs, cnt, ctrl, tun
        for s in shms:
            s.close()


class SharedMemoryEngine(Engine):
    key = "processes"
    label = "Multiprocessing + shared memory"
    concept = "Shared memory · processes · barriers"
    description = ("Worker processes own row strips of a grid in OS shared memory; "
                   "double buffering + barrier per day.")

    def __init__(self, params, workers=4):
        super().__init__(params, workers)
        P = self.P
        H, W, nw = P.height, P.width, self.workers
        self.strips = split_rows(H, nw)
        nw = self.workers = len(self.strips)
        sizes = [H * W, H * W, 2 * nw * N_STATES * 8, 4 * 8, 8 * 8]
        self.shms = [shared_memory.SharedMemory(create=True, size=s) for s in sizes]
        self.bufs = [np.ndarray((H, W), np.uint8, buffer=self.shms[0].buf),
                     np.ndarray((H, W), np.uint8, buffer=self.shms[1].buf)]
        self.cnt = np.ndarray((2, nw, N_STATES), np.int64, buffer=self.shms[2].buf)
        self.ctrl = np.ndarray((4,), np.int64, buffer=self.shms[3].buf)
        self.tun = np.ndarray((8,), np.float64, buffer=self.shms[4].buf)
        self.cnt[:] = 0
        self.tun[:7] = P.tunable_vector()

        ctx = mp.get_context("spawn")
        self.b_start = ctx.Barrier(nw + 1)
        self.done_q = ctx.Queue()
        b_step = ctx.Barrier(nw)
        names = [s.name for s in self.shms]
        self.procs = [ctx.Process(target=_worker, daemon=True,
                                  args=(i, r0, r1, P.to_dict(), names, nw,
                                        self.b_start, self.done_q, b_step))
                      for i, (r0, r1) in enumerate(self.strips)]
        for p in self.procs:
            p.start()
        self._command(CMD_INIT)

    def _dead_error(self):
        codes = [p.exitcode for p in self.procs]
        return RuntimeError(f"a worker process died (exit codes {codes}); "
                            "check memory / the server console")

    def _command(self, cmd, n=0):
        self.ctrl[0], self.ctrl[1], self.ctrl[2] = cmd, n, self.step_index
        try:
            self.b_start.wait(timeout=120)        # workers are idle, so this is quick
        except threading.BrokenBarrierError:
            raise self._dead_error() from None
        if cmd == CMD_EXIT:
            return
        remaining = self.workers
        while remaining:                          # wait for all, but notice crashes
            try:
                self.done_q.get(timeout=0.5)
                remaining -= 1
            except queue.Empty:
                if not all(p.is_alive() for p in self.procs):
                    raise self._dead_error()

    def step(self, n=1):
        self.tun[:7] = self.P.tunable_vector()
        self._command(CMD_RUN, n)
        self.step_index += n

    @property
    def _cur(self):
        return self.bufs[self.step_index % 2]

    def counts(self):
        return self.cnt[self.step_index % 2].sum(axis=0)

    def frame(self, stride):
        return downsample(self._cur, 0, stride).copy()

    def grid(self):
        return self._cur.copy()

    def seed_infection(self, row, col, radius=4):
        cur = self._cur                       # workers are idle between commands
        seed_infection(cur, 0, row, col, radius)
        par = self.step_index % 2
        for i, (r0, r1) in enumerate(self.strips):
            self.cnt[par, i] = count_states(cur[r0:r1])

    def close(self):
        if not getattr(self, "procs", None):
            return
        if all(p.is_alive() for p in self.procs):    # don't wait on a broken barrier
            try:
                self._command(CMD_EXIT)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.procs = []
        del self.bufs, self.cnt, self.ctrl, self.tun
        for s in self.shms:
            s.close()
            try:
                s.unlink()
            except FileNotFoundError:
                pass
