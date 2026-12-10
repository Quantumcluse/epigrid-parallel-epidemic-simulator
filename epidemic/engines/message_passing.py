"""
Distributed-memory engine: message passing with halo (ghost-row) exchange.

This engine is written the way an MPI program is written, but uses
multiprocessing Pipes so it runs anywhere without an MPI installation
(the real MPI version is epidemic/mpi_run.py).

* Each worker process owns ONLY its strip of the grid, plus one ghost row
  above and below.  No memory is shared.
* Every day, neighbours exchange boundary rows (halo exchange).  Even ranks
  send first, odd ranks receive first - the classic ordering that avoids
  deadlock with blocking sends.
* The coordinator (rank "root") gathers per-worker counts, computes the
  global step constants and broadcasts them back (an all-reduce through root).
* For visualisation each worker downsamples locally and the root gathers the
  small pieces - only ~1/stride^2 of the data crosses the wire.
"""
import multiprocessing as mp

import numpy as np

from .base import Engine
from ..model import Params, init_block, step_rows, step_key, step_constants, count_states, \
    seed_infection, downsample, split_rows, EMPTY


def _exchange_halos(local, rank, up, down):
    W = local.shape[1]
    top, bot = local[1].tobytes(), local[-2].tobytes()

    def recv(conn):
        return np.frombuffer(conn.recv_bytes(), np.uint8, count=W)

    if rank % 2 == 0:
        if down is not None: down.send_bytes(bot)
        if up is not None: up.send_bytes(top)
        if down is not None: local[-1] = recv(down)
        if up is not None: local[0] = recv(up)
    else:
        if up is not None: local[0] = recv(up)
        if down is not None: local[-1] = recv(down)
        if up is not None: up.send_bytes(top)
        if down is not None: down.send_bytes(bot)


def _worker(rank, r0, r1, pdict, up, down, root):
    P = Params.from_dict(pdict)
    W, h = P.width, r1 - r0
    cur = np.full((h + 2, W), EMPTY, np.uint8)      # local strip + 2 ghost rows
    nxt = cur.copy()
    cur[1:-1] = init_block(P, r0, r1)
    root.send_bytes(count_states(cur[1:-1]).tobytes())
    step = 0
    while True:
        msg = root.recv()
        cmd = msg[0]
        if cmd == "run":
            for _ in range(msg[1]):
                consts = np.frombuffer(root.recv_bytes(), np.float64)   # broadcast
                _exchange_halos(cur, rank, up, down)                    # halo exchange
                c = step_rows(cur, 1, h + 1, r0, W, step_key(P.seed, step), consts,
                                  nxt[1:-1])
                cur, nxt = nxt, cur
                step += 1
                root.send_bytes(c.astype(np.int64).tobytes())           # reduce
        elif cmd == "frame":
            sub = np.ascontiguousarray(downsample(cur[1:-1], r0, msg[1]))
            root.send((sub.shape, sub.tobytes()))
        elif cmd == "grid":
            root.send_bytes(cur[1:-1].tobytes())
        elif cmd == "seed":
            seed_infection(cur[1:-1], r0, msg[1], msg[2], msg[3])
            root.send_bytes(count_states(cur[1:-1]).tobytes())
        elif cmd == "exit":
            break


class MessagePassingEngine(Engine):
    key = "message_passing"
    label = "Distributed memory (message passing)"
    concept = "Distributed memory · halo exchange · all-reduce"
    description = ("MPI-style: each process holds only its strip; boundary rows are "
                   "exchanged every day and counts are reduced through the root.")

    def __init__(self, params, workers=4):
        super().__init__(params, workers)
        P = self.P
        self.strips = split_rows(P.height, self.workers)
        nw = self.workers = len(self.strips)
        ctx = mp.get_context("spawn")
        links = [ctx.Pipe() for _ in range(nw - 1)]      # link i joins rank i and i+1
        self.roots = []
        self.procs = []
        for rank, (r0, r1) in enumerate(self.strips):
            mine, theirs = ctx.Pipe()
            up = links[rank - 1][1] if rank > 0 else None
            down = links[rank][0] if rank < nw - 1 else None
            p = ctx.Process(target=_worker, daemon=True,
                            args=(rank, r0, r1, P.to_dict(), up, down, theirs))
            p.start()
            self.roots.append(mine)
            self.procs.append(p)
        self._counts = self._gather_counts()

    def _wait(self, conn):
        """Block until `conn` has data, but fail fast if any worker has died."""
        while not conn.poll(0.5):
            if not all(p.is_alive() for p in self.procs):
                codes = [p.exitcode for p in self.procs]
                raise RuntimeError(f"a worker process died (exit codes {codes})")
        return conn

    def _gather_counts(self):
        return np.sum([np.frombuffer(self._wait(c).recv_bytes(), np.int64) for c in self.roots],
                      axis=0)

    def step(self, n=1):
        for c in self.roots:
            c.send(("run", n))
        for _ in range(n):
            consts = step_constants(self.P, self._counts).tobytes()
            for c in self.roots:
                c.send_bytes(consts)
            self._counts = self._gather_counts()
            self.step_index += 1

    def counts(self):
        return self._counts.copy()

    def frame(self, stride):
        for c in self.roots:
            c.send(("frame", stride))
        parts = []
        for c in self.roots:
            shape, data = self._wait(c).recv()
            parts.append(np.frombuffer(data, np.uint8).reshape(shape))
        return np.concatenate(parts)

    def grid(self):
        for c in self.roots:
            c.send(("grid",))
        W = self.P.width
        return np.concatenate([np.frombuffer(self._wait(c).recv_bytes(), np.uint8).reshape(-1, W)
                               for c in self.roots])

    def seed_infection(self, row, col, radius=4):
        for c in self.roots:
            c.send(("seed", row, col, radius))
        self._counts = self._gather_counts()

    def close(self):
        for c in getattr(self, "roots", []):
            try:
                c.send(("exit",))
            except Exception:
                pass
        for p in getattr(self, "procs", []):
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.procs, self.roots = [], []
