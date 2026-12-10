"""
True MPI version for running on a cluster (or several machines).

    pip install mpi4py            # needs MS-MPI on Windows / OpenMPI on Linux
    mpiexec -n 4 python -m epidemic.mpi_run --size 4000 --steps 100

Same algorithm as engines/message_passing.py, expressed with MPI collectives:
    * Sendrecv          - halo (ghost-row) exchange with neighbours
    * Allreduce         - global state counts every day
    * Gatherv           - final grid to rank 0 for the correctness checksum
Rank 0 prints the run time and the checksum, which must match the sequential
engine's checksum for the same size/steps/seed, e.g. for the run above:

    python -c "from epidemic.engines import create_engine; from epidemic.model import Params; e = create_engine('sequential', Params(width=4000, height=4000, seed=42)); e.step(100); print(e.checksum())"
"""
import argparse
import time

import numpy as np

from .model import Params, init_block, step_block, step_constants, step_key, count_states, \
    split_rows, checksum, EMPTY


def main():
    from mpi4py import MPI

    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, nprocs = comm.Get_rank(), comm.Get_size()
    P = Params(width=args.size, height=args.size, seed=args.seed)
    W = P.width
    r0, r1 = split_rows(P.height, nprocs)[rank]
    h = r1 - r0
    up = rank - 1 if rank > 0 else MPI.PROC_NULL
    down = rank + 1 if rank < nprocs - 1 else MPI.PROC_NULL

    cur = np.full((h + 2, W), EMPTY, np.uint8)
    nxt = cur.copy()
    cur[1:-1] = init_block(P, r0, r1)            # every rank builds its own strip
    local = count_states(cur[1:-1])
    totals = np.zeros_like(local)
    comm.Allreduce(local, totals, op=MPI.SUM)

    comm.Barrier()
    t0 = MPI.Wtime()
    for step in range(args.steps):
        consts = step_constants(P, totals)
        # halo exchange: send my top row up / receive ghost from below, and vice versa
        comm.Sendrecv(cur[1], dest=up, recvbuf=cur[-1], source=down)
        comm.Sendrecv(cur[-2], dest=down, recvbuf=cur[0], source=up)
        _, c = step_block(np, cur, 1, h + 1, r0, W, step_key(P.seed, step), consts,
                          out=nxt[1:-1])
        cur, nxt = nxt, cur
        comm.Allreduce(c.astype(np.int64), totals, op=MPI.SUM)
    comm.Barrier()
    elapsed = MPI.Wtime() - t0

    sizes = comm.gather(h * W, root=0)
    full = np.empty((P.height, W), np.uint8) if rank == 0 else None
    comm.Gatherv(np.ascontiguousarray(cur[1:-1]), [full, sizes] if rank == 0 else None, root=0)
    if rank == 0:
        print(f"MPI ranks={nprocs} grid={P.height}x{W} steps={args.steps} "
              f"time={elapsed:.3f}s  steps/s={args.steps / elapsed:.2f}  "
              f"checksum={checksum(full)}  counts={totals.tolist()}")


if __name__ == "__main__":
    main()
