"""EpiGrid - parallel & distributed spatial epidemic simulator."""
import os

# We parallelise explicitly (threads / processes / MPI ranks).  Stop the BLAS /
# OpenMP libraries inside NumPy from *also* starting one thread per core in every
# worker process: that oversubscribes the CPU and, on Windows, each process
# reserves per-thread buffers that can exhaust memory.  Child processes inherit
# these variables, so this must run before NumPy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
