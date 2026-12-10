# EpiGrid: a parallel and distributed epidemic simulator

A spatial **SEIRD** epidemic simulator (agent-based, one person per grid cell) that
runs the same model on six execution engines, so the effect of each Parallel and
Distributed Computing technique can be seen and measured. It has an interactive
web frontend with a live map, epidemic curves, live interventions and a
benchmarking dashboard.

See **[docs/PROPOSAL.md](docs/PROPOSAL.md)** for the semester project proposal.

## Quick start (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python run_server.py
```

Open **http://127.0.0.1:8000** in your browser.

Linux/macOS: use `.venv/bin/python` instead of `.\.venv\Scripts\python`.

> **Windows tip:** keep the project in a short path such as `C:\epigrid`. Numba's DLLs
> fail to load ("filename or extension is too long") when the venv sits more than about 100
> characters deep. On Windows, multiprocessing starts each worker by *spawning* a fresh
> Python, so the first initialisation of a process-based engine takes 1–2 s.

## Using the app

| Tab | What you can do |
|---|---|
| **Simulation** | Pick an engine and a worker count, initialise, then Play. Click the map to start an outbreak. Change lockdown, vaccination, transmission and other settings while it runs. Turn on *Worker partition* to see which worker owns which rows. |
| **Benchmark** | Run strong- or weak-scaling experiments across engines and worker counts. Shows speedup, efficiency, the Karp–Flatt serial fraction and a correctness check. Results are saved as CSV and PNG files in `results/`. |
| **How it works** | Explains the model, the domain decomposition and halo exchange, and which PDC concept each engine demonstrates. |

## Engines

| Key | Technique | File |
|---|---|---|
| `sequential` | Single-core vectorised NumPy with cache blocking (the baseline) | `epidemic/engines/sequential.py` |
| `threads` | Thread pool over shared memory (shows the effect of the GIL) | `epidemic/engines/threaded.py` |
| `numba` | JIT-compiled `prange` loop on native threads (OpenMP-style) | `epidemic/engines/numba_engine.py` |
| `processes` | Processes + OS shared memory, double buffering, barriers | `epidemic/engines/shared_memory.py` |
| `message_passing` | Distributed memory: halo exchange + reduce/broadcast (MPI-style) | `epidemic/engines/message_passing.py` |
| `gpu` | CUDA via CuPy (needs an NVIDIA GPU) | `epidemic/engines/gpu_cupy.py` |
| MPI (CLI) | Real MPI with `Sendrecv` / `Allreduce` / `Gatherv` for clusters | `epidemic/mpi_run.py` |

## Command-line tools

```powershell
# correctness: every engine and worker count must match the sequential grid bit for bit
.\.venv\Scripts\python -m tests.test_correctness

# strong scaling (fixed 2000x2000 grid)
.\.venv\Scripts\python -m epidemic.benchmark --size 2000 --steps 20 --workers 1 2 4 6

# weak scaling (grid grows with the worker count)
.\.venv\Scripts\python -m epidemic.benchmark --scaling weak --size 600 --workers 1 2 4 6

# real MPI (after: pip install mpi4py, plus MS-MPI on Windows or OpenMPI on Linux)
mpiexec -n 4 python -m epidemic.mpi_run --size 4000 --steps 100
```

The optional GPU engine needs `pip install cupy-cuda12x` (pick the build that
matches your CUDA version). It then appears in the engine list automatically.

## Project layout

```
epidemic/
  model.py              SEIRD model, counter-based RNG, kernel, decomposition helpers
  engines/              the six engines (one file each)
  benchmark.py          speedup / efficiency / Karp-Flatt / correctness, CSV + PNG output
  mpi_run.py            mpi4py version for clusters
server/app.py           FastAPI: REST + WebSocket streaming of frames and stats
web/                    frontend (HTML/CSS/vanilla JS, no build step)
tests/                  bit-exact correctness test across all engines
results/                benchmark outputs
```

## Why every engine gives the same answer

Each cell's random number for a given day is a hash of `(seed, day, cell index)`
(a splitmix64 hash used as a counter-based generator), not a draw from a shared
random stream. So the result does not depend on which worker updates a cell, or
in what order. Every engine, with any number of workers, must produce a
bit-identical grid, and the benchmark checks this with a checksum.
