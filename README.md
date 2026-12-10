# EpiGrid: Parallel and Distributed Epidemic Simulator

A spatial **SEIRD** epidemic simulator that runs the same agent-based model on
**six execution engines**: sequential, multithreaded, JIT-compiled parallel loops,
multiprocessing with shared memory, distributed-memory message passing, and GPU.
It also includes an MPI version for clusters. A real-time FastAPI + WebSocket
dashboard lets you watch the outbreak spread, change interventions while it runs,
and benchmark every engine side by side.

Every engine, at any worker count, produces a grid that is **bit-identical** to
the sequential run. A counter-based random number generator makes this possible.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![Numba](https://img.shields.io/badge/JIT-Numba-00A3E0)

> Built as a semester project for a Parallel and Distributed Computing (PDC) course.
> The original proposal is in [docs/PROPOSAL.md](docs/PROPOSAL.md).

---

## Problem statement

Epidemics such as dengue, influenza and COVID-19 spread through *space*: from
person to neighbouring person, street to street, and city to city along travel
routes. Agent-based spatial models capture this better than equation-based
models, but they are expensive. The cost grows with:

- **Population:** one update per person per day.
- **Time horizon:** hundreds of simulated days.
- **Scenarios:** many intervention and parameter combinations, each with several random seeds.

On a single core, the optimised NumPy baseline takes about 87 ms per simulated day
for a 2000 × 2000 grid. That is too slow for interactive "what-if" exploration or
large parameter sweeps.

The workload is **data-parallel with local dependencies**. Each cell depends only
on its 8 neighbours and one global quantity, the infectious fraction. That makes it
a textbook case for domain decomposition, halo exchange and collective reduction.
EpiGrid uses it to compare PDC techniques on the same problem.

## Features

- **Spatial SEIRD model:** one person per grid cell, Gaussian "cities" over a rural
  background, incubation, recovery, mortality, long-range travel, lockdown and vaccination.
- **Six interchangeable engines** behind a common `Engine` interface, plus a standalone **mpi4py** script.
- **Bit-exact reproducibility:** a splitmix64 hash of `(seed, day, cell)` replaces a shared
  random stream, so results do not depend on decomposition or scheduling.
- **Interactive dashboard:** a live map, SEIRD curves, click-to-seed outbreaks,
  live parameter tuning, and an overlay showing which worker owns which rows.
- **Benchmark suite:** strong and weak scaling, speedup, efficiency, Karp–Flatt serial
  fraction, throughput and checksum verification, saved as CSV and PNG.
- **Correctness test** that checks every available engine with 1, 2, 3 and 5 workers
  against the sequential grid.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Numerics | NumPy |
| Parallel CPU | `concurrent.futures`, `multiprocessing` (shared memory, pipes, barriers), Numba (`parallel=True`, `prange`) |
| Distributed | Pipe-based message passing; mpi4py with MS-MPI or OpenMPI (optional) |
| GPU | CuPy / CUDA (optional) |
| Backend | FastAPI + Uvicorn (REST and WebSockets) |
| Frontend | HTML5 Canvas, SVG, vanilla JavaScript, no build step |
| Analysis | Matplotlib, CSV |

## Architecture

```
 ┌──────────────────────── Browser (HTML/CSS/JS) ───────────────────────┐
 │ Live map · SEIRD curves · interventions · partition overlay · bench  │
 └───────────────▲──────────────────────────────────┬───────────────────┘
     binary frames + stats (WebSocket)     control / REST (JSON)
 ┌───────────────┴──────────────────────────────────▼───────────────────┐
 │              FastAPI server  (one engine per session)                │
 └───────────────┬──────────────────────────────────────────────────────┘
                 │  common Engine interface: step / counts / frame / seed
   ┌─────────────┼──────────────┬───────────────┬──────────────┬────────┐
 Sequential   Threads        Numba prange   Processes +     Message    GPU
 (baseline)   (GIL study)    (native thr.)  shared memory   passing    (CuPy)
                                                            ↳ MPI (cluster)
                 └──────── shared deterministic SEIRD kernel ─────────┘
```

- **`epidemic/model.py`** holds the model parameters, city layout, counter-based RNG,
  the cache-tiled step kernel (written against an array module, so it runs on NumPy
  or CuPy), row-strip decomposition, and checksums.
- **`epidemic/engines/`** has one file per engine. All engines implement `step`,
  `counts`, `frame`, `grid`, `seed_infection` and `update_params`.
- **`server/app.py`** gives each WebSocket session its own engine. Engine calls run on
  a single-thread executor so they never block the event loop. Benchmarks run in a
  background thread.
- **`web/`** is a static frontend served by the same server.

### The model

Each cell is `EMPTY` or holds one person in state S, E, I, R or D. One step is one day:

| Transition | Probability per day |
|---|---|
| S → E (infection) | `1 − (1−β')^k · (1 − τ'·f)`. Here *k* = infectious neighbours, *f* = global infectious fraction, β' = β(1−lockdown), τ' = τ(1−lockdown) |
| S → R (vaccination) | *v* (daily vaccination rate) |
| E → I | 1 / incubation period |
| I → D | (1 / infectious period) × fatality rate |
| I → R | (1 / infectious period) × (1 − fatality rate) |

## The six execution engines

| Key | Engine | PDC concept | File |
|---|---|---|---|
| `sequential` | Sequential (1 core) | Baseline: vectorised NumPy with cache blocking; the reference for speedup and correctness | [`sequential.py`](epidemic/engines/sequential.py) |
| `threads` | Multithreading (thread pool) | Shared memory, threads, the GIL: row strips updated by a `ThreadPoolExecutor` | [`threaded.py`](epidemic/engines/threaded.py) |
| `numba` | Numba JIT (native threads) | Compiled parallel loop, OpenMP-style: rows split across native threads with `prange`, no GIL | [`numba_engine.py`](epidemic/engines/numba_engine.py) |
| `processes` | Multiprocessing + shared memory | Worker processes own row strips of a grid in OS shared memory; double buffering and a barrier each day | [`shared_memory.py`](epidemic/engines/shared_memory.py) |
| `message_passing` | Distributed memory | MPI-style: each process holds only its strip; boundary (halo) rows are exchanged every day and counts are reduced through the root | [`message_passing.py`](epidemic/engines/message_passing.py) |
| `gpu` | GPU (CUDA via CuPy) | SIMT data parallelism: the whole grid lives in GPU memory and each array operation is a CUDA kernel | [`gpu_cupy.py`](epidemic/engines/gpu_cupy.py) |

**MPI (CLI):** [`epidemic/mpi_run.py`](epidemic/mpi_run.py) expresses the message-passing
algorithm with real MPI collectives: `Sendrecv` for halo exchange, `Allreduce` for global
counts, and `Gatherv` to collect the final grid on rank 0.

### PDC techniques demonstrated

| Technique | Where |
|---|---|
| Domain decomposition (balanced row strips) | All parallel engines |
| Halo / ghost-cell exchange (even/odd ordering avoids deadlock) | Message passing, MPI |
| Collective reduction of state counts | All engines |
| Barrier synchronisation (bulk-synchronous supersteps) | Shared-memory processes, MPI |
| Double buffering (read day *t*, write day *t+1*) | All engines |
| Cache blocking (L2-sized tiles) | CPU kernel |
| Counter-based RNG for reproducible parallel randomness | Model |
| Distributed initialisation (each worker builds its own strip) | Processes, message passing, MPI |

### Why every engine gives the same answer

Each cell's random number for a given day is a hash of `(seed, day, cell index)`
(a splitmix64 hash used as a counter-based generator), not a draw from a shared
random stream. So the result does not depend on which worker updates a cell, or
in what order. Every engine, with any number of workers, must produce a
bit-identical grid, and the benchmark checks this with a checksum.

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
