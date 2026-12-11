# EpiGrid: Parallel and Distributed Epidemic Simulator

[![CI](https://github.com/Quantumcluse/epigrid-parallel-epidemic-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/Quantumcluse/epigrid-parallel-epidemic-simulator/actions/workflows/ci.yml)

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
![License: MIT](https://img.shields.io/badge/license-MIT-green)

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

## Requirements

**Software**

- Python 3.11 or newer
- Core dependencies (see [`requirements.txt`](requirements.txt)): `numpy`, `numba`, `fastapi`,
  `uvicorn[standard]`, `matplotlib`
- Optional: `cupy-cuda12x` for the GPU engine (match your CUDA version), and `mpi4py` with
  MS-MPI (Windows) or OpenMPI (Linux) for the cluster script

**Hardware**

- Any multi-core x86-64 CPU. The parallel engines need at least 2 cores to show speedup.
  The recorded benchmarks used a 6-core AMD Ryzen 5 4500U laptop.
- Memory is modest: the grid stores one byte per cell and is double-buffered.
- The GPU engine needs an NVIDIA GPU with CUDA. Without one it is listed as unavailable,
  and the other engines still work.

## Installation

```bash
git clone https://github.com/Quantumcluse/epigrid-parallel-epidemic-simulator.git
cd epigrid-parallel-epidemic-simulator
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

The commands below use `python` to mean the virtual-environment interpreter
(`.\.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere).

> **Windows tip:** keep the project in a short path such as `C:\epigrid`. Numba's DLLs
> fail to load ("filename or extension is too long") when the venv sits more than about 100
> characters deep. On Windows, multiprocessing starts each worker by *spawning* a fresh
> Python, so the first initialisation of a process-based engine takes 1–2 s.

## Running the application

```bash
python run_server.py                          # http://127.0.0.1:8000
python run_server.py --host 0.0.0.0 --port 8080
```

Open the printed address in a browser.

### Dashboard

| Tab | What you can do |
|---|---|
| **Simulation** | Pick an engine and a worker count (1–12), a grid size (500² to 4000²), a seed, and the number of cities and outbreaks. Initialise, then Play or step +1 / +10 days. Click the map to start an outbreak. Change transmission, disease and intervention settings (lockdown, vaccination) while it runs. Turn on *Worker partition* to see which worker owns which rows. Live SEIRD curves and per-day timing are shown alongside. |
| **Benchmark** | Run strong- or weak-scaling experiments across engines and worker counts. Shows speedup, efficiency, the Karp–Flatt serial fraction and a correctness check. Results are saved as CSV and PNG files in `results/`. |
| **How it works** | Explains the model, the domain decomposition and halo exchange, and which PDC concept each engine demonstrates. |

### API

The server exposes a small REST API (`/api/engines`, `/api/benchmark`) and a WebSocket
(`/ws/sim`) that streams binary frames and JSON statistics. See **[docs/API.md](docs/API.md)**
for the message protocol. FastAPI's interactive docs are at `/docs`.

## Running simulations

**From the dashboard:** open the Simulation tab, choose an engine, then **Initialise
simulation** and **▶ Play**.

**From Python:** every engine has the same interface.

```python
from epidemic.engines import create_engine
from epidemic.model import Params

if __name__ == "__main__":          # required for the process-based engines on Windows
    P = Params(width=1000, height=1000, seed=42, lockdown=0.2)
    eng = create_engine("numba", P, workers=4)
    try:
        eng.step(100)                            # simulate 100 days
        print(eng.counts())                      # [S, E, I, R, D, EMPTY]
        eng.update_params(vaccination=0.01)      # live intervention
        eng.step(50)
        print(eng.checksum())                    # same for every engine and worker count
    finally:
        eng.close()
```

Engine keys: `sequential`, `threads`, `numba`, `processes`, `message_passing`, `gpu`.

**On an MPI cluster:**

```bash
pip install mpi4py          # plus MS-MPI (Windows) or OpenMPI (Linux)
mpiexec -n 4 python -m epidemic.mpi_run --size 4000 --steps 100 --seed 42
```

Rank 0 prints the run time, the final state counts and the grid checksum.

## Benchmarks

```bash
# strong scaling: fixed 2000x2000 grid
python -m epidemic.benchmark --size 2000 --steps 20 --workers 1 2 3 4 6

# weak scaling: 600x600 cells per worker
python -m epidemic.benchmark --scaling weak --size 600 --steps 20 --workers 1 2 4 6

# a subset of engines
python -m epidemic.benchmark --engines sequential numba processes --workers 1 2 4
```

Each run prints a table and writes `results/benchmark_<scaling>_<timestamp>.csv` and `.png`.
Timings use 2 warm-up days and exclude process start-up and JIT compilation.

### Recorded results (2000 × 2000 grid, 20 days, 6-core Ryzen 5 4500U)

![Strong-scaling speedup and efficiency](results/benchmark_strong_20261209-213828.png)

| Engine | Best p | ms / day | Speedup vs sequential | Efficiency at that p |
|---|---:|---:|---:|---:|
| Sequential (baseline) | 1 | 87.35 | 1.00× | – |
| Multithreading | 2 | 94.85 | 0.92× | 51% |
| **Numba JIT** | **4** | **7.26** | **12.04×** | 74% |
| Multiprocessing + shared memory | 4 | 38.16 | 2.29× | 80% |
| Message passing | 6 | 28.22 | 3.10× | 67% |

All 37 recorded runs (strong and weak scaling) produced a grid bit-identical to the
sequential engine. The GIL keeps Python threads at about 1×. The same decomposition compiled
with Numba is the fastest engine, and message passing holds 90% weak-scaling efficiency up to
4 workers. For the full tables, methodology and analysis, see
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Testing

The correctness test runs every available engine with 1, 2, 3 and 5 workers on a
non-square 240 × 253 grid for 40 days. It includes a mid-run outbreak click and a live
parameter change, and asserts that each final grid's checksum equals the sequential engine's.

```bash
python -m tests.test_correctness
# or, with pytest installed (pip install pytest):
python -m pytest tests -s
```

## Project layout

```
epidemic/
  model.py              SEIRD model, counter-based RNG, kernel, decomposition helpers
  engines/              the six engines (one file each) + common Engine interface
  benchmark.py          speedup / efficiency / Karp-Flatt / correctness, CSV + PNG output
  mpi_run.py            mpi4py version for clusters
server/app.py           FastAPI: REST + WebSocket streaming of frames and stats
web/                    frontend (HTML/CSS/vanilla JS, no build step)
tests/                  bit-exact correctness test across all engines
results/                recorded benchmark outputs (CSV + PNG)
docs/                   proposal, API reference, benchmark report
run_server.py           starts the web application
```

## Known limitations

- **Simplified epidemiology:** the model is not calibrated against real outbreak data and has
  no age structure or multiple strains.
- **Optional hardware:** the GPU engine needs an NVIDIA GPU and CuPy. The MPI script needs
  mpi4py and an MPI runtime. Neither was part of the recorded benchmark runs.
- **Benchmark noise:** the recorded results are single runs on a laptop (about ±15% variation
  from turbo boost and background load), not medians of repeated trials.
- **Scaling ceiling on small machines:** speedup flattens after about 4 workers on the 6-core
  test laptop, because of memory bandwidth and synchronisation costs.
- **Windows specifics:** process-based engines pay 1–2 s of spawn start-up, and Numba needs a
  short installation path (see the tip above).
- **Single-user server:** the server has no authentication and keeps one global benchmark state.
  It binds to `127.0.0.1` by default and is intended for local use.

## Future scope

- Calibrate the model against real outbreak data. Add age-structured contact matrices and multi-strain dynamics.
- Run `mpi_run.py` across several machines on a lab cluster and benchmark the GPU engine.
- Report the median of several runs per configuration, and add a problem-size sweep
  (500² to 4000²) and a cache-tiled vs untiled ablation to the benchmark suite.

## License

Released under the [MIT License](LICENSE).
