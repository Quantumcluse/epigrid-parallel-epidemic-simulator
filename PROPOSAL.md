# Semester Project Proposal

## EpiGrid: Accelerating City-Scale Epidemic Simulation with Parallel and Distributed Computing

**Course:** Parallel and Distributed Computing
**Team:** _[Name – Roll No.]_, _[Name – Roll No.]_, _[Name – Roll No.]_
**Supervisor:** _[Instructor name]_
**Date:** December 2026

---

### 1. Abstract

Outbreaks such as dengue, influenza and COVID-19 spread through *space*: from
person to neighbouring person, street to street, and city to city along travel
routes. Agent-based spatial models capture this far better than classical
equation-based models, but they are expensive. A metropolitan area of 16
million people, simulated day by day over a year and repeated for many
intervention scenarios, takes far too long to run serially.

This project builds **EpiGrid**, a spatial SEIRD (Susceptible–Exposed–Infectious–
Recovered–Dead) simulator in which every grid cell is a person. The same model
runs on six execution engines: sequential, multithreaded, JIT-compiled parallel
loops, multiprocessing with shared memory, distributed-memory message passing
(with an MPI version for clusters), and GPU. A web dashboard lets users watch
the epidemic spread, apply interventions such as lockdown and vaccination while
it runs, and benchmark every engine side by side. We evaluate speedup,
efficiency, scalability (strong and weak scaling) and correctness. Because the
random numbers come from a counter-based generator, every parallel engine must
reproduce the sequential result **bit for bit**.

### 2. Problem statement

Public-health planners need fast answers to "what-if" questions. For example:
*If we close schools for two weeks, how many hospital beds do we save? Where
will the next hotspot appear?* Agent-based simulation answers these questions,
but its cost grows with:

- **Population size:** one update per person per day, so 16 M people means 16 M cell updates per day.
- **Time horizon:** 365+ simulated days.
- **Scenarios:** dozens of intervention and parameter combinations, each repeated with several random seeds.

On a single core, even the optimised baseline in this project takes ~0.09 s per
simulated day for a 2000 × 2000 city (4 M people), and an unoptimised version ~0.4 s.
A 4000 × 4000 city over one year then takes minutes per scenario, multiplied
by every scenario and seed. That is too slow for interactive "what-if"
exploration and impractical for large parameter sweeps.

The workload is **data-parallel with local dependencies**. Each cell depends
only on its 8 neighbours, plus one global quantity, the infected fraction.
This makes it a textbook fit for domain decomposition, halo exchange and
collective reduction.

### 3. Objectives

1. Implement a realistic spatial SEIRD model with population density (cities and rural areas), incubation, recovery, mortality, long-range travel, lockdown and vaccination.
2. Parallelise it with **five distinct PDC techniques** and compare them on the same problem:
   multithreading, compiled shared-memory parallel loops, multiprocessing with shared memory, distributed-memory message passing (plus MPI), and GPU computing.
3. Show **measurable speedup** and analyse scalability with standard metrics: speedup, efficiency, Karp–Flatt serial fraction, strong and weak scaling.
4. Guarantee **correctness**: every engine and worker count must produce output bit-identical to the sequential version.
5. Provide an **interactive web frontend** for running scenarios, changing interventions live, visualising the decomposition and benchmarking.

### 4. Scope

**In scope:** a 2-D grid model of up to ~16 M cells; six engines; a FastAPI backend
with WebSocket streaming; a browser dashboard; a benchmark suite; a correctness
test suite; an MPI version runnable on a lab cluster.

**Out of scope:** calibration against real outbreak data, multi-strain models,
and age-structured contact matrices. These are possible future work.

### 5. Background

Large agent-based epidemic simulators already run on HPC systems. Examples
include EpiSimdemics (Charm++), FRED, Covasim, and the Imperial College CovidSim
model, whose results informed national COVID-19 policy. These systems rely on the
same building blocks this project studies: spatial domain decomposition, ghost
cells (halo exchange) between neighbouring partitions, global reductions for
population-level quantities, and bulk-synchronous time stepping. EpiGrid is a
compact, teachable version of that architecture.

### 6. Proposed system

#### 6.1 Model

Each cell is `EMPTY` or one person in state S, E, I, R or D. Each day:

| Transition | Probability per day |
|---|---|
| S → E (infection) | `1 − (1−β')^k · (1 − τ'·f)`. Here *k* = number of infectious neighbours, *f* = global infectious fraction, β' = β(1−lockdown), τ' = τ(1−lockdown) |
| S → R (vaccination) | *v* (daily vaccination rate) |
| E → I | 1 / incubation period |
| I → D | (1 / infectious period) × fatality rate |
| I → R | (1 / infectious period) × (1 − fatality rate) |

The population is placed by a density map of several Gaussian "cities" over a
rural background.

#### 6.2 Architecture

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

#### 6.3 PDC techniques applied

| Technique | Where | What it demonstrates |
|---|---|---|
| **Domain decomposition** | All parallel engines | The grid is split into balanced row strips, one per worker |
| **Halo / ghost-cell exchange** | Message-passing and MPI engines | Each worker exchanges its boundary rows with its neighbours every day. Even/odd ordering avoids deadlock |
| **Collective reduction** | All engines | Per-worker state counts are combined (all-reduce) to get the global infected fraction |
| **Barrier synchronisation (BSP)** | Shared-memory processes, MPI | Each day is a superstep that ends at a barrier |
| **Double buffering** | All engines | Read the day-*t* buffer, write the day-*t+1* buffer, so there are no read/write races |
| **Multithreading and the GIL** | Thread engine | Python threads give little speedup unless the GIL is released |
| **Compiled parallel loops** | Numba engine | `prange` is the Python equivalent of OpenMP `parallel for` |
| **Shared-memory multiprocessing** | Process engine | True parallelism with zero-copy shared buffers |
| **Distributed memory** | Message-passing and MPI | No shared state; all cooperation is through messages |
| **GPU / SIMT data parallelism** | CuPy engine | Millions of cells per kernel launch |
| **Cache blocking (tiling)** | CPU kernel | Turns a memory-bandwidth-bound kernel into one that scales across cores |
| **Counter-based RNG** | Model | Reproducible parallel randomness, independent of the decomposition |
| **Distributed initialisation** | Process, message-passing, MPI | Each worker builds its own strip; no master bottleneck |

#### 6.4 Correctness strategy

A random number drawn from a shared generator depends on the order of the
draws, which breaks reproducibility as soon as work is split across workers.
EpiGrid instead *hashes* `(seed, day, global cell index)` with splitmix64.
Any worker can produce the same number for the same cell, so the final grid is
independent of the number of workers and of the execution order. The test suite
runs every engine with 1, 2, 3 and 5 workers, including mid-run outbreak seeding
and live parameter changes, and compares SHA-1 checksums of the final grid
against the sequential run.

### 7. Tools and technologies

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Numerics | NumPy |
| Parallel CPU | `concurrent.futures`, `multiprocessing` (shared memory, pipes, barriers), Numba (`parallel=True`) |
| Distributed | Message passing via pipes; **mpi4py** with MS-MPI or OpenMPI for clusters |
| GPU | CuPy (CUDA) |
| Backend | FastAPI + Uvicorn (REST and WebSockets) |
| Frontend | HTML5 Canvas, SVG, vanilla JavaScript |
| Analysis | Matplotlib, CSV |

### 8. Evaluation plan

**Metrics**

- Wall-clock time per simulated day; throughput in million cell-updates per second
- Speedup S_p = T_1 / T_p, against both the sequential baseline and the same engine with p = 1
- Efficiency E_p = S_p / p
- Karp–Flatt serial fraction e = (1/S_p − 1/p) / (1 − 1/p)
- Correctness: checksum equality with the sequential run

**Experiments**

1. **Strong scaling:** fixed 2000 × 2000 grid, p = 1, 2, 3, 4, 6.
2. **Weak scaling:** 600 × 600 cells per worker, so the grid grows with p.
3. **Problem-size sweep:** 500² to 4000², to find where parallel overhead stops dominating.
4. **Technique comparison:** threads vs processes vs message passing vs JIT vs GPU at equal p.
5. **Optimisation ablation:** cache-tiled vs untiled kernel.
6. **Cluster run (if lab access allows):** `mpi_run.py` across 2–4 machines.

### 9. Preliminary results

A working prototype has been built and benchmarked. **Testbed:** AMD Ryzen 5 4500U laptop
(6 cores / 6 threads, 8 MB L3, dual-channel RAM), Windows 11, Python 3.11, NumPy 2.4, Numba 0.68.
Workload: 2000 × 2000 grid (4 M cells, ~1.7 M people), 20 simulated days after 2 warm-up days.
Process start-up and JIT compilation are excluded from the timings.

**Strong scaling (fixed 2000 × 2000 grid)**

| Engine | p | ms / day | M cells / s | Speedup vs sequential | Speedup vs same engine p=1 | Efficiency |
|---|---|---|---|---|---|---|
| Sequential (NumPy, cache-tiled) | 1 | 87.3 | 46 | 1.00× | – | – |
| Multithreading | 4 | 95.7 | 42 | 0.91× | 1.01× | 25% |
| Numba `prange` | 1 | 21.3 | 187 | 4.09× | 1.00× | 100% |
| Numba `prange` | 3 | 8.3 | 482 | 10.5× | 2.57× | 86% |
| Numba `prange` | **4** | **7.3** | **551** | **12.0×** | 2.94× | 73% |
| Multiprocessing + shared memory | 2 | 60.0 | 67 | 1.46× | 2.04× | 102% |
| Multiprocessing + shared memory | 4 | 38.2 | 105 | 2.29× | 3.20× | 80% |
| Message passing (halo exchange) | 3 | 40.1 | 100 | 2.18× | 2.84× | 95% |
| Message passing (halo exchange) | 6 | 28.2 | 142 | 3.10× | 4.03× | 67% |

**Weak scaling (600 × 600 cells per worker):** going from 1 to 4 workers (4× the work),
time per day rose only from 11.3 to 12.5 ms for message passing (91% weak-scaling efficiency) and from
1.6 to 2.4 ms for Numba (69%).

**Correctness:** every run, across all engines and worker counts, produced a grid bit-identical
to the sequential run (same SHA-1 checksum).

**Early findings that the final report will analyse:**

1. **Cache blocking matters before parallelism does.** Processing the grid in L2-sized tiles made the
   sequential kernel ~3× faster (227 → 78 ms/day at 1500²). Without tiling, 4 processes reached only 1.7×,
   because the untiled kernel saturated memory bandwidth.
2. **The GIL limits Python threads.** The thread-pool engine stays at ~1× for every thread count.
   The same shared-memory idea, compiled with Numba (no GIL), is the fastest engine.
3. **Scaling flattens after 4 workers** on this laptop. The rising Karp–Flatt serial fraction
   (≈0.03 at p=3 → ≈0.23 at p=6 for processes) points to memory bandwidth, synchronisation and
   thermal limits rather than serial code. Experiments on a lab workstation or cluster are planned.
4. **Distributed memory costs little here.** Message passing, which copies only 2 boundary rows per worker
   per day, matches or beats the shared-memory engine. This suggests the design will scale to a cluster with MPI.
5. **Laptop measurements are noisy** (±15%, from turbo boost and background load). The final evaluation will
   report the median of 5 runs.

### 10. Expected outcomes and deliverables

- A working, documented simulator with six engines and an MPI version
- An interactive web dashboard (simulation and benchmark views)
- A benchmark report with scaling charts and an analysis of bottlenecks (GIL, memory bandwidth, synchronisation)
- An automated correctness test suite
- A final report and a live demo

### 11. Timeline (16-week semester)

| Weeks | Milestone |
|---|---|
| 1–2 | Literature review, model design, sequential baseline |
| 3–4 | Counter-based RNG, correctness harness, initial profiling |
| 5–6 | Thread-pool and Numba engines; cache-tiling optimisation |
| 7–8 | Shared-memory multiprocessing engine (barriers, double buffering) |
| 9–10 | Message-passing engine, halo exchange; MPI version |
| 11 | GPU engine (CuPy) |
| 12–13 | FastAPI backend, WebSocket streaming, web frontend |
| 14 | Benchmark suite: strong/weak scaling experiments, cluster run |
| 15 | Analysis, report writing |
| 16 | Final presentation and demo |

### 12. Work division (suggested for a team of 3)

| Member | Responsibility |
|---|---|
| Member 1 | Model, RNG, sequential, thread and Numba engines, correctness tests |
| Member 2 | Multiprocessing, message passing and MPI engines, GPU engine, benchmarking |
| Member 3 | Backend API, web frontend, visualisation, report and presentation |

### 13. Risks and mitigation

| Risk | Mitigation |
|---|---|
| No NVIDIA GPU available | GPU engine is optional; run it on Google Colab or a lab GPU |
| No MPI cluster | The pipe-based message-passing engine shows the same algorithm on one machine; MS-MPI runs multi-process MPI on Windows |
| Memory-bandwidth limits on laptops | Cache-tiled kernel; report bandwidth as a finding |
| Nondeterministic parallel results | Counter-based RNG plus automated checksum tests |
| Windows process start-up cost | Persistent worker pools; start-up time excluded from timings and reported separately |

### 14. References

1. Kermack, W. O., & McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. *Proc. Royal Society A*, 115(772).
2. Ferguson, N. M., et al. (2020). Report 9: Impact of non-pharmaceutical interventions (NPIs) to reduce COVID-19 mortality and healthcare demand. Imperial College London.
3. Barrett, C. L., Bisset, K. R., Eubank, S. G., Feng, X., & Marathe, M. V. (2008). EpiSimdemics: an efficient algorithm for simulating the spread of infectious disease over large realistic social networks. *Proc. ACM/IEEE Supercomputing (SC'08)*.
4. Kerr, C. C., et al. (2021). Covasim: an agent-based model of COVID-19 dynamics and interventions. *PLOS Computational Biology*, 17(7).
5. Karp, A. H., & Flatt, H. P. (1990). Measuring parallel processor performance. *Communications of the ACM*, 33(5).
6. Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011). Parallel random numbers: as easy as 1, 2, 3. *Proc. SC'11*.
7. Gustafson, J. L. (1988). Reevaluating Amdahl's law. *Communications of the ACM*, 31(5).
8. Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: a LLVM-based Python JIT compiler. *Proc. LLVM-HPC*.
