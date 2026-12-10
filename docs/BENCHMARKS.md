# Benchmarks

These are the recorded results in [`results/`](../results). They were produced by
`epidemic/benchmark.py`, and every value below comes from those CSV files.

## Methodology

| Item | Setting |
|---|---|
| Testbed | AMD Ryzen 5 4500U laptop (6 cores / 6 threads, 8 MB L3, dual-channel RAM), Windows 11, Python 3.11, NumPy 2.4, Numba 0.68 |
| Workload | 20 timed simulated days after 2 warm-up days, seed 42 |
| Excluded from timings | Process start-up, shared-memory/pipe setup and JIT compilation (reported separately as `setup_s` in the CSV) |
| Strong scaling | Fixed 2000 × 2000 grid (4 M cells), p = 1, 2, 3, 4, 6 |
| Weak scaling | 600 columns × (600 · p) rows, so each worker always owns 600 × 600 cells |
| Correctness | SHA-1 checksum of the final grid compared with the sequential engine on the same grid |
| Runs | One run per configuration (not a median of several runs) |

### Metrics

- **ms / day:** wall-clock time per simulated day.
- **M cells / s:** grid cells updated per second (millions).
- **Speedup vs sequential:** `T_sequential / T_p` (on the same grid).
- **Speedup vs p=1:** `T_1 / T_p` for the same engine. Efficiency and the Karp–Flatt metric use this value.
- **Efficiency:** `S_p / p` (strong scaling), or `T(1 worker, 1 unit) / T(p workers, p units)` (weak scaling).
- **Karp–Flatt serial fraction:** `e = (1/S_p − 1/p) / (1 − 1/p)`.

## Strong scaling: 2000 × 2000 grid

![Strong-scaling speedup and efficiency](../results/benchmark_strong_20261209-213828.png)

| Engine | p | ms / day | M cells / s | Speedup vs sequential | Speedup vs p=1 | Efficiency | Karp–Flatt e |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sequential` | 1 | 87.35 | 45.79 | 1.00× | 1.00× | 100% | – |
| `threads` | 1 | 97.10 | 41.20 | 0.90× | 1.00× | 100% | – |
| `threads` | 2 | 94.85 | 42.17 | 0.92× | 1.02× | 51% | 0.954 |
| `threads` | 3 | 99.34 | 40.27 | 0.88× | 0.98× | 33% | 1.035 |
| `threads` | 4 | 95.65 | 41.82 | 0.91× | 1.01× | 25% | 0.980 |
| `threads` | 6 | 102.11 | 39.17 | 0.85× | 0.95× | 16% | 1.062 |
| `numba` | 1 | 21.34 | 187.45 | 4.09× | 1.00× | 100% | – |
| `numba` | 2 | 12.29 | 325.36 | 7.11× | 1.74× | 87% | 0.152 |
| `numba` | 3 | 8.29 | 482.38 | 10.53× | 2.57× | 86% | 0.083 |
| `numba` | **4** | **7.26** | **551.13** | **12.04×** | 2.94× | 74% | 0.120 |
| `numba` | 6 | 8.40 | 476.23 | 10.40× | 2.54× | 42% | 0.272 |
| `processes` | 1 | 122.24 | 32.72 | 0.71× | 1.00× | 100% | – |
| `processes` | 2 | 59.99 | 66.67 | 1.46× | 2.04× | 102% | −0.018 |
| `processes` | 3 | 42.85 | 93.34 | 2.04× | 2.85× | 95% | 0.026 |
| `processes` | 4 | 38.16 | 104.83 | 2.29× | 3.20× | 80% | 0.083 |
| `processes` | 6 | 44.27 | 90.36 | 1.97× | 2.76× | 46% | 0.234 |
| `message_passing` | 1 | 113.83 | 35.14 | 0.77× | 1.00× | 100% | – |
| `message_passing` | 2 | 59.86 | 66.82 | 1.46× | 1.90× | 95% | 0.052 |
| `message_passing` | 3 | 40.13 | 99.68 | 2.18× | 2.84× | 95% | 0.029 |
| `message_passing` | 4 | 44.34 | 90.22 | 1.97× | 2.57× | 64% | 0.186 |
| `message_passing` | 6 | 28.22 | 141.73 | 3.10× | 4.03× | 67% | 0.098 |

## Weak scaling: 600 × 600 cells per worker

![Weak-scaling speedup and efficiency](../results/benchmark_weak_20261209-213849.png)

Grid is given as rows × columns.

| Engine | p | Grid | ms / day | M cells / s | Speedup vs sequential (same grid) | Weak-scaling efficiency |
|---|---:|---|---:|---:|---:|---:|
| `sequential` | 1 | 600×600 | 8.99 | 40.06 | 1.00× | – |
| `sequential` | 1 | 1200×600 | 17.11 | 42.07 | 1.00× | – |
| `sequential` | 1 | 2400×600 | 36.21 | 39.77 | 1.00× | – |
| `sequential` | 1 | 3600×600 | 51.76 | 41.73 | 1.00× | – |
| `numba` | 1 | 600×600 | 1.64 | 219.46 | 5.48× | 100% |
| `numba` | 2 | 1200×600 | 1.99 | 361.11 | 8.58× | 82% |
| `numba` | 4 | 2400×600 | 2.37 | 606.83 | 15.26× | 69% |
| `numba` | 6 | 3600×600 | 4.09 | 528.15 | 12.66× | 40% |
| `processes` | 1 | 600×600 | 8.63 | 41.73 | 1.04× | 100% |
| `processes` | 2 | 1200×600 | 10.53 | 68.40 | 1.63× | 82% |
| `processes` | 4 | 2400×600 | 14.39 | 100.09 | 2.52× | 60% |
| `processes` | 6 | 3600×600 | 17.36 | 124.43 | 2.98× | 50% |
| `message_passing` | 1 | 600×600 | 11.30 | 31.85 | 0.80× | 100% |
| `message_passing` | 2 | 1200×600 | 12.81 | 56.20 | 1.34× | 88% |
| `message_passing` | 4 | 2400×600 | 12.49 | 115.30 | 2.90× | 90% |
| `message_passing` | 6 | 3600×600 | 17.12 | 126.18 | 3.02× | 66% |

## Correctness

Every row in both CSV files has `correct = True`: each engine and worker count
produced a final grid with the same checksum as the sequential engine on the
same grid (`57f230760d99` for the 2000 × 2000 strong-scaling grid).

## Findings

1. **Numba is the fastest engine.** At p = 4 it runs a simulated day in 7.26 ms, 12.0× faster than the
   sequential NumPy baseline. Even with a single thread it is 4.1× faster than the baseline.
2. **The GIL limits Python threads.** The thread-pool engine stays between 0.85× and 0.92× of
   sequential for every thread count. The same shared-memory decomposition, compiled with Numba
   (no GIL), scales.
3. **Processes and message passing give real parallel speedup.** Shared-memory processes reach
   2.29× at p = 4. Message passing reaches 3.10× at p = 6 and keeps 90% weak-scaling efficiency
   up to p = 4, because it copies only two boundary rows per worker per day.
4. **Scaling flattens after about 4 workers** on this 6-core laptop. The rising Karp–Flatt fraction
   (processes: 0.026 at p = 3 → 0.234 at p = 6) points to memory bandwidth, synchronisation and thermal
   limits rather than serial code.
5. **Cache blocking matters before parallelism does.** The project proposal reports that processing
   the grid in L2-sized tiles made the sequential kernel about 3× faster (227 → 78 ms/day at 1500²).
   That measurement is not part of the saved CSV files.
6. **Start-up cost is significant on Windows.** Process-based engines spawn fresh interpreters, so their
   `setup_s` is about 1.6–2.3 s on the 2000 × 2000 grid, compared with about 0.7–1.3 s for threads and Numba.

## Caveats

- Laptop timings are noisy (about ±15% from turbo boost and background load), and each configuration
  was run once. Small non-monotonic effects should not be over-interpreted, for example `message_passing`
  being slower at p = 4 than at p = 3.
- The GPU engine and the MPI script were not part of these runs.

## Reproducing

```bash
python -m epidemic.benchmark --size 2000 --steps 20 --workers 1 2 3 4 6
python -m epidemic.benchmark --scaling weak --size 600 --steps 20 --workers 1 2 4 6
```

You can also use the **Benchmark** tab in the web dashboard. Each run writes a new
timestamped CSV and PNG to `results/`.
