# Contributing

Thanks for your interest in EpiGrid. This guide covers the few rules that keep the
project's main guarantee intact: **every engine produces the same grid as the
sequential engine, bit for bit.**

## Development setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest   # Windows: .\.venv\Scripts\python
```

Optional: `cupy-cuda12x` (GPU engine) and `mpi4py` (cluster script).

## Before opening a pull request

1. **Run the correctness test.** It must pass for every available engine:

   ```bash
   python -m tests.test_correctness
   ```

2. **If you touched performance-sensitive code, run a benchmark**, and include the
   printed table in the pull request:

   ```bash
   python -m epidemic.benchmark --size 1500 --steps 20 --workers 1 2 4
   ```

   Do not commit new files in `results/` unless they replace the recorded results on purpose.

3. Keep commits focused and use [Conventional Commits](https://www.conventionalcommits.org/)
   prefixes (`feat:`, `fix:`, `docs:`, `perf:`, `test:`, `chore:`).

## Rules for engines and the model

- **Never draw from a shared random stream.** All randomness must come from the
  counter-based generator in `epidemic/model.py` (`step_key` / `uniforms`), keyed on
  `(seed, day, global cell index)`. That is what makes results independent of the
  decomposition.
- **Keep double buffering.** Read day *t* from one buffer and write day *t+1* to the other.
- **A new engine** subclasses `Engine` in `epidemic/engines/base.py`. It implements `step`,
  `counts`, `frame`, `grid`, `seed_infection` and `close`, reports missing optional
  dependencies through `available()`, and is registered in `epidemic/engines/__init__.py`.
  The correctness test then covers it automatically.
- The process-based engines use the `spawn` start method on every platform, so worker
  entry points must stay at module level and their arguments must be picklable.

## Reporting issues

Please include your OS, Python, NumPy and Numba versions, the engine and worker count,
and the grid size. For performance reports, include your CPU model and core count.
