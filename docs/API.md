# EpiGrid server API

The backend is a single FastAPI application (`server/app.py`) started by
`run_server.py`. By default it listens on `http://127.0.0.1:8000`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves the web frontend (`web/index.html`) |
| `GET` | `/static/*` | Frontend assets (`web/`) |
| `GET` | `/api/engines` | Engine catalogue, CPU count, default parameters |
| `WS` | `/ws/sim` | Interactive simulation session |
| `POST` | `/api/benchmark` | Start a benchmark run in a background thread |
| `GET` | `/api/benchmark` | Benchmark progress and results |
| `POST` | `/api/benchmark/cancel` | Ask the running benchmark to stop after the current run |

FastAPI also generates interactive documentation for the REST endpoints at
`/docs`.

## `GET /api/engines`

```json
{
  "engines": [
    {"key": "numba", "label": "Numba JIT (native threads)",
     "concept": "Shared memory · compiled parallel loop (OpenMP-style)",
     "description": "...", "parallel": true, "available": true, "reason": ""}
  ],
  "cpu_count": 6,
  "defaults": {"width": 1000, "height": 1000, "seed": 42, "beta": 0.12, "...": "..."},
  "states": ["S", "E", "I", "R", "D", "EMPTY"],
  "tunables": ["beta", "incubation_days", "infectious_days", "mortality",
               "travel", "lockdown", "vaccination"]
}
```

`available` is `false` (with a `reason`) for engines whose optional
dependencies are missing, for example the GPU engine without CuPy or a CUDA device.

## `WS /ws/sim`

Each WebSocket connection owns one engine instance. All calls into the engine
run on a single-thread executor, so they are serialised and never block the
event loop. The engine is closed when the socket disconnects.

### Client → server (JSON text messages)

| `type` | Fields | Effect |
|---|---|---|
| `init` | `engine`, `workers`, `params` (any `Params` field) | Create a new engine (closing the previous one) and send the first frame |
| `play` | none | Run continuously, capped at about 12 frames per second |
| `pause` | none | Stop playing |
| `step` | `n` (default 1) | Advance `n` days and send one frame |
| `speed` | `spf` (1–50) | Simulated days per rendered frame while playing |
| `tune` | `params` (tunables only) | Change parameters live, for example `{"lockdown": 0.5}` |
| `seed` | `row`, `col`, `radius` (default 5) | Start an outbreak around a grid cell |

Any message other than `init` before an engine exists returns an `error` message.

### Server → client

**Binary frame.** The header is 8 bytes, `<II` (little-endian `uint32` height,
then width), followed by `height × width` `uint8` cell states (0=S, 1=E,
2=I, 3=R, 4=D, 5=EMPTY). Large grids are downsampled so neither side exceeds
640 pixels (`stride` in the `ready` message).

**JSON messages:**

| `type` | Fields |
|---|---|
| `status` | `msg` (for example, "Starting numba engine…") |
| `ready` | `key`, `label`, `workers`, `partition` (row ranges per worker), `width`, `height`, `stride`, `setup_s`, `cities` |
| `stats` | `step`, `counts` (S, E, I, R, D, EMPTY), `ms_per_step`, `mcells_per_s` |
| `paused` | none |
| `ended` | `step`: the epidemic died out (no E or I left) or reached 730 days |
| `error` | `msg` |

## Benchmark endpoints

`POST /api/benchmark` with a JSON body:

```json
{"size": 1500, "steps": 20, "engines": ["sequential", "numba"],
 "workers": [1, 2, 4], "scaling": "strong"}
```

| Field | Default | Notes |
|---|---|---|
| `size` | 1500 | Grid side, clamped to 100–6000 |
| `steps` | 20 | Timed days, clamped to 1–500 |
| `engines` | all available | Engine keys |
| `workers` | `[1, 2, 4]` | Worker counts |
| `scaling` | `"strong"` | `"strong"` or `"weak"` |

Only one benchmark runs at a time; a second request returns HTTP 409.
`GET /api/benchmark` returns `running`, `progress`, `total`, `message`,
`results`, `error`, `config` and `csv` (the path of the saved CSV once finished).
The results are also written to `results/` as CSV and PNG.
