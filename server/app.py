"""
FastAPI backend.

    GET  /                    -> web frontend
    GET  /api/engines         -> available engines, CPU count, default parameters
    WS   /ws/sim              -> interactive simulation (JSON control + binary frames)
    POST /api/benchmark       -> start a benchmark run in the background
    GET  /api/benchmark       -> progress + results
    POST /api/benchmark/cancel

Each WebSocket owns one engine.  All calls into that engine go through a
single-thread executor, so they are serialised and never block the event loop.
"""
from __future__ import annotations

import asyncio
import math
import os
import struct
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from epidemic.benchmark import run_benchmark, save_results
from epidemic.engines import engine_catalog, create_engine
from epidemic.model import Params, STATE_NAMES, TUNABLES, city_layout

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_SIDE = 640          # frames are downsampled to at most this many pixels per side

app = FastAPI(title="EpiGrid")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.middleware("http")
async def no_cache(request, call_next):
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-cache"      # always serve the latest frontend
    return resp


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/engines")
def engines():
    return {"engines": engine_catalog(), "cpu_count": os.cpu_count(),
            "defaults": Params().to_dict(), "states": STATE_NAMES, "tunables": TUNABLES}


# ------------------------------------------------------------ simulation socket
class SimSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.engine = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.playing = False
        self.spf = 1                 # simulated days per rendered frame
        self.task = None
        self.stride = 1
        self.max_days = 730

    async def call(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)

    async def send_json(self, obj):
        await self.ws.send_json(obj)

    async def send_frame(self, ms_per_step=None):
        e = self.engine
        frame, counts = await self.call(lambda: (e.frame(self.stride), e.counts()))
        h, w = frame.shape
        await self.ws.send_bytes(struct.pack("<II", h, w) + frame.tobytes())
        cells = e.P.width * e.P.height
        await self.send_json({
            "type": "stats", "step": e.step_index, "counts": [int(x) for x in counts],
            "ms_per_step": ms_per_step,
            "mcells_per_s": (cells / (ms_per_step / 1000) / 1e6) if ms_per_step else None,
        })
        return counts

    async def init(self, msg):
        await self.stop()
        if self.engine:
            old, self.engine = self.engine, None
            await self.call(old.close)
        P = Params.from_dict(msg.get("params", {}))
        await self.send_json({"type": "status", "msg": f"Starting {msg['engine']} engine…"})
        t0 = time.perf_counter()
        self.engine = await self.call(create_engine, msg["engine"], P, int(msg.get("workers", 1)))
        self.stride = max(1, math.ceil(max(P.width, P.height) / MAX_SIDE))
        info = self.engine.info()
        info.update(type="ready", width=P.width, height=P.height, stride=self.stride,
                    setup_s=round(time.perf_counter() - t0, 2),
                    cities=[[cy, cx, r] for cy, cx, r, _ in city_layout(P)])
        await self.send_json(info)
        await self.send_frame()

    async def play_loop(self):
        try:
            while self.playing and self.engine:
                t0 = time.perf_counter()
                await self.call(self.engine.step, self.spf)
                dt = (time.perf_counter() - t0) * 1000 / self.spf
                counts = await self.send_frame(dt)
                if counts[1] + counts[2] == 0 or self.engine.step_index >= self.max_days:
                    self.playing = False
                    await self.send_json({"type": "ended", "step": self.engine.step_index})
                    break
                spare = 0.08 - (time.perf_counter() - t0)       # cap at ~12 fps (watchable)
                await asyncio.sleep(max(spare, 0))
        except (WebSocketDisconnect, RuntimeError):
            self.playing = False
        except Exception as ex:
            self.playing = False
            await self.send_json({"type": "error", "msg": str(ex)})

    async def stop(self):
        self.playing = False
        if self.task:
            await self.task
            self.task = None

    async def handle(self, msg):
        t = msg.get("type")
        if t == "init":
            await self.init(msg)
            return
        if not self.engine:
            await self.send_json({"type": "error", "msg": "Initialise a simulation first."})
            return
        if t == "play":
            if not self.playing:
                self.playing = True
                self.task = asyncio.create_task(self.play_loop())
        elif t == "pause":
            await self.stop()
            await self.send_json({"type": "paused"})
        elif t == "step":
            await self.stop()
            n = int(msg.get("n", 1))
            t0 = time.perf_counter()
            await self.call(self.engine.step, n)
            await self.send_frame((time.perf_counter() - t0) * 1000 / n)
        elif t == "tune":
            tun = {k: v for k, v in msg.get("params", {}).items() if k in TUNABLES}
            await self.call(lambda: self.engine.update_params(**tun))
        elif t == "speed":
            self.spf = max(1, min(int(msg.get("spf", 1)), 50))
        elif t == "seed":
            await self.call(self.engine.seed_infection, int(msg["row"]), int(msg["col"]),
                            int(msg.get("radius", 5)))
            if not self.playing:
                await self.send_frame()

    async def close(self):
        await self.stop()
        if self.engine:
            await self.call(self.engine.close)
        self.pool.shutdown(wait=False)


@app.websocket("/ws/sim")
async def sim_socket(ws: WebSocket):
    await ws.accept()
    sess = SimSession(ws)
    try:
        while True:
            msg = await ws.receive_json()
            try:
                await sess.handle(msg)
            except WebSocketDisconnect:
                raise
            except Exception as ex:
                traceback.print_exc()
                await sess.send_json({"type": "error", "msg": f"{type(ex).__name__}: {ex}"})
    except WebSocketDisconnect:
        pass
    finally:
        await sess.close()


# ------------------------------------------------------------------ benchmark
BENCH = {"running": False, "progress": 0, "total": 0, "message": "", "results": [],
         "error": None, "config": None, "cancel": False, "csv": None}
_bench_lock = threading.Lock()


def _bench_thread(cfg):
    def progress(i, n, m):
        BENCH.update(progress=i, total=n, message=m)

    try:
        res = run_benchmark(cfg["size"], cfg["steps"], cfg["engines"], cfg["workers"],
                            scaling=cfg["scaling"], progress=progress,
                            cancel=lambda: BENCH["cancel"])
        BENCH["results"] = res
        if res:
            BENCH["csv"] = save_results(res, tag="_" + cfg["scaling"])
    except Exception as ex:
        traceback.print_exc()
        BENCH["error"] = f"{type(ex).__name__}: {ex}"
    finally:
        BENCH["running"] = False


@app.post("/api/benchmark")
async def start_benchmark(req: Request):
    body = await req.json()
    with _bench_lock:
        if BENCH["running"]:
            return JSONResponse({"error": "A benchmark is already running."}, status_code=409)
        cfg = {
            "size": max(100, min(int(body.get("size", 1500)), 6000)),
            "steps": max(1, min(int(body.get("steps", 20)), 500)),
            "engines": body.get("engines") or None,
            "workers": sorted({max(1, int(w)) for w in body.get("workers", [1, 2, 4])}),
            "scaling": body.get("scaling", "strong"),
        }
        BENCH.update(running=True, progress=0, total=0, message="Starting…", results=[],
                     error=None, config=cfg, cancel=False, csv=None)
    threading.Thread(target=_bench_thread, args=(cfg,), daemon=True).start()
    return {"ok": True, "config": cfg}


@app.get("/api/benchmark")
def benchmark_status():
    return {k: v for k, v in BENCH.items() if k != "cancel"}


@app.post("/api/benchmark/cancel")
def cancel_benchmark():
    BENCH["cancel"] = True
    return {"ok": True}
