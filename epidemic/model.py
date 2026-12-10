"""
Spatial SEIRD epidemic model on a 2-D population grid.

Every cell of the grid is either EMPTY (no resident) or holds one person in
one of five health states:

    S  susceptible   -> can be infected by infectious neighbours
    E  exposed       -> infected but not yet infectious (incubation)
    I  infectious    -> spreads the disease to its 8 neighbours
    R  recovered     -> immune (also used for vaccinated people)
    D  dead

One simulation step = one day.  Transitions are stochastic, but the random
number for a cell on a given day is produced by a *counter-based* hash of
(seed, day, global cell index).  That means the result does not depend on
which thread / process / machine updates the cell, or in which order: every
parallel engine must produce a bit-identical grid to the sequential one.
This is what makes the correctness test in tests/ possible.

The kernel functions take an array module `xp` (numpy or cupy) so that the
same code runs on the CPU and on an NVIDIA GPU.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict, fields

import numpy as np

# ----------------------------------------------------------------- states
S, E, I, R, D, EMPTY = 0, 1, 2, 3, 4, 5
STATE_NAMES = ["S", "E", "I", "R", "D", "EMPTY"]
N_STATES = 6

# Parameters that can be changed while a simulation is running.
TUNABLES = ("beta", "incubation_days", "infectious_days", "mortality",
            "travel", "lockdown", "vaccination")


@dataclass
class Params:
    width: int = 1000
    height: int = 1000
    seed: int = 42
    # --- population layout
    n_cities: int = 7
    rural_density: float = 0.22
    # --- disease
    beta: float = 0.12            # daily infection prob. per infectious neighbour
    incubation_days: float = 3.0  # mean time in E
    infectious_days: float = 7.0  # mean time in I
    mortality: float = 0.03       # fraction of infections that end in death
    travel: float = 0.25          # strength of long-range (non-neighbour) mixing
    # --- interventions
    lockdown: float = 0.0         # 0..1, scales down every contact
    vaccination: float = 0.0      # daily fraction of susceptibles vaccinated
    initial_outbreaks: int = 3

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        names = {f.name for f in fields(cls)}
        p = cls(**{k: v for k, v in d.items() if k in names})
        p.width, p.height = int(p.width), int(p.height)
        p.seed, p.n_cities = int(p.seed), int(p.n_cities)
        p.initial_outbreaks = int(p.initial_outbreaks)
        return p

    def to_dict(self) -> dict:
        return asdict(self)

    def tunable_vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in TUNABLES], dtype=np.float64)

    def with_tunables(self, vec) -> "Params":
        d = self.to_dict()
        for k, v in zip(TUNABLES, vec):
            d[k] = float(v)
        return Params.from_dict(d)


# ------------------------------------------------- counter-based RNG (splitmix64)
M64 = (1 << 64) - 1
_C0 = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
INV_2_53 = 1.0 / 9007199254740992.0


def _mix_int(x: int) -> int:
    """splitmix64 finaliser on a Python int (used for per-step keys)."""
    z = (x + _C0) & M64
    z = ((z ^ (z >> 30)) * _C1) & M64
    z = ((z ^ (z >> 27)) * _C2) & M64
    return z ^ (z >> 31)


def step_key(seed: int, step: int) -> int:
    """64-bit key for one simulation day.  step = -1 is used for initialisation."""
    return _mix_int(_mix_int(seed & M64) ^ (((step + 2) * 0xD1B54A32D192ED03) & M64))


def uniforms(xp, key: int, g0: int, h: int, W: int):
    """Uniform [0,1) numbers for global rows g0..g0+h-1, all W columns."""
    u64 = xp.uint64
    rows = xp.arange(g0, g0 + h, dtype=u64)
    cols = xp.arange(W, dtype=u64)
    z = rows[:, None] * u64(W) + cols[None, :]
    z ^= u64(key)
    z += u64(_C0)
    z ^= z >> u64(30)
    z *= u64(_C1)
    z ^= z >> u64(27)
    z *= u64(_C2)
    z ^= z >> u64(31)
    return (z >> u64(11)).astype(xp.float64) * INV_2_53


# ----------------------------------------------------------- initialisation
def city_layout(P: Params):
    """Deterministic list of cities (cy, cx, radius, peak) in normalised coords."""
    rng = np.random.default_rng(P.seed)
    cities = []
    for _ in range(P.n_cities):
        cy, cx = rng.uniform(0.1, 0.9, size=2)
        rad = rng.uniform(0.035, 0.11)
        peak = rng.uniform(0.6, 0.78)
        cities.append((cy, cx, rad, peak))
    cities.sort(key=lambda c: -c[2])          # largest city first
    return cities


def density_block(P: Params, r0: int, r1: int) -> np.ndarray:
    H, W = P.height, P.width
    y = (np.arange(r0, r1, dtype=np.float64)[:, None] + 0.5) / H
    x = (np.arange(W, dtype=np.float64)[None, :] + 0.5) / W
    dens = np.full((r1 - r0, W), P.rural_density)
    for cy, cx, rad, peak in city_layout(P):
        dens += peak * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * rad * rad))
    return np.clip(dens, 0.0, 0.97)


def init_block(P: Params, r0: int, r1: int) -> np.ndarray:
    """Build rows r0..r1 of the initial grid.  Any process can build its own
    strip independently (distributed initialisation) - no master needed."""
    W = P.width
    u = uniforms(np, step_key(P.seed, -1), r0, r1 - r0, W)
    block = np.where(u < density_block(P, r0, r1), S, EMPTY).astype(np.uint8)
    for k, (cy, cx, _rad, _pk) in enumerate(city_layout(P)[: P.initial_outbreaks]):
        seed_infection(block, r0, int(cy * P.height), int(cx * W), 3)
    return block


def seed_infection(block: np.ndarray, g0: int, row: int, col: int, radius: int) -> int:
    """Infect every living, non-immune person within `radius` of (row, col).
    `block` holds global rows g0..g0+len(block)-1.  Returns #cells changed."""
    h, W = block.shape
    lo, hi = max(row - radius, g0), min(row + radius + 1, g0 + h)
    if lo >= hi:
        return 0
    c0, c1 = max(col - radius, 0), min(col + radius + 1, W)
    yy = np.arange(lo, hi)[:, None]
    xx = np.arange(c0, c1)[None, :]
    disk = (yy - row) ** 2 + (xx - col) ** 2 <= radius * radius
    sub = block[lo - g0: hi - g0, c0:c1]
    mask = disk & ((sub == S) | (sub == E))
    sub[mask] = I
    return int(mask.sum())


# ------------------------------------------------------------ the kernel
def step_constants(P: Params, counts) -> np.ndarray:
    """Per-day constants shared by every cell.  Depends on the *global*
    infected fraction, so in parallel engines it needs a global reduction
    (all-reduce) of the per-worker state counts before each step.

    Layout: [p(k=0..8) x9, vaccination, sigma, gamma, gamma*mortality]"""
    c = np.asarray(counts, dtype=np.int64)
    alive = int(c[S] + c[E] + c[I] + c[R])
    frac = (int(c[I]) / alive) if alive else 0.0
    b = P.beta * (1.0 - P.lockdown)
    t = P.travel * (1.0 - P.lockdown) * frac
    k = np.arange(9, dtype=np.float64)
    table = 1.0 - (1.0 - b) ** k * (1.0 - t)
    gamma = 1.0 / P.infectious_days
    tail = np.array([P.vaccination, 1.0 / P.incubation_days, gamma, gamma * P.mortality])
    return np.concatenate([table, tail])


def step_block(xp, src, s0: int, s1: int, g0: int, W: int, key: int, consts, out=None):
    """Advance rows s0..s1 of `src` by one day.

    src   : 2-D uint8 array.  Rows s0-1 and s1 (if present inside src) are read
            as halo / ghost rows; missing halos are treated as "no infection".
    g0    : global row index of src row s0 (needed for the RNG).
    out   : optional (s1-s0, W) array to write into (double buffering).
    Returns (new_rows, counts[6])."""
    H = src.shape[0]
    h = s1 - s0
    a, b = max(s0 - 1, 0), min(s1 + 1, H)
    inf = (src[a:b] == I).astype(xp.uint8)
    if s0 == 0:
        inf = xp.concatenate([xp.zeros((1, W), xp.uint8), inf])
    if b == s1:
        inf = xp.concatenate([inf, xp.zeros((1, W), xp.uint8)])

    # number of infectious neighbours in the 3x3 Moore neighbourhood
    v = inf[:-2] + inf[1:-1] + inf[2:]
    k = v.copy()
    k[:, 1:] += v[:, :-1]
    k[:, :-1] += v[:, 1:]
    k -= inf[1:-1]

    center = src[s0:s1]
    u = uniforms(xp, key, g0, h, W)
    table = xp.asarray(consts[:9])
    vacc, sigma, gamma, gd = (float(x) for x in consts[9:13])

    p = table[k]
    if out is None:
        out = center.copy()
    else:
        out[...] = center

    sm = center == S
    infect = sm & (u < p)
    out[infect] = E
    out[sm & ~infect & (u < p + vacc)] = R
    out[(center == E) & (u < sigma)] = I
    im = center == I
    die = im & (u < gd)
    out[die] = D
    out[im & ~die & (u < gamma)] = R

    counts = xp.bincount(out.ravel(), minlength=N_STATES)[:N_STATES]
    return out, counts


def tile_rows(W: int) -> int:
    """Rows per cache tile: keeps each 8-byte temporary array around 256 KB,
    so the working set stays in L2/L3 cache instead of streaming from RAM."""
    return max(4, 32768 // max(W, 1))


def step_rows(src, s0: int, s1: int, g0: int, W: int, key: int, consts, out, tile=None):
    """CPU kernel with cache blocking: process rows s0..s1 in small tiles.
    Without tiling the NumPy kernel is memory-bandwidth bound and extra cores
    barely help; with tiling every core works mostly out of its own cache."""
    tile = tile or tile_rows(W)
    total = np.zeros(N_STATES, np.int64)
    for t0 in range(s0, s1, tile):
        t1 = min(t0 + tile, s1)
        _, c = step_block(np, src, t0, t1, g0 + (t0 - s0), W, key, consts,
                          out=out[t0 - s0: t1 - s0])
        total += c
    return total


# ---------------------------------------------------------------- helpers
def count_states(block) -> np.ndarray:
    return np.bincount(np.asarray(block).ravel(), minlength=N_STATES)[:N_STATES].astype(np.int64)


def split_rows(H: int, n: int):
    """Balanced 1-D (row-strip) domain decomposition."""
    n = max(1, min(n, H))
    base, extra = divmod(H, n)
    out, r = [], 0
    for i in range(n):
        h = base + (1 if i < extra else 0)
        out.append((r, r + h))
        r += h
    return out


def checksum(grid) -> str:
    return hashlib.sha1(np.ascontiguousarray(grid).tobytes()).hexdigest()[:12]


def downsample(block: np.ndarray, g0: int, stride: int) -> np.ndarray:
    """Keep rows/cols whose global index is a multiple of `stride`."""
    off = (-g0) % stride
    return block[off::stride, ::stride]
