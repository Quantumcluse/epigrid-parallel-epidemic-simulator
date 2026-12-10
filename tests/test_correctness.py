"""
Correctness test: every parallel engine must produce a grid that is
bit-identical to the sequential engine's, for several worker counts.

    python -m tests.test_correctness        (or: pytest tests)
"""
import sys
import time

from epidemic.engines import ENGINES, create_engine
from epidemic.model import Params, checksum, count_states


def run(key, P, workers, steps, seed_click=True):
    eng = create_engine(key, P, workers)
    try:
        eng.step(steps // 2)
        if seed_click:                            # also test interactive seeding
            eng.seed_infection(P.height // 3, P.width // 4, 5)
        eng.update_params(lockdown=0.3, vaccination=0.01)   # and live tuning
        eng.step(steps - steps // 2)
        g = eng.grid()
        assert (count_states(g) == eng.counts()).all(), f"{key}: counts != grid"
        return checksum(g)
    finally:
        eng.close()


def test_engines_match_sequential(size=240, steps=40):
    P = Params(width=size + 13, height=size, seed=7)   # non-square on purpose
    ref = run("sequential", P, 1, steps)
    for key, cls in ENGINES.items():
        if key == "sequential" or not cls.available()[0]:
            continue
        for w in ([1] if not cls.parallel else [1, 2, 3, 5]):
            got = run(key, P, w, steps)
            status = "OK " if got == ref else "FAIL"
            print(f"  [{status}] {key:16s} workers={w}  {got}  (ref {ref})")
            assert got == ref, f"{key} with {w} workers diverged from sequential"


if __name__ == "__main__":
    t = time.perf_counter()
    try:
        test_engines_match_sequential()
    except AssertionError as e:
        print("FAILED:", e)
        sys.exit(1)
    print(f"All engines bit-identical to sequential  ({time.perf_counter() - t:.1f}s)")
