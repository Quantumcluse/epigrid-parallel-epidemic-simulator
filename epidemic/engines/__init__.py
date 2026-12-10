from .sequential import SequentialEngine
from .threaded import ThreadedEngine
from .numba_engine import NumbaEngine
from .shared_memory import SharedMemoryEngine
from .message_passing import MessagePassingEngine
from .gpu_cupy import CupyEngine

ENGINES = {cls.key: cls for cls in (SequentialEngine, ThreadedEngine, NumbaEngine,
                                    SharedMemoryEngine, MessagePassingEngine, CupyEngine)}


def engine_catalog():
    out = []
    for cls in ENGINES.values():
        ok, why = cls.available()
        out.append({"key": cls.key, "label": cls.label, "concept": cls.concept,
                    "description": cls.description, "parallel": cls.parallel,
                    "available": ok, "reason": why})
    return out


def create_engine(key, params, workers=1):
    cls = ENGINES[key]
    ok, why = cls.available()
    if not ok:
        raise RuntimeError(f"{cls.label} unavailable: {why}")
    return cls(params, workers)
