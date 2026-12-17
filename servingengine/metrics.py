"""What the engine did and how long requests waited.

Two views are recorded. Per request: when it arrived, when each token came out, and how often it was
preempted. Per step: batch composition, queue length, and how full the cache was. Together they show why
latency rises, for example a growing queue against a full cache.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class Step:
    start: float
    seconds: float
    prompt_tokens: int      # tokens run from prompts, or recomputed after a preemption
    decode_tokens: int
    running: int
    waiting: int
    blocks_used: int
    preemptions: int        # during this step


@dataclass
class Timeline:
    arrived: float
    tokens: list[float] = field(default_factory=list)
    preemptions: int = 0
