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


def percentile(values, p):
    """Linear interpolation between the closest ranks. None if there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered) - 1) * p / 100
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


class Metrics:
    def __init__(self, num_blocks):
        self.num_blocks, self.steps, self.requests = num_blocks, [], {}

    def rows(self):
        """Step records as dictionaries, for a CSV file or a data frame."""
        return [asdict(s) for s in self.steps]

    def summary(self):
        first = [t.tokens[0] - t.arrived for t in self.requests.values() if t.tokens]
        gaps = [b - a for t in self.requests.values() for a, b in zip(t.tokens, t.tokens[1:])]
        busy = sum(s.seconds for s in self.steps)
        produced = sum(len(t.tokens) for t in self.requests.values())
        return {
            "tokens_per_second": produced / busy if busy else 0.0,
            "ttft_p50": percentile(first, 50), "ttft_p99": percentile(first, 99),
            "itl_p50": percentile(gaps, 50), "itl_p99": percentile(gaps, 99),
            "mean_batch": sum(s.running * s.seconds for s in self.steps) / busy if busy else 0.0,
            "mean_cache_use": sum(s.blocks_used * s.seconds for s in self.steps) / busy / self.num_blocks if busy else 0.0,
            "peak_cache_use": max((s.blocks_used for s in self.steps), default=0) / self.num_blocks,
            "peak_queue": max((s.waiting for s in self.steps), default=0),
            "preemptions": sum(s.preemptions for s in self.steps),
        }
