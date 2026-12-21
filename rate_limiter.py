"""Process-local scan limiter. Use an edge proxy/WAF for cross-replica limits."""
from __future__ import annotations
import threading
import time
from collections import defaultdict, deque

class ProcessRateLimiter:
    def __init__(self, limit: int = 120, window_seconds: int = 60):
        self.limit = int(limit)
        self.window = int(window_seconds)
        self._lock = threading.Lock()
        self._events = defaultdict(deque)

    def allow(self, key: str = "global") -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            q = self._events[str(key)]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                retry = max(1, self.window - int(now - q[0]))
                return False, retry
            q.append(now)
            return True, 0
