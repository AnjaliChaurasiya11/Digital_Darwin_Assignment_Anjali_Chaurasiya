import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter


@dataclass
class Trace:
    events: list[dict] = field(default_factory=list)

    def add(self, agent, event, *, tool=None, args=None, status="ok", start=None):
        self.events.append({
            "step": len(self.events) + 1,
            "agent": agent,
            "event": event,
            "tool": tool,
            "args": args or {},
            "status": status,
            "latency_ms": round((perf_counter() - start) * 1000, 3) if start is not None else 0,
        })

    def write(self, path: Path):
        with path.open("w", encoding="utf-8") as file:
            for event in self.events:
                file.write(json.dumps(event, ensure_ascii=False) + "\n")
