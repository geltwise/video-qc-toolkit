"""Shared result types. Status order: FAIL > WARN > PASS."""
from dataclasses import dataclass, field, asdict

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"
_RANK = {PASS: 0, INFO: 0, WARN: 1, FAIL: 2}


@dataclass
class Check:
    name: str
    status: str = PASS
    messages: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def add(self, status, msg):
        self.messages.append(f"{status}: {msg}")
        if _RANK[status] > _RANK[self.status]:
            self.status = status
        return self

    def to_dict(self):
        return asdict(self)


def worst(checks):
    return max((c.status for c in checks), key=lambda s: _RANK[s], default=PASS)
