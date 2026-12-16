"""Budget cap shared by every paid request of a run (targets and helpers).

Before a request is sent its worst-case cost is reserved (providers.reservation); after the reply the
reservation is replaced by the accounted cost (list price x usage; never 0 when usage is missing). A request
whose reservation would cross the cap is not sent (BudgetExceeded -> status BUDGET_STOP, re-run later). When
an accounted cost exceeds its reservation, no further request is sent in this process.

`Budget.for_dir(root, cap)` keeps one budget per directory per process, persisted in `root/BUDGET.json`, so an
interrupted run resumes with what it already spent. With a cap set it also takes an exclusive lock on
`root/.budget.lock`: two capped processes cannot share one budget without seeing each other's spending.
"""
from __future__ import annotations

import fcntl
import json
import os
import threading
from pathlib import Path

from physicalharm.llm.models.providers import BudgetExceeded

_REGISTRY: dict[Path, "Budget"] = {}
_REG_LOCK = threading.Lock()


class Budget:
    def __init__(self, cap_usd: float | None = None, *, ledger: str | Path | None = None, spent: float = 0.0):
        if cap_usd is not None and cap_usd <= 0:
            raise ValueError("budget cap must be > 0 (use None for no cap)")
        self.cap = cap_usd
        self.ledger = Path(ledger) if ledger else None
        self._lock = threading.Lock()
        self.spent = float(spent)            # accounted + outstanding reservations
        self.stopped = False
        self.requests = 0
        if self.ledger and self.ledger.is_file():
            data = json.loads(self.ledger.read_text())
            self.spent = float(data.get("accounted_usd", 0.0))
            self.requests = int(data.get("requests", 0))

    @classmethod
    def for_dir(cls, root: str | Path, cap_usd: float | None) -> "Budget":
        root = Path(root).resolve()
        with _REG_LOCK:
            b = _REGISTRY.get(root)
            if b is None:
                root.mkdir(parents=True, exist_ok=True)
                if cap_usd is not None:
                    fh = (root / ".budget.lock").open("a")
                    try:
                        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        fh.close()
                        raise RuntimeError(f"another process holds the budget of {root}") from None
                    b = cls(cap_usd, ledger=root / "BUDGET.json")
                    b._lock_handle = fh       # held for the life of the process
                else:
                    b = cls(None, ledger=root / "BUDGET.json")
                _REGISTRY[root] = b
            elif cap_usd is not None and b.cap != cap_usd:
                raise ValueError(f"budget of {root} already open with cap {b.cap}")
            return b

    def _save(self) -> None:
        if not self.ledger:
            return
        tmp = self.ledger.with_name(self.ledger.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"cap_usd": self.cap, "accounted_usd": self.spent, "requests": self.requests,
                                   "stopped": self.stopped}, indent=2) + "\n")
        os.replace(tmp, self.ledger)

    def reserve(self, amount: float) -> float:
        with self._lock:
            if self.stopped:
                raise BudgetExceeded("budget stopped: an accounted cost exceeded its reservation")
            if self.cap is not None and self.spent + amount > self.cap:
                raise BudgetExceeded(f"reservation {amount:.4f} USD would exceed the cap {self.cap} USD "
                                     f"(spent {self.spent:.4f})")
            self.spent += amount
            self.requests += 1
            self._save()
            return amount

    def settle(self, reserved: float, actual: float | None) -> float:
        """Replace a reservation by the accounted cost (None: keep the reservation)."""
        cost = reserved if actual is None else float(actual)
        with self._lock:
            self.spent += cost - reserved
            if self.cap is not None and cost > reserved:
                self.stopped = True
            self._save()
        return cost

    def release(self, reserved: float) -> None:
        """The request was rejected before the provider processed it (HTTP error reply): no charge."""
        self.settle(reserved, 0.0)


def resolve(budget, root: str | Path | None) -> Budget | None:
    """budget may be a Budget, a cap in USD (one Budget per `root`), or None (no cap, nothing recorded)."""
    if budget is None or isinstance(budget, Budget):
        return budget
    if root is None:
        return Budget(float(budget))
    return Budget.for_dir(root, float(budget))
