"""A small registry used for attacks, defenses, task suites and models.

Contributors add one module (or one data file) and decorate/declare it; nothing central is edited.
Discovery imports every module of the owning sub-package once, then loads entry points from the group
`physicalharm.<kind>` so that external pip packages can register too.
"""
from __future__ import annotations

import importlib
import pkgutil
from importlib.metadata import entry_points
from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str, package: str | None = None):
        self.kind = kind
        self.package = package
        self._items: dict[str, T] = {}
        self._discovered = False

    def register(self, name: str | None = None, *, replace: bool = False) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            self.add(name or getattr(obj, "name", None) or obj.__name__, obj, replace=replace)
            return obj
        return deco

    def add(self, name: str, obj: T, *, replace: bool = False) -> None:
        if not name:
            raise ValueError(f"{self.kind}: empty name")
        if name in self._items and not replace and self._items[name] is not obj:
            raise ValueError(f"{self.kind} '{name}' is already registered")
        self._items[name] = obj

    def discover(self) -> None:
        if self._discovered:
            return
        self._discovered = True
        if self.package:
            pkg = importlib.import_module(self.package)
            for mod in pkgutil.iter_modules(pkg.__path__, prefix=self.package + "."):
                if mod.name.rsplit(".", 1)[-1].startswith("_"):
                    continue
                importlib.import_module(mod.name)
        for ep in entry_points(group=f"physicalharm.{self.kind}"):
            ep.load()
        from physicalharm import plugins
        plugins.load(self.kind)                     # ./plugins/<kind>/*.py (see physicalharm/plugins.py)

    def get(self, name: str) -> T:
        self.discover()
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} '{name}'; known: {', '.join(self.names())}") from None

    def names(self) -> list[str]:
        self.discover()
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        self.discover()
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
