"""Registry pattern: register objects by name, build them from a name written in the config."""

import importlib
from collections.abc import Callable
from typing import Any


class Registry:
    """A named collection of builders. `@REG.register("name")` adds one, `REG.build("name", **kw)` calls it."""

    def __init__(self, what: str, module: str | None = None):
        self.what = what
        self.module = module            # where the items register themselves: imported at the first lookup
        self._items: dict[str, Callable[..., Any]] = {}

    def _load(self) -> None:
        if self.module:
            importlib.import_module(self.module)

    def register(self, name: str) -> Callable:
        def add(obj: Callable) -> Callable:
            if name in self._items:
                raise KeyError(f"{self.what} '{name}' is already registered")
            self._items[name] = obj
            return obj
        return add

    def get(self, name: str) -> Callable[..., Any]:
        self._load()
        if name not in self._items:
            raise KeyError(f"unknown {self.what} '{name}': choose one of {sorted(self._items)}")
        return self._items[name]

    def build(self, name: str, **kwargs: Any) -> Any:
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        self._load()
        return sorted(self._items)


GENERATORS = Registry("generator", module="__PACKAGE__.data")
MODELS = Registry("model", module="__PACKAGE__.model")
