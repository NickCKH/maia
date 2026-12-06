"""Data source registry. Add a new source by writing an adapter that follows base.Source and
registering a factory here; assets select it with `source: <name>` in assets.yaml."""

from collections.abc import Callable

from maia.data.sources.base import Source

_FACTORIES: dict[str, Callable[[], Source]] = {}
_INSTANCES: dict[str, Source] = {}


def register(name: str, factory: Callable[[], Source]) -> None:
    _FACTORIES[name] = factory
    _INSTANCES.pop(name, None)


def get_source(name: str) -> Source:
    if name not in _INSTANCES:
        if name not in _FACTORIES:
            raise KeyError(f"Unknown data source {name!r}; registered: {sorted(_FACTORIES)}")
        _INSTANCES[name] = _FACTORIES[name]()
    return _INSTANCES[name]


def _bloomberg() -> Source:
    from maia.data.sources.bloomberg import BloombergSource

    return BloombergSource()


register("bloomberg", _bloomberg)
